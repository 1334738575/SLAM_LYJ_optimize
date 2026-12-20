#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/Factor/SymFactor.h"
#include "optimizerImp/PoseVariableUtils.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <vector>

namespace SLAM_LYJ_Tex
{
    using optimizer_imp::poseTcwFromOptimizerTwc;
    using optimizer_imp::projectToSO3;
    using optimizer_imp::setPoseVarData;

    namespace
    {
        bool finiteVector(const Eigen::Vector2d &value)
        {
            return value.allFinite();
        }

        bool validLineState(const OptimizerTex::Line3DState &line)
        {
            return line.basis.allFinite() &&
                   std::isfinite(line.distance_angle) &&
                   std::abs(std::cos(line.distance_angle)) > 1e-8;
        }
    }

    bool OptimizerTex::makeLine3DState(const Eigen::Vector3d &point,
                                       const Eigen::Vector3d &direction,
                                       Line3DState &line)
    {
        if (!point.allFinite() || !direction.allFinite() || direction.norm() < 1e-12)
            return false;

        const Eigen::Vector3d unit_direction = direction.normalized();
        const Eigen::Vector3d closest_point = point - unit_direction * unit_direction.dot(point);
        const Eigen::Vector3d moment = closest_point.cross(unit_direction);
        const double distance = moment.norm();

        Eigen::Vector3d moment_axis;
        if (distance > 1e-12)
        {
            moment_axis = moment / distance;
        }
        else
        {
            const Eigen::Vector3d seed = std::abs(unit_direction.x()) < 0.8
                ? Eigen::Vector3d::UnitX()
                : Eigen::Vector3d::UnitY();
            moment_axis = (seed - unit_direction * unit_direction.dot(seed)).normalized();
        }

        line.basis.col(0) = moment_axis;
        line.basis.col(1) = unit_direction;
        line.basis.col(2) = moment_axis.cross(unit_direction).normalized();
        line.basis = projectToSO3(line.basis);
        line.distance_angle = std::atan(distance);
        return validLineState(line);
    }

    Eigen::Vector3d OptimizerTex::lineDirection(const Line3DState &line)
    {
        if (!validLineState(line))
            return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
        return line.basis.col(1).normalized();
    }

    Eigen::Vector3d OptimizerTex::lineClosestPoint(const Line3DState &line)
    {
        if (!validLineState(line))
            return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
        return -std::tan(line.distance_angle) * line.basis.col(2);
    }

    bool OptimizerTex::optimizeLinesKeyDrive(
        std::vector<FrameDataTex *> &frames,
        std::vector<Line3DState> &lines,
        const std::vector<LineObservation> &observations,
        const LineOptimizeOptions &options,
        LineOptimizeResult *result)
    {
        if (result != nullptr)
            *result = LineOptimizeResult{};
        if (frames.empty() || lines.empty() || observations.empty())
            return false;

        std::vector<std::vector<const LineObservation *>> observations_by_line(lines.size());
        std::vector<char> used_views(frames.size(), 0);
        for (int line_id = 0; line_id < static_cast<int>(lines.size()); ++line_id)
        {
            if (!validLineState(lines[static_cast<size_t>(line_id)]))
                continue;

            std::set<int> seen_views;
            for (const LineObservation &observation : observations)
            {
                if (observation.line_id != line_id ||
                    observation.view_id < 0 ||
                    observation.view_id >= static_cast<int>(frames.size()) ||
                    frames[static_cast<size_t>(observation.view_id)] == nullptr ||
                    !frames[static_cast<size_t>(observation.view_id)]->registered ||
                    !finiteVector(observation.point0) ||
                    !finiteVector(observation.point1) ||
                    (observation.point1 - observation.point0).norm() < 1e-6 ||
                    !seen_views.insert(observation.view_id).second)
                {
                    continue;
                }
                observations_by_line[static_cast<size_t>(line_id)].push_back(&observation);
            }
            if (static_cast<int>(observations_by_line[static_cast<size_t>(line_id)].size()) <
                std::max(2, options.min_observations_per_line))
            {
                observations_by_line[static_cast<size_t>(line_id)].clear();
                continue;
            }
            for (const LineObservation *observation : observations_by_line[static_cast<size_t>(line_id)])
                used_views[static_cast<size_t>(observation->view_id)] = 1;
        }

        std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>> pose_variables;
        std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymLine3>> line_variables;
        std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr *> variables;
        std::vector<int> view_to_var(frames.size(), -1);
        std::vector<int> line_to_var(lines.size(), -1);
        std::vector<int> line_storage_to_id;
        pose_variables.reserve(frames.size());
        line_variables.reserve(lines.size());
        variables.reserve(frames.size() + lines.size());

        int first_pose_id = -1;
        int optimized_pose_count = 0;
        for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
        {
            if (used_views[static_cast<size_t>(view_id)] == 0)
                continue;
            FrameDataTex *frame = frames[static_cast<size_t>(view_id)];
            auto pose = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>();
            setPoseVarData(*pose, frame->getTcw());
            pose->isKey_ = true;
            if (first_pose_id < 0)
                first_pose_id = view_id;
            pose->fixed_ = options.fixed_views.count(view_id) > 0 ||
                           (options.fixed_views.empty() && view_id == first_pose_id);
            if (!pose->fixed_)
                ++optimized_pose_count;
            view_to_var[static_cast<size_t>(view_id)] = static_cast<int>(variables.size());
            variables.push_back(pose.get());
            pose_variables.push_back(std::move(pose));
        }

        int optimized_line_count = 0;
        for (int line_id = 0; line_id < static_cast<int>(lines.size()); ++line_id)
        {
            if (observations_by_line[static_cast<size_t>(line_id)].empty())
                continue;
            auto line_variable = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymLine3>();
            double data[10] = {};
            Eigen::Map<Eigen::Matrix3d> basis_data(data);
            basis_data = lines[static_cast<size_t>(line_id)].basis;
            data[9] = lines[static_cast<size_t>(line_id)].distance_angle;
            line_variable->setData(data);
            line_variable->isKey_ = false;
            line_variable->fixed_ = options.fixed_lines.count(line_id) > 0;
            if (!line_variable->fixed_)
                ++optimized_line_count;
            line_to_var[static_cast<size_t>(line_id)] = static_cast<int>(variables.size());
            line_storage_to_id.push_back(line_id);
            variables.push_back(line_variable.get());
            line_variables.push_back(std::move(line_variable));
        }
        if (pose_variables.empty() || line_variables.empty() ||
            (optimized_pose_count == 0 && optimized_line_count == 0))
        {
            return false;
        }

        std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptFactorSymLineReprojectionPinhole>> factors;
        std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
        int observation_count = 0;
        for (int line_id = 0; line_id < static_cast<int>(lines.size()); ++line_id)
        {
            const int line_var_id = line_to_var[static_cast<size_t>(line_id)];
            if (line_var_id < 0)
                continue;

            for (const LineObservation *observation : observations_by_line[static_cast<size_t>(line_id)])
            {
                const int pose_var_id = view_to_var[static_cast<size_t>(observation->view_id)];
                if (pose_var_id < 0)
                    continue;
                const FrameDataTex *frame = frames[static_cast<size_t>(observation->view_id)];
                auto factor = std::make_unique<OPTIMIZE_KEY_LYJ::OptFactorSymLineReprojectionPinhole>(
                    static_cast<size_t>(pose_var_id),
                    static_cast<size_t>(line_var_id),
                    observation->point0,
                    observation->point1,
                    frame->cam->fx(),
                    frame->cam->fy(),
                    frame->cam->cx(),
                    frame->cam->cy(),
                    options.robust_scale);
                factor_ptrs.push_back(factor.get());
                factors.push_back(std::move(factor));
                ++observation_count;
            }
        }
        if (factor_ptrs.empty() || observation_count == 0)
            return false;

        OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option optimizer_options;
        optimizer_options.convergence.maxIter = std::max(1, options.max_iter);
        optimizer_options.normalDamping = 1e-4;
        optimizer_options.verbose = options.verbose;
        OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_options;
        solver_options.damping = 1e-4;
        solver_options.verbose = optimizer_options.verbose;
        OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
            optimizer_options,
            variables,
            std::move(factor_ptrs),
            std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_options));
        if (!optimizer.run())
            return false;

        for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
        {
            const int variable_id = view_to_var[static_cast<size_t>(view_id)];
            if (variable_id < 0)
                continue;
            const auto *pose = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6 *>(
                variables[static_cast<size_t>(variable_id)]);
            frames[static_cast<size_t>(view_id)]->setTcw(poseTcwFromOptimizerTwc(pose->getEigen()));
            frames[static_cast<size_t>(view_id)]->syncToPose();
        }

        for (int storage_id = 0; storage_id < static_cast<int>(line_variables.size()); ++storage_id)
        {
            const int line_id = line_storage_to_id[static_cast<size_t>(storage_id)];
            const auto &variable = line_variables[static_cast<size_t>(storage_id)];
            lines[static_cast<size_t>(line_id)].basis = variable->basis();
            lines[static_cast<size_t>(line_id)].distance_angle = variable->distanceAngle();
        }

        double final_error = 0.0;
        int valid_factor_count = 0;
        for (const auto &factor : factors)
        {
            OPTIMIZE_KEY_LYJ::OptFactorMatrix mat;
            if (factor->cal_hessian(variables, mat) == 0 && std::isfinite(mat.error_))
            {
                final_error += mat.error_;
                ++valid_factor_count;
            }
        }

        if (result != nullptr)
        {
            result->ok = true;
            result->optimized_pose_count = optimized_pose_count;
            result->optimized_line_count = optimized_line_count;
            result->observation_count = observation_count;
            result->final_error = valid_factor_count > 0
                ? final_error / static_cast<double>(valid_factor_count)
                : 0.0;
        }
        return true;
    }
}
