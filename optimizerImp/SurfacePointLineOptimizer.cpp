#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/Factor/SymFactor.h"
#include "optimizerImp/PoseVariableUtils.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <cmath>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace SLAM_LYJ_Tex
{
    using optimizer_imp::poseTcwFromOptimizerTwc;
    using optimizer_imp::setPoseVarData;

    bool OptimizerTex::optimizeSurfacePointLinePoses(
        std::vector<FrameDataTex *> &frames,
        const std::vector<SurfacePointLineConstraint> &constraints,
        const SurfacePointLineOptions &options,
        SurfacePointLineResult *result)
    {
        if (result != nullptr)
            *result = SurfacePointLineResult{};
        if (frames.size() < 2 || constraints.empty())
            return false;

        std::map<std::pair<int, int>, std::vector<const SurfacePointLineConstraint *>> constraints_by_pair;
        std::vector<char> used_views(frames.size(), 0);
        for (const SurfacePointLineConstraint &constraint : constraints)
        {
            if (constraint.view_i < 0 || constraint.view_j < 0 ||
                constraint.view_i == constraint.view_j ||
                constraint.view_i >= static_cast<int>(frames.size()) ||
                constraint.view_j >= static_cast<int>(frames.size()) ||
                frames[static_cast<size_t>(constraint.view_i)] == nullptr ||
                frames[static_cast<size_t>(constraint.view_j)] == nullptr ||
                !frames[static_cast<size_t>(constraint.view_i)]->registered ||
                !frames[static_cast<size_t>(constraint.view_j)]->registered ||
                constraint.feature_i == nullptr || constraint.feature_j == nullptr ||
                !constraint.feature_i->point_valid ||
                !constraint.feature_j->line_valid)
            {
                continue;
            }
            const std::pair<int, int> pair_key(constraint.view_i, constraint.view_j);
            constraints_by_pair[pair_key].push_back(&constraint);
            used_views[static_cast<size_t>(constraint.view_i)] = 1;
            used_views[static_cast<size_t>(constraint.view_j)] = 1;
        }
        if (constraints_by_pair.empty())
            return false;

        bool have_requested_fixed_view = false;
        for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
        {
            if (used_views[static_cast<size_t>(view_id)] != 0 &&
                options.fixed_views.count(view_id) > 0)
            {
                have_requested_fixed_view = true;
                break;
            }
        }

        std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>> pose_variables;
        std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr *> variables;
        std::vector<int> view_to_var(frames.size(), -1);
        int first_used_view = -1;
        int optimized_pose_count = 0;
        for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
        {
            if (used_views[static_cast<size_t>(view_id)] == 0)
                continue;
            if (first_used_view < 0)
                first_used_view = view_id;
            auto pose = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>();
            setPoseVarData(*pose, frames[static_cast<size_t>(view_id)]->getTcw());
            if (options.point_cloud_centers_camera.size() == frames.size())
            {
                const Eigen::Vector3d &center_camera =
                    options.point_cloud_centers_camera[static_cast<size_t>(view_id)];
                if (center_camera.allFinite())
                {
                    const Eigen::Matrix<double, 3, 4> Twc = pose->getEigen();
                    pose->setRotationCenter(
                        Twc.block<3, 3>(0, 0) * center_camera + Twc.col(3));
                }
            }
            pose->isKey_ = true;
            pose->fixed_ = options.fixed_views.count(view_id) > 0 ||
                           (!have_requested_fixed_view && view_id == first_used_view);
            if (!pose->fixed_)
                ++optimized_pose_count;
            view_to_var[static_cast<size_t>(view_id)] = static_cast<int>(variables.size());
            variables.push_back(pose.get());
            pose_variables.push_back(std::move(pose));
        }
        if (pose_variables.size() < 2 || optimized_pose_count == 0)
            return false;

        std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine>> factors;
        std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
        factors.reserve(constraints_by_pair.size());
        factor_ptrs.reserve(constraints_by_pair.size());
        int constraint_count = 0;
        using SurfaceMeasurement =
            OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine::MeasurementRef;
        for (const auto &pair_constraints : constraints_by_pair)
        {
            const int view_i = pair_constraints.first.first;
            const int view_j = pair_constraints.first.second;
            const int pose_i_var = view_to_var[static_cast<size_t>(view_i)];
            const int pose_j_var = view_to_var[static_cast<size_t>(view_j)];
            if (pose_i_var < 0 || pose_j_var < 0)
                continue;

            std::vector<SurfaceMeasurement> measurements;
            measurements.reserve(pair_constraints.second.size());
            // The factors are destroyed before the caller-owned constraint array can go out of scope.
            for (const SurfacePointLineConstraint *constraint : pair_constraints.second)
            {
                SurfaceMeasurement measurement;
                measurement.pointI = constraint->feature_i->point_camera.data();
                measurement.pointJ = constraint->feature_j->point_camera.data();
                measurement.normalJ = constraint->feature_j->plane_normal_camera.data();
                measurement.crossNormalJ = constraint->feature_j->cross_plane_normal_camera.data();
                measurements.push_back(measurement);
            }
            if (measurements.empty())
                continue;

            auto factor = std::make_unique<OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine>(
                static_cast<size_t>(pose_i_var),
                static_cast<size_t>(pose_j_var),
                std::move(measurements),
                options.weight,
                options.robust_scale);
            constraint_count += factor->measurementCount();
            factor_ptrs.push_back(factor.get());
            factors.push_back(std::move(factor));
        }
        if (factor_ptrs.empty())
            return false;

        OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option optimizer_options;
        optimizer_options.convergence.maxIter = 1;
        optimizer_options.normalDamping = 1e-4;
        optimizer_options.verbose = options.verbose;
        OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_options;
        solver_options.damping = 1e-4;
        solver_options.verbose = optimizer_options.verbose;
        const int contributing_pair_count = static_cast<int>(factor_ptrs.size());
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
            frames[static_cast<size_t>(view_id)]->setTcw(
                poseTcwFromOptimizerTwc(pose->getEigen()));
            frames[static_cast<size_t>(view_id)]->syncToPose();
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
            result->factor_count = static_cast<int>(factors.size());
            result->constraint_count = constraint_count;
            result->contributing_pairs = contributing_pair_count;
            result->final_error = valid_factor_count > 0
                ? final_error / static_cast<double>(valid_factor_count)
                : 0.0;
        }
        return true;
    }
}
