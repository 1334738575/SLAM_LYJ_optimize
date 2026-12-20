#include "optimizerImp/optimizerTex.h"
#include "EpipolarObservations.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <map>

namespace SLAM_LYJ_Tex
{
    namespace
    {
        Eigen::Vector3d pixelToEpipolarRay(
            const cv::Point2f& point,
            const COMMON_LYJ::CameraModule& camera)
        {
            Eigen::Vector3d ray;
            camera.image2Ray(static_cast<double>(point.x), static_cast<double>(point.y), ray);
            const double norm = ray.norm();
            if (!ray.allFinite() || norm <= 1e-12)
            {
                return Eigen::Vector3d::Zero();
            }
            return ray / norm;
        }
        struct Plane
        {
            Eigen::Vector3d normal;
            Eigen::Vector3d firstDepth;
            Eigen::Vector3d secondDepth;
        };

        // With fixed rotations the baseline is orthogonal to each epipolar
        // plane normal. Reject near-parallel rays before normalizing.
        bool estimateDirection(const std::vector<optimizer_imp::RayPair>& rays,
                               const Eigen::Matrix3d& firstToWorld,
                               const Eigen::Matrix3d& secondToWorld,
                               Eigen::Vector3d& direction)
        {
            std::vector<Plane> planes;
            planes.reserve(rays.size());
            for (const auto& ray : rays)
            {
                const Eigen::Vector3d a = firstToWorld * ray.first;
                const Eigen::Vector3d b = secondToWorld * ray.second;
                const Eigen::Vector3d n = a.cross(b);
                if (n.squaredNorm() < 1e-4)
                    continue;
                // Numerators of the two depths from d = lambda_a * a - lambda_b * b.
                planes.push_back({n.normalized(), b.cross(n), a.cross(n)});
            }
            constexpr size_t minSupport = 8;
            if (planes.size() < minSupport)
                return false;

            constexpr double tolerance = 0.05;
            for (int pass = 0; pass < 5; ++pass)
            {
                Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
                for (const Plane& plane : planes)
                {
                    const double residual = plane.normal.dot(direction) / tolerance;
                    normal.selfadjointView<Eigen::Lower>().rankUpdate(
                        plane.normal, 1.0 / (1.0 + residual * residual));
                }
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(normal);
                if (solver.info() != Eigen::Success)
                    return false;
                const auto& values = solver.eigenvalues();
                if (values[1] < 1e-4 * values[2] || values[1] <= 2.0 * values[0])
                    return false;
                direction = solver.eigenvectors().col(0);
            }

            size_t positive = 0, negative = 0;
            for (const Plane& plane : planes)
            {
                if (std::abs(plane.normal.dot(direction)) > tolerance)
                    continue;
                const double a = plane.firstDepth.dot(direction);
                const double b = plane.secondDepth.dot(direction);
                if (a > 0 && b > 0)
                    ++positive;
                if (a < 0 && b < 0)
                    ++negative;
            }
            const size_t support = std::max(positive, negative);
            if (support < minSupport || support * 2 <= planes.size())
                return false;
            if (negative > positive)
                direction = -direction;
            return true;
        }
    }

    std::vector<optimizer_imp::RayPair> optimizer_imp::epipolarRays(
        const MatchDataTex& match, const FrameDataTex& first, const FrameDataTex& second)
    {
        std::vector<RayPair> rays;
        if (!first.cam || !second.cam)
            return rays;
        const auto& candidate = match.orbInitialCandidate;
        const auto& matches = candidate.valid && !candidate.usable_matches.empty()
            ? candidate.usable_matches : match.orbMatches;
        rays.reserve(matches.size());
        for (const auto& item : matches)
        {
            if (item.queryIdx < 0 || item.trainIdx < 0 ||
                static_cast<size_t>(item.queryIdx) >= first.orbKeypoints.size() ||
                static_cast<size_t>(item.trainIdx) >= second.orbKeypoints.size())
                continue;
            const auto a = pixelToEpipolarRay(first.orbKeypoints[item.queryIdx].pt, *first.cam);
            const auto b = pixelToEpipolarRay(second.orbKeypoints[item.trainIdx].pt, *second.cam);
            if (!a.isZero() && !b.isZero())
                rays.emplace_back(a, b);
        }
        return rays;
    }

    int OptimizerTex::refineRelativeDirections(
        const std::vector<FrameDataTex*>& frames, const std::vector<MatchDataTex*>& matches,
        std::vector<RelativePoseEdge>& edges)
    {
        std::map<std::pair<int, int>, const MatchDataTex*> pairs;
        for (const auto* match : matches)
        {
            if (!match || match->orbMatchInlierCount <= 0 || match->orbInitialCandidate.model_type == 2)
                continue;
            uint32_t i = 0, j = 0;
            MatchDataAbr::uint64toTwoUint32(match->id, i, j);
            if (i < frames.size() && j < frames.size() && i != j)
                pairs[{i, j}] = match;
        }

        int refined = 0;
        for (auto& edge : edges)
        {
            int i = edge.view_a, j = edge.view_b;
            auto found = pairs.find({i, j});
            if (found == pairs.end())
            {
                std::swap(i, j);
                found = pairs.find({i, j});
            }
            if (found == pairs.end() || !frames[i] || !frames[j] ||
                !frames[i]->registered || !frames[j]->registered)
                continue;
            const auto rays = optimizer_imp::epipolarRays(*found->second, *frames[i], *frames[j]);
            const Eigen::Matrix3d toSecond = frames[edge.view_b]->getTcw().getR();
            Eigen::Vector3d direction = -toSecond.transpose() * edge.Tba.gett();
            if (!direction.allFinite() || direction.norm() < 1e-12)
                continue;
            direction.normalize();
            if (!estimateDirection(rays, frames[i]->getTcw().getR().transpose(),
                                   frames[j]->getTcw().getR().transpose(), direction))
                continue;
            if (i != edge.view_a)
                direction = -direction;
            edge.Tba = COMMON_LYJ::Pose3D(edge.Tba.getR(), -toSecond * direction);
            ++refined;
        }
        return refined;
    }
}
