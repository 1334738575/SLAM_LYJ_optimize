#include "optimizerImp/optimizerTex.h"
#include "EpipolarObservations.h"
#include "optimizerImp/Factor/FixedRigPoseFactor.h"
#include "optimizerImp/PoseVariableUtils.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>

namespace SLAM_LYJ_Tex
{
	using optimizer_imp::poseTcwFromOptimizerTwc;
	using optimizer_imp::setPoseVarData;

	namespace
	{
		using PoseVariable = OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6;

		// Epipolar directions cannot determine the origin or scale of each
		// connected component. Recompute the components after each IRLS cut.
		struct PoseComponent
		{
			std::vector<PoseVariable*> poses;
			Eigen::Vector3d origin;
			double radius = 0.0;

			double rmsRadius() const
			{
				double sum = 0.0;
				const Eigen::Vector3d root = poses.front()->getEigen().col(3);
				for (const auto* pose : poses)
					sum += (pose->getEigen().col(3) - root).squaredNorm();
				return std::sqrt(sum / poses.size());
			}

			void transformCenters(const Eigen::Vector3d& from, const Eigen::Vector3d& to, double scale)
			{
				for (auto* pose : poses)
				{
					auto twc = pose->getEigen();
					twc.col(3) = to + scale * (twc.col(3) - from);
					pose->setData(twc.data());
					pose->setRotationCenter(twc.col(3));
				}
			}
		};

		std::vector<PoseComponent> normalizeComponents(
			const std::vector<std::unique_ptr<PoseVariable>>& poses,
			const std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr*>& factors, bool metricRig)
		{
			std::vector<std::vector<size_t>> neighbors(poses.size());
			for (const auto* factor : factors)
			{
				const auto& ids = factor->variableInds();
				neighbors[ids[0]].push_back(ids[1]);
				neighbors[ids[1]].push_back(ids[0]);
			}
			std::vector<PoseComponent> components;
			std::vector<bool> seen(poses.size(), false);
			for (size_t root = 0; root < poses.size(); ++root)
			{
				if (seen[root])
					continue;
				poses[root]->fixed_ = true;
				if (neighbors[root].empty())
					continue;
				auto& component = components.emplace_back();
				component.origin = poses[root]->getEigen().col(3);
				std::vector<size_t> queue{root};
				seen[root] = true;
				for (size_t k = 0; k < queue.size(); ++k)
				{
					const size_t current = queue[k];
					component.poses.push_back(poses[current].get());
					for (size_t next : neighbors[current])
					{
						if (!seen[next])
						{
							queue.push_back(next);
							seen[next] = true;
							poses[next]->fixed_ = false;
						}
					}
				}
				// A rig penalty uses calibrated distances in the original units.
				component.radius = metricRig ? 1.0 : component.rmsRadius();
				if (component.radius > 1e-12)
					component.transformCenters(component.origin, Eigen::Vector3d::Zero(), 1.0 / component.radius);
			}
			return components;
		}

		double epipolarEdgeWeight(const MatchDataTex& match)
		{
			const int triangulated_points = match.orbInitialCandidate.valid
				? match.orbInitialCandidate.triangulated_points
				: std::max(match.orbMatchInlierCount, static_cast<int>(match.orbMatches.size()));
			const int inliers = match.orbInitialCandidate.valid
				? match.orbInitialCandidate.inliers
				: std::max(match.orbMatchInlierCount, static_cast<int>(match.orbMatches.size()));
			const double median_parallax_deg = match.orbInitialCandidate.valid
				? match.orbInitialCandidate.median_parallax_deg
				: 0.0;
			const double triangulated_weight = std::clamp(
				static_cast<double>(std::max(1, triangulated_points)) / 120.0,
				0.5,
				3.0);
			const double inlier_weight = std::clamp(
				static_cast<double>(std::max(1, inliers)) / 160.0,
				0.5,
				3.0);
			const double parallax_weight = std::clamp(
				std::max(0.5, median_parallax_deg / 20.0),
				0.5,
				2.5);
			return triangulated_weight * inlier_weight * parallax_weight;
		}
	}

	bool OptimizerTex::optimizeEpipolarPoses(
		std::vector<FrameDataTex*>& frames,
		const std::vector<MatchDataTex*>& matches,
		int seedViewA,
		int seedViewB,
		const EpipolarPoseOptions& options,
		EpipolarPoseResult* result)
	{
		if (result != nullptr)
		{
			*result = EpipolarPoseResult{};
		}
		if (frames.size() < 2 || matches.empty() ||
			seedViewA < 0 || seedViewB < 0 ||
			seedViewA >= static_cast<int>(frames.size()) ||
			seedViewB >= static_cast<int>(frames.size()) ||
			frames[seedViewA] == nullptr || frames[seedViewB] == nullptr ||
			!frames[seedViewA]->registered || !frames[seedViewB]->registered)
		{
			return false;
		}

		std::vector<std::unique_ptr<PoseVariable>> pose_vars(frames.size());
		std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*> variables;
		variables.reserve(frames.size());
		int fixed_view_id = -1;
		for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
		{
			if (frames[view_id] != nullptr && frames[view_id]->registered)
			{
				fixed_view_id = view_id;
				break;
			}
		}
		for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
		{
			auto pose = std::make_unique<PoseVariable>();
			if (frames[view_id] != nullptr)
				setPoseVarData(*pose, frames[view_id]->getTcw());
			pose->isKey_ = true;
			pose->fixed_ = frames[view_id] == nullptr ||
				!frames[view_id]->registered ||
				view_id == fixed_view_id;
			variables.push_back(pose.get());
			pose_vars[static_cast<size_t>(view_id)] = std::move(pose);
		}

		using EpipolarFactor = OPTIMIZE_KEY_LYJ::OptFactorSymEpipolarRay;
		std::vector<std::unique_ptr<EpipolarFactor>> factors;
		std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptFactorFixedRigPose>> rig_factors;
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
		int contributing_edges = 0;
		int factor_count = 0;
		int rig_factor_count = 0;
		for (const MatchDataTex* match : matches)
		{
			if (match == nullptr || match->orbMatchInlierCount <= 0 ||
				match->orbInitialCandidate.model_type == 2)
			{
				continue;
			}

			uint32_t id1 = 0;
			uint32_t id2 = 0;
			MatchDataAbr::uint64toTwoUint32(match->id, id1, id2);
			if (id1 == id2 || id1 >= frames.size() || id2 >= frames.size() ||
				frames[id1] == nullptr || frames[id2] == nullptr ||
				!frames[id1]->cam || !frames[id2]->cam ||
				!frames[id1]->registered || !frames[id2]->registered)
			{
				continue;
			}

			auto ray_pairs = optimizer_imp::epipolarRays(*match, *frames[id1], *frames[id2]);
			const double base_weight = epipolarEdgeWeight(*match);
			if (!ray_pairs.empty())
			{
				auto factor = std::make_unique<EpipolarFactor>(
					static_cast<size_t>(id1), static_cast<size_t>(id2),
					options.weight * base_weight, options.robust_scale);
				factor->setMatches(std::move(ray_pairs), options.fastmap);
				factor_count += factor->matchCount();
				factor_ptrs.push_back(factor.get());
				factors.push_back(std::move(factor));
				++contributing_edges;
			}
		}

		if (options.rig_extrinsic_weight > 0.0)
		{
			std::unordered_map<unsigned int, int> main_views;
			for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
			{
				const auto* multi = dynamic_cast<const MultiFrameDataTex*>(frames[view_id]);
				if (multi != nullptr && multi->cameraRig != nullptr && multi->registered &&
					multi->subTexId == multi->cameraRig->mainCameraId)
					main_views[multi->frameId] = view_id;
			}
			for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
			{
				const auto* multi = dynamic_cast<const MultiFrameDataTex*>(frames[view_id]);
				if (multi == nullptr || multi->cameraRig == nullptr || !multi->registered ||
					multi->subTexId == multi->cameraRig->mainCameraId)
					continue;
				const auto main_iter = main_views.find(multi->frameId);
				const auto extrinsic_iter = multi->cameraRig->subCameraToMain.find(multi->subTexId);
				if (main_iter == main_views.end() || extrinsic_iter == multi->cameraRig->subCameraToMain.end())
					continue;
				auto factor = std::make_unique<OPTIMIZE_KEY_LYJ::OptFactorFixedRigPose>(
					static_cast<size_t>(main_iter->second), static_cast<size_t>(view_id),
					extrinsic_iter->second, options.rig_extrinsic_weight);
				factor_ptrs.push_back(factor.get());
				rig_factors.push_back(std::move(factor));
				++rig_factor_count;
			}
		}
		if (factor_ptrs.empty())
		{
			return false;
		}

		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option option;
		option.convergence.maxIter = std::max(1, options.max_iter);
		option.normalDamping = 1e-3;
		option.verbose = false;
		OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_option;
		solver_option.damping = 1e-6;
		solver_option.verbose = option.verbose;
		const int iterations = option.convergence.maxIter;
		const int rounds = options.fastmap ? std::min(3, iterations) : 1;
		for (int round = 0; round < rounds; ++round)
		{
			std::vector<PoseComponent> components;
			if (options.fastmap)
			{
				const double cutoff = round == 0 ? 1.0 : 0.01 / round;
				factor_ptrs.clear();
				factor_count = 0;
				contributing_edges = 0;
				for (auto& factor : factors)
				{
					factor->updateIrlsWeights(variables, cutoff);
					if (factor->activeCount() == 0)
						continue;
					factor_ptrs.push_back(factor.get());
					factor_count += factor->activeCount();
					++contributing_edges;
				}
				if (factor_ptrs.empty())
					return false;
				for (auto& factor : rig_factors)
					factor_ptrs.push_back(factor.get());
				components = normalizeComponents(pose_vars, factor_ptrs, !rig_factors.empty());
			}
			option.convergence.maxIter = iterations / rounds + (round < iterations % rounds);
			OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
				option, variables, factor_ptrs,
				std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_option));
			if (!optimizer.run())
				return false;
			for (auto& component : components)
			{
				const double radius = rig_factors.empty() ? component.rmsRadius() : 1.0;
				if (!std::isfinite(radius) || radius <= 1e-12 || component.radius <= 1e-12)
					return false;
				component.transformCenters(Eigen::Vector3d::Zero(), component.origin, component.radius / radius);
			}
		}

		double error_sum = 0.0;
		double max_error = 0.0;
		int finite_error_count = 0;
		for (const auto& factor : factors)
		{
			if (factor->activeCount() == 0)
				continue;
			OPTIMIZE_KEY_LYJ::OptFactorMatrix mat;
			const int ret = factor->cal_hessian(variables, mat);
			if (ret == 0 && std::isfinite(mat.error_))
			{
				error_sum += mat.error_;
				max_error = std::max(max_error, mat.error_);
				++finite_error_count;
			}
		}

		for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
		{
			if (frames[view_id] == nullptr || !frames[view_id]->registered)
			{
				continue;
			}
			const auto Twc = pose_vars[view_id]->getEigen();
			frames[view_id]->setTcw(poseTcwFromOptimizerTwc(Twc));
		}
		synchronizeMultiCameraRigPoses(frames);

		if (result != nullptr)
		{
			result->ok = true;
			result->constraint_count = factor_count;
			result->contributing_edges = contributing_edges;
			result->average_residual = finite_error_count > 0 ? error_sum / finite_error_count : 0.0;
			result->max_residual = max_error;
		}
		std::cout << "[epipolar-pose] constraints=" << factor_count
			<< " rig_factors=" << rig_factor_count << "\n";
		return true;
	}

}
