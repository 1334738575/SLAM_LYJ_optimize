#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/Factor/SymFactor.h"
#include "optimizerImp/PoseVariableUtils.h"
#include "optimizerImp/Variable/SymVariable.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "common/projector.h"
#include "extractor/extractorTex.h"

namespace SLAM_LYJ_Tex
{
	using optimizer_imp::poseTcwFromOptimizerTwc;
	using optimizer_imp::setPoseVarData;

	bool OptimizerTex::optimizeTextureMeshJoint(
		COMMON_LYJ::BaseTriMesh *mesh,
		std::vector<FrameDataTex *> &frames,
		std::vector<MatchDataTex *> &matches,
		const TextureMeshJointOptions &options,
		TextureMeshJointResult *result)
	{
		TextureMeshSurfaceLineJointOptions joint_options;
		joint_options.texture_mesh = options;
		TextureMeshSurfaceLineJointResult joint_result;
		const std::vector<SurfacePointLineConstraint> no_line_constraints;
		const bool ok = optimizeTextureMeshSurfaceLineJoint(
			mesh, frames, matches, no_line_constraints, joint_options, &joint_result);
		if (result != nullptr)
		{
			result->ok = joint_result.ok;
			result->iterations = joint_result.iterations;
			result->observation_count = joint_result.texture_observation_count;
			result->final_error = joint_result.final_error;
		}
		return ok;
	}

	bool OptimizerTex::optimizeTextureMeshSurfaceLineJoint(
		COMMON_LYJ::BaseTriMesh *mesh,
		std::vector<FrameDataTex *> &frames,
		std::vector<MatchDataTex *> &matches,
		const std::vector<SurfacePointLineConstraint> &line_constraints,
		const TextureMeshSurfaceLineJointOptions &joint_options,
		TextureMeshSurfaceLineJointResult *result)
	{
		if (result != nullptr)
		{
			*result = TextureMeshSurfaceLineJointResult{};
		}
		const TextureMeshJointOptions &options = joint_options.texture_mesh;
		if (mesh == nullptr || frames.size() < 2 || matches.empty() || frames[0] == nullptr)
		{
			return false;
		}

		const int thread_num = 1;
		mesh->enableFCenters();
		mesh->calculateFCenters();
		mesh->enableFNormals();
		mesh->calculateFNormals();
		std::unique_ptr<COMMON_LYJ::Projector> projector;
		if (options.update_depth_from_mesh_each_iteration)
		{
			// The CUDA / Vulkan projector supports both pinhole and fisheye cameras.
			COMMON_LYJ::CameraModule *camera = frames[0]->cam.get();
			if (camera != nullptr)
				projector = std::make_unique<COMMON_LYJ::Projector>(mesh, camera, thread_num);
			if (projector && !projector->valid())
				projector.reset();
		}
		double last_error = DBL_MAX;
		size_t last_observation_count = 0;
		int finished_iterations = 0;

		int last_line_constraint_count = 0;
		auto run_one_iteration = [&](int iter, double &error_out, size_t &observation_count_out,
								 int &line_constraint_count_out, size_t &factor_count_out) -> bool
		{
			std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>> pose_variables;
			std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr *> variables;
			std::vector<int> view_to_var(frames.size(), -1);
			pose_variables.reserve(frames.size());
			variables.reserve(frames.size());
			// Fixed multi-camera rig: all sub-cameras of one capture share the
			// pose variable of the main camera (Twc).  The depth factor composes
			// each view's own Twc = Twc_main * T_main_sub from the calibrated rig
			// extrinsic, so the inter-camera pose stays fixed during the solve.
			std::map<std::pair<const MultiCameraRig *, unsigned int>, int> rig_view_vars;
			for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
			{
				FrameDataTex *frame = frames[static_cast<size_t>(view_id)];
				const auto *multi = dynamic_cast<const MultiFrameDataTex *>(frame);
				const bool shared_rig_pose = multi != nullptr && multi->cameraRig != nullptr &&
					multi->fixedRig;
				if (shared_rig_pose)
				{
					const auto key = std::make_pair(multi->cameraRig, multi->frameId);
					const auto existing = rig_view_vars.find(key);
					if (existing != rig_view_vars.end())
					{
						view_to_var[static_cast<size_t>(view_id)] = existing->second;
						if (options.fixed_views.count(view_id) > 0 ||
							joint_options.surface_line.fixed_views.count(view_id) > 0)
							variables[static_cast<size_t>(existing->second)]->fixed_ = true;
						continue;
					}
				}
				auto pose = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>();
				pose->isKey_ = true;
				if (frame != nullptr)
				{
					// A shared rig variable always describes the main camera.
					setPoseVarData(*pose, shared_rig_pose ? multi->Tcw : frame->getTcw());
					pose->fixed_ = options.fixed_views.count(view_id) > 0 ||
						joint_options.surface_line.fixed_views.count(view_id) > 0;
				}
				else
				{
					pose->fixed_ = true;
				}
				const int var_id = static_cast<int>(variables.size());
				view_to_var[static_cast<size_t>(view_id)] = var_id;
				if (shared_rig_pose)
					rig_view_vars.emplace(std::make_pair(multi->cameraRig, multi->frameId), var_id);
				variables.push_back(pose.get());
				pose_variables.push_back(std::move(pose));
			}

			const auto &fNvrs = mesh->getFNormals();
			const auto &fCtrs = mesh->getFCenters();
			std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptFactorSymTextureMeshDepthMatch>> factors;
			std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
			factors.reserve(4096);
			observation_count_out = 0;

			using TextureMeshDepthMatch = OPTIMIZE_KEY_LYJ::OptFactorSymTextureMeshDepthMatch::DepthMatch;
			struct PendingTextureMeshFactor
			{
				uint32_t src_img_id = 0;
				uint32_t dst_img_id = 0;
				TextureMeshDepthMatch depth_match;
			};
			std::vector<PendingTextureMeshFactor> pending_factors;
			std::map<std::pair<uint32_t, uint32_t>, size_t> pending_factor_ids;

			auto is_valid_directional_match = [&](const MatchDataTex *match_data,
												  const FrameDataTex *src_frame,
												  const FrameDataTex *dst_frame,
												  const cv::DMatch &dmatch,
												  int match_index) -> bool
			{
				if (match_data == nullptr || src_frame == nullptr || dst_frame == nullptr)
				{
					return false;
				}
				if (match_index < 0 ||
					match_index >= static_cast<int>(match_data->orbMatchInliers.size()) ||
					match_data->orbMatchInliers[static_cast<size_t>(match_index)] == 0)
				{
					return false;
				}
				const int src_kp_id = dmatch.queryIdx;
				const int dst_kp_id = dmatch.trainIdx;
				if (src_kp_id < 0 || dst_kp_id < 0 ||
					src_kp_id >= static_cast<int>(src_frame->orbKeypoints.size()) ||
					dst_kp_id >= static_cast<int>(dst_frame->orbKeypoints.size()) ||
					src_kp_id >= static_cast<int>(src_frame->fIds.size()) ||
					src_kp_id >= static_cast<int>(src_frame->keypointDepths.size()))
				{
					return false;
				}

				const int src_fid = src_frame->fIds[static_cast<size_t>(src_kp_id)];
				if (src_fid < 0 || src_fid >= mesh->getFn())
				{
					return false;
				}

				const float src_depth = src_frame->keypointDepths[static_cast<size_t>(src_kp_id)];
				if (!std::isfinite(src_depth) || src_depth <= 1e-6f)
				{
					return false;
				}

				if (options.reject_by_face_center_distance)
				{
					if (dst_kp_id >= static_cast<int>(dst_frame->fIds.size()))
					{
						return false;
					}
					const int dst_fid = dst_frame->fIds[static_cast<size_t>(dst_kp_id)];
					if (dst_fid < 0 || dst_fid >= mesh->getFn())
					{
						return false;
					}
					const auto &src_center = fCtrs[static_cast<size_t>(src_fid)];
					const auto &dst_center = fCtrs[static_cast<size_t>(dst_fid)];
					if ((src_center - dst_center).norm() >
						static_cast<float>(options.max_face_center_distance / static_cast<double>(iter + 1)))
					{
						return false;
					}
				}
				return true;
			};

			auto add_depth_match_group = [&](MatchDataTex *match_data,
											 uint32_t src_img_id,
											 uint32_t dst_img_id,
											 bool forward)
			{
				if (match_data == nullptr ||
					src_img_id >= frames.size() ||
					dst_img_id >= frames.size())
				{
					return;
				}
				FrameDataTex *src_frame = frames[static_cast<size_t>(src_img_id)];
				FrameDataTex *dst_frame = frames[static_cast<size_t>(dst_img_id)];

				const std::pair<uint32_t, uint32_t> key(src_img_id, dst_img_id);
				auto iter_pending = pending_factor_ids.find(key);
				if (iter_pending == pending_factor_ids.end())
				{
					iter_pending = pending_factor_ids.emplace(key, pending_factors.size()).first;
					PendingTextureMeshFactor pending;
					pending.src_img_id = src_img_id;
					pending.dst_img_id = dst_img_id;
					pending.depth_match.srcFrame = src_frame;
					pending.depth_match.dstFrame = dst_frame;
					pending_factors.push_back(std::move(pending));
				}

				TextureMeshDepthMatch &depth_match = pending_factors[iter_pending->second].depth_match;
				for (int match_index = 0; match_index < static_cast<int>(match_data->orbMatches.size()); ++match_index)
				{
					const cv::DMatch &dmatch = match_data->orbMatches[static_cast<size_t>(match_index)];
					cv::DMatch directional_match;
					directional_match.queryIdx = forward ? dmatch.queryIdx : dmatch.trainIdx;
					directional_match.trainIdx = forward ? dmatch.trainIdx : dmatch.queryIdx;
					directional_match.imgIdx = dmatch.imgIdx;
					directional_match.distance = dmatch.distance;
					if (!is_valid_directional_match(match_data, src_frame, dst_frame, directional_match, match_index))
					{
						continue;
					}

					depth_match.orbMatches.push_back(directional_match);
					++observation_count_out;
				}
			};

			for (MatchDataTex *match : matches)
			{
				if (match == nullptr || match->orbMatches.empty())
				{
					continue;
				}
				uint32_t img_id1 = 0;
				uint32_t img_id2 = 0;
				MatchDataAbr::uint64toTwoUint32(match->id, img_id1, img_id2);
				add_depth_match_group(match, img_id1, img_id2, true);
				if (options.bidirectional_matches)
				{
					add_depth_match_group(match, img_id2, img_id1, false);
				}
			}
			if (observation_count_out == 0)
			{
				std::cerr << "[texture-mesh-joint] iter=" << iter
						  << " has no matched features with valid mesh depth\n";
				return false;
			}

			factors.reserve(pending_factors.size());
			factor_ptrs.reserve(pending_factors.size() + line_constraints.size());
			for (PendingTextureMeshFactor &pending : pending_factors)
			{
				if (pending.depth_match.orbMatches.empty())
				{
					continue;
				}
				// Fixed rig sub-cameras share the main-camera pose variable: tell the
				// factor its effective Twc = Twc_main * T_main_sub.
				auto setRigExtrinsic = [](const FrameDataTex *frame, bool &hasExtrinsic,
					Eigen::Matrix3d &rigR, Eigen::Vector3d &rigT)
				{
					const auto *multi = dynamic_cast<const MultiFrameDataTex *>(frame);
					if (multi == nullptr || multi->cameraRig == nullptr || !multi->fixedRig ||
						multi->subTexId == multi->cameraRig->mainCameraId)
						return;
					const auto iter = multi->cameraRig->subCameraToMain.find(multi->subTexId);
					if (iter == multi->cameraRig->subCameraToMain.end())
						return;
					hasExtrinsic = true;
					rigR = iter->second.getR();
					rigT = iter->second.gett();
				};
				setRigExtrinsic(pending.depth_match.srcFrame, pending.depth_match.srcHasRigExtrinsic,
					pending.depth_match.srcRigR, pending.depth_match.srcRigT);
				setRigExtrinsic(pending.depth_match.dstFrame, pending.depth_match.dstHasRigExtrinsic,
					pending.depth_match.dstRigR, pending.depth_match.dstRigT);
				// Fixed rig: a cross-camera pair of the same capture maps both
				// views to the same pose variable; the depth factor assumes two
				// independent variables, so skip such pairs.
				if (view_to_var[pending.src_img_id] == view_to_var[pending.dst_img_id])
					continue;
				auto factor = std::make_unique<OPTIMIZE_KEY_LYJ::OptFactorSymTextureMeshDepthMatch>(
					static_cast<size_t>(view_to_var[pending.src_img_id]),
					static_cast<size_t>(view_to_var[pending.dst_img_id]),
					std::move(pending.depth_match),
					options.reprojection_weight,
					options.plane_weight,
					options.robust_scale);
				factor->setFaceGeometry(&fCtrs, &fNvrs);
				factor_ptrs.push_back(factor.get());
				factors.push_back(std::move(factor));
			}

			std::map<std::pair<int, int>, std::vector<const SurfacePointLineConstraint *>>
				line_constraints_by_pair;
			for (const SurfacePointLineConstraint &constraint : line_constraints)
			{
				if (constraint.view_i < 0 || constraint.view_j < 0 ||
					constraint.view_i == constraint.view_j ||
					constraint.view_i >= static_cast<int>(frames.size()) ||
					constraint.view_j >= static_cast<int>(frames.size()) ||
					constraint.feature_i == nullptr || constraint.feature_j == nullptr ||
					!constraint.feature_i->point_valid || !constraint.feature_j->line_valid)
				{
					continue;
				}
				line_constraints_by_pair[{constraint.view_i, constraint.view_j}].push_back(&constraint);
			}
			factor_count_out = factors.size();
			using SurfaceMeasurement =
				OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine::MeasurementRef;
			std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine>> line_factors;
			line_factors.reserve(line_constraints_by_pair.size());
			line_constraint_count_out = 0;
			for (const auto &entry : line_constraints_by_pair)
			{
				std::vector<SurfaceMeasurement> measurements;
				measurements.reserve(entry.second.size());
				for (const SurfacePointLineConstraint *constraint : entry.second)
				{
					SurfaceMeasurement measurement;
					measurement.pointI = constraint->feature_i->point_camera.data();
					measurement.pointJ = constraint->feature_j->point_camera.data();
					measurement.normalJ = constraint->feature_j->plane_normal_camera.data();
					measurement.crossNormalJ = constraint->feature_j->cross_plane_normal_camera.data();
					measurements.push_back(measurement);
				}
				auto factor = std::make_unique<OPTIMIZE_KEY_LYJ::OptFactorSymSurfacePointLine>(
					static_cast<size_t>(view_to_var[static_cast<size_t>(entry.first.first)]),
					static_cast<size_t>(view_to_var[static_cast<size_t>(entry.first.second)]),
					std::move(measurements),
					joint_options.surface_line.weight,
					joint_options.surface_line.robust_scale);
				line_constraint_count_out += factor->measurementCount();
				factor_ptrs.push_back(factor.get());
				line_factors.push_back(std::move(factor));
			}
			if (factor_ptrs.empty())
			{
				return false;
			}

			OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option option;
			option.convergence.maxIter = options.update_depth_from_mesh_each_iteration
								 ? 1
								 : std::max(1, options.max_iter);
			option.normalDamping = 1e-3;
			option.verbose = false;
			OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_option;
			solver_option.damping = 1e-3;
			solver_option.verbose = option.verbose;
			std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr *> optimizer_variables = variables;
			OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
				option, std::move(optimizer_variables), std::move(factor_ptrs),
				std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_option));
			if (!optimizer.run())
			{
				std::cerr << "[texture-mesh-joint] iter=" << iter
						  << " optimizer failed with " << observation_count_out
						  << " observations\n";
				return false;
			}

			error_out = 0.0;
			for (const auto &factor : factors)
			{
				if (!factor)
				{
					continue;
				}
				OPTIMIZE_KEY_LYJ::OptFactorMatrix mat;
				if (factor->cal_hessian(variables, mat) == 0 && std::isfinite(mat.error_))
				{
					error_out += mat.error_;
				}
			}
			for (const auto &factor : line_factors)
			{
				OPTIMIZE_KEY_LYJ::OptFactorMatrix mat;
				if (factor->cal_hessian(variables, mat) == 0 && std::isfinite(mat.error_))
				{
					error_out += mat.error_;
				}
			}
			if (error_out >= last_error)
			{
				std::cerr << "[texture-mesh-joint] iter=" << iter
						  << " did not reduce error: " << error_out
						  << " >= " << last_error << "\n";
				// return false;
			}

			for (int i = 0; i < static_cast<int>(frames.size()); ++i)
			{
				if (frames[static_cast<size_t>(i)] == nullptr)
					continue;
				const int var_id = view_to_var[static_cast<size_t>(i)];
				if (var_id < 0)
					continue;
				const Eigen::Matrix<double, 3, 4> Twc = pose_variables[static_cast<size_t>(var_id)]->getEigen();
				const COMMON_LYJ::Pose3D pose = poseTcwFromOptimizerTwc(Twc);
				auto *multi = dynamic_cast<MultiFrameDataTex *>(frames[static_cast<size_t>(i)]);
				if (multi != nullptr && multi->cameraRig != nullptr && multi->fixedRig)
				{
					// The shared rig variable stores the main-camera pose (Tcw);
					// sub-camera poses are derived through the rig by getTcw().
					multi->Tcw = pose;
				}
				else
				{
					frames[static_cast<size_t>(i)]->setTcw(pose);
				}
				frames[static_cast<size_t>(i)]->syncToPose();
			}
			return true;
		};

		// NOTE: a fixed face subset from iteration 0 measured no speedup (the GPU
		// rasterization is not the bottleneck in the sparse path) and lost
		// observations, so keep all faces and only use the sparse keypoint readback.
		const std::vector<std::vector<uint32_t>> noFaceSubset;
		for (int iter = 0; iter < std::max(1, options.max_iter); ++iter)
		{
			if (options.update_depth_from_mesh_each_iteration)
			{
				if (projector)
				{
					if (iter == 0)
					{
						// GPU (CUDA/Vulkan) depth projection, pinhole and fisheye.
						ExtractorTex::generate3DInfo(projector.get(), frames, thread_num);
					}
					else
					{
						// Same full projection, but only the keypoint depth/fid
						// pixels are read back to the host.
						ExtractorTex::generate3DInfoSparse(projector.get(), frames, thread_num, noFaceSubset);
					}
				}
				else if (options.remap_depth_from_mesh)
				{
					options.remap_depth_from_mesh();
				}
				else
				{
					return false;
				}
			}
			double current_error = 0.0;
			size_t current_observation_count = 0;
			int current_line_constraint_count = 0;
			size_t current_factor_count = 0;
			if (!run_one_iteration(iter, current_error, current_observation_count,
							   current_line_constraint_count, current_factor_count))
			{
				break;
			}
			last_error = current_error;
			last_observation_count = current_observation_count;
			last_line_constraint_count = current_line_constraint_count;
			++finished_iterations;
			std::cout << "[texture-mesh-joint] iter=" << iter
					  << " observations=" << current_observation_count
					  << " factors=" << current_factor_count
					  << " final_err=" << current_error
					  << " mean_err=" << (current_factor_count > 0 ? current_error / static_cast<double>(current_factor_count) : 0.0)
					  << "\n";
		}

		const bool ok = finished_iterations > 0;
		if (result != nullptr)
		{
			result->ok = ok;
			result->iterations = finished_iterations;
			result->texture_observation_count = last_observation_count;
			result->line_constraint_count = last_line_constraint_count;
			result->final_error = ok ? last_error : 0.0;
		}
		return ok;
	}

	bool OptimizerTex::optimizeMeshDepthPoseKeyDrive(
		COMMON_LYJ::BaseTriMesh *mesh,
		std::vector<FrameDataTex *> &frames,
		std::vector<MatchDataTex *> &matches,
		const MeshDepthPoseOptions &options,
		MeshDepthPoseResult *result)
	{
		TextureMeshJointOptions joint_options;
		joint_options.max_iter = options.max_iter;
		joint_options.reprojection_weight = options.reprojection_weight;
		joint_options.plane_weight = options.plane_weight;
		joint_options.robust_scale = options.robust_scale;
		joint_options.update_depth_from_mesh_each_iteration = true;
		joint_options.bidirectional_matches = true;
		TextureMeshJointResult joint_result;
		const bool ok = optimizeTextureMeshJoint(mesh, frames, matches, joint_options, &joint_result);
		if (result != nullptr)
		{
			result->ok = joint_result.ok;
			result->iterations = joint_result.iterations;
			result->observation_count = joint_result.observation_count;
			result->final_error = joint_result.final_error;
		}
		return ok;
	}

}
