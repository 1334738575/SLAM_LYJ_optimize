#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/Factor/SymFactor.h"
#include "optimizerImp/Factor/MultiCameraFisheyeFactor.h"
#include "optimizerImp/PoseVariableUtils.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <deque>
#include <iostream>
#include <memory>
#include <set>
#include <map>
#include <utility>
#include <vector>

namespace SLAM_LYJ_Tex
{
	using optimizer_imp::poseTcwFromOptimizerTwc;
	using optimizer_imp::setPoseVarData;

	namespace
	{
		// Reserve each chunk before exposing factor pointers to the optimizer.
		template <typename T>
		class FactorStorage
		{
		public:
			template <typename... Args>
			T* emplace(Args&&... args)
			{
				if (chunks_.empty() || chunks_.back().size() == chunks_.back().capacity())
					chunks_.emplace_back().reserve(4096);
				return &chunks_.back().emplace_back(std::forward<Args>(args)...);
			}

		private:
			std::deque<std::vector<T>> chunks_;
		};

		bool isFinitePointTex(const cv::Point3d& point)
		{
			return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
		}

		bool hasPositiveDepthTex(const COMMON_LYJ::CameraModule& camera,
			const COMMON_LYJ::Pose3D& Tcw, const cv::Point3d& point)
		{
			const Eigen::Vector3d x_cam = Tcw * Eigen::Vector3d(point.x, point.y, point.z);
			return camera.getType() == COMMON_LYJ::FISHEYE
				? x_cam.norm() > 1e-6
				: x_cam(2) > 1e-6;
		}

		bool isActiveIndexTex(const std::set<int>& active_ids, int id)
		{
			return active_ids.empty() || active_ids.count(id) > 0;
		}

		double reprojectionErrorSqTex(
			const COMMON_LYJ::CameraModule& cam,
			const COMMON_LYJ::Pose3D& Tcw,
			const cv::Point3d& point,
			const cv::Point2f& uv)
		{
			const Eigen::Vector3d pc = Tcw * Eigen::Vector3d(point.x, point.y, point.z);
			if (!pc.allFinite() || (cam.getType() == COMMON_LYJ::FISHEYE ? pc.norm() <= 1e-6 : pc(2) <= 1e-6))
			{
				return DBL_MAX;
			}
			const double inv_z = 1.0 / pc(2);
			Eigen::Vector2d projected;
			cam.world2Image(pc, projected);
			const double x = projected.x();
			const double y = projected.y();
			const double dx = x - static_cast<double>(uv.x);
			const double dy = y - static_cast<double>(uv.y);
			return dx * dx + dy * dy;
		}

		int filterLandmarkObservationsByReprojectionTex(
			std::vector<FrameDataTex*>& frames,
			std::vector<Landmark*>& landmarks,
			double max_reprojection_sq_error)
		{
			int removed_count = 0;
			for (Landmark* landmark : landmarks)
			{
				if (landmark == nullptr || !isFinitePointTex(landmark->position))
				{
					continue;
				}
				std::vector<std::pair<int, int>> kept;
				kept.reserve(landmark->observations.size());
				for (const auto& observation : landmark->observations)
				{
					const int view_id = observation.first;
					const int keypoint_id = observation.second;
					bool keep = false;
					if (view_id >= 0 && view_id < static_cast<int>(frames.size()) &&
						frames[view_id] != nullptr &&
						frames[view_id]->registered &&
						keypoint_id >= 0 &&
						keypoint_id < static_cast<int>(frames[view_id]->orbKeypoints.size()))
					{
						const double error_sq = reprojectionErrorSqTex(
							*frames[view_id]->cam,
							frames[view_id]->getTcw(),
							landmark->position,
							frames[view_id]->orbKeypoints[static_cast<size_t>(keypoint_id)].pt);
						keep = error_sq <= max_reprojection_sq_error;
					}
					if (keep)
					{
						kept.push_back(observation);
					}
					else
					{
						if (view_id >= 0 && view_id < static_cast<int>(frames.size()) &&
							frames[view_id] != nullptr &&
							keypoint_id >= 0 &&
							keypoint_id < static_cast<int>(frames[view_id]->keypoint_to_landmark.size()) &&
							frames[view_id]->keypoint_to_landmark[static_cast<size_t>(keypoint_id)] == landmark->id)
						{
							frames[view_id]->keypoint_to_landmark[static_cast<size_t>(keypoint_id)] = -1;
						}
						++removed_count;
					}
				}
				landmark->observations.swap(kept);
			}
			return removed_count;
		}

	}

	bool OptimizerTex::optimizeLandmarksKeyDrive(
		std::vector<FrameDataTex*>& frames,
		std::vector<Landmark*>& landmarks,
		const LandmarkOptimizeOptions& options,
		LandmarkOptimizeResult* result)
	{
		if (result != nullptr)
		{
			*result = LandmarkOptimizeResult{};
		}
		if (frames.size() < 2 || landmarks.empty())
		{
			return false;
		}

		std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarAbr>> pose_variables;
		std::vector<OPTIMIZE_KEY_LYJ::OptVarSymPoint3> point_variables;
		std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymFisheyeCamera8>> camera_variables;
		std::vector<int> camera_variable_ids;
		std::vector<std::vector<double>> initial_camera_parameters;
		std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*> variables;
		std::vector<int> view_to_var(frames.size(), -1);
		std::vector<int> view_to_camera_var(frames.size(), -1);
		std::vector<int> point_storage_to_landmark;
		pose_variables.reserve(frames.size());
		point_variables.reserve(landmarks.size());
		point_storage_to_landmark.reserve(landmarks.size());
		variables.reserve(frames.size() + landmarks.size() + frames.size());

		// Keep one optimization variable per distinct fisheye calibration. Frames
		// with byte-for-byte identical parameters share that variable.
		for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
		{
			FrameDataTex* frame = frames[static_cast<size_t>(view_id)];
			if (frame != nullptr && frame->registered && frame->cam &&
				frame->cam->getType() == COMMON_LYJ::FISHEYE)
			{
				const std::vector<double>& values = frame->cam->parameters();
				if (values.size() != 8)
					return false;
				int camera_var_id = -1;
				for (int previous_view = 0; previous_view < view_id; ++previous_view)
				{
					if (view_to_camera_var[static_cast<size_t>(previous_view)] < 0 ||
						frames[static_cast<size_t>(previous_view)] == nullptr)
						continue;
					if (frames[static_cast<size_t>(previous_view)]->cam->parameters() == values)
					{
						camera_var_id = view_to_camera_var[static_cast<size_t>(previous_view)];
						break;
					}
				}
				if (camera_var_id < 0)
				{
					auto camera_variable = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymFisheyeCamera8>();
					camera_variable->setData(values.data());
					camera_variable->isKey_ = true;
					camera_variable->fixed_ = !options.optimize_fisheye_intrinsics;
					camera_var_id = static_cast<int>(variables.size());
					variables.push_back(camera_variable.get());
					camera_variable_ids.push_back(camera_var_id);
					initial_camera_parameters.push_back(values);
					camera_variables.push_back(std::move(camera_variable));
				}
				view_to_camera_var[static_cast<size_t>(view_id)] = camera_var_id;
			}
		}

		int pose_count = 0;
		auto fixedRigView = [&](const FrameDataTex* frame) -> const MultiFrameDataTex*
		{
			const auto* multi = dynamic_cast<const MultiFrameDataTex*>(frame);
			return options.enforce_rig_extrinsics && multi && multi->fixedRig && multi->cameraRig
				? multi : nullptr;
		};
		std::map<std::pair<const MultiCameraRig*, unsigned int>, int> rig_pose_vars;
		for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
		{
			FrameDataTex* frame = frames[static_cast<size_t>(view_id)];
			if (frame == nullptr || !frame->registered || !isActiveIndexTex(options.active_views, view_id))
			{
				continue;
			}
			const auto* multi = fixedRigView(frame);
			if (multi)
			{
				auto [entry, inserted] = rig_pose_vars.emplace(
					std::make_pair(multi->cameraRig, multi->frameId), static_cast<int>(variables.size()));
				if (!inserted)
				{
					view_to_var[view_id] = entry->second;
					if (options.fixed_views.count(view_id))
						variables[entry->second]->fixed_ = true;
					continue;
				}
			}
			// Rig factors apply the extrinsic. The shared variable always describes
			// the main camera, even if the first observation is from a sub-camera.
			auto pose = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6>();
			setPoseVarData(*pose, multi ? multi->Tcw : frame->getTcw());
			pose->isKey_ = true;
			pose->fixed_ = options.fixed_views.count(view_id) > 0 || (options.fixed_views.empty() && pose_count == 0);
			view_to_var[static_cast<size_t>(view_id)] = static_cast<int>(variables.size());
			variables.push_back(pose.get());
			pose_variables.push_back(std::move(pose));
			++pose_count;
		}
		if (pose_count < 2)
		{
			return false;
		}

		FactorStorage<OPTIMIZE_KEY_LYJ::OptFactorSymReprojectionPinhole> pinhole_factors;
		FactorStorage<OPTIMIZE_KEY_LYJ::OptFactorSymReprojectionFisheye> fisheye_factors;
		FactorStorage<OPTIMIZE_KEY_LYJ::OptFactorSymMultiCameraReprojectionFisheye> rig_factors;
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorSymFisheyeCameraPrior> priors;
		priors.reserve(camera_variables.size());
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr*> factors;
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr*> factor_ptrs;
		std::vector<int> last_landmark_in_view(frames.size(), -1);
		std::vector<std::pair<int, int>> valid_observations;
		const int min_observations = std::max(2, options.min_observations_per_landmark);
		int observation_count = 0;
		int skipped_landmarks = 0;
		for (int landmark_id = 0; landmark_id < static_cast<int>(landmarks.size()); ++landmark_id)
		{
			Landmark* landmark = landmarks[static_cast<size_t>(landmark_id)];
			if (landmark == nullptr ||
				!isFinitePointTex(landmark->position) ||
				!isActiveIndexTex(options.active_landmarks, landmark_id))
			{
				++skipped_landmarks;
				continue;
			}

			valid_observations.clear();
			for (const auto& observation : landmark->observations)
			{
				const int view_id = observation.first;
				const int keypoint_id = observation.second;
				if (view_id < 0 || view_id >= static_cast<int>(frames.size()) ||
					view_to_var[static_cast<size_t>(view_id)] < 0 ||
					keypoint_id < 0 ||
					frames[static_cast<size_t>(view_id)] == nullptr ||
					keypoint_id >= static_cast<int>(frames[static_cast<size_t>(view_id)]->orbKeypoints.size()) ||
					last_landmark_in_view[view_id] == landmark_id)
				{
					continue;
				}
				last_landmark_in_view[view_id] = landmark_id;
				if (hasPositiveDepthTex(*frames[view_id]->cam, frames[view_id]->getTcw(), landmark->position))
					valid_observations.push_back(observation);
			}
			if (static_cast<int>(valid_observations.size()) < min_observations)
			{
				++skipped_landmarks;
				continue;
			}

			auto& point = point_variables.emplace_back();
			point.isKey_ = false;
			point.fixed_ = options.fixed_landmarks.count(landmark_id) > 0;
			double data[3] = { landmark->position.x, landmark->position.y, landmark->position.z };
			point.setData(data);
			const size_t point_var_id = variables.size();
			point_storage_to_landmark.push_back(landmark_id);
			variables.push_back(&point);

			const size_t factor_begin = factors.size();
			for (const auto& [view_id, keypoint_id] : valid_observations)
			{
				const FrameDataTex* frame = frames[static_cast<size_t>(view_id)];
				const cv::Point2f& uv = frame->orbKeypoints[static_cast<size_t>(keypoint_id)].pt;
				const int camera_var_id = view_to_camera_var[static_cast<size_t>(view_id)];
				const auto* multi = fixedRigView(frame);
				const bool fixed_rig_subcamera = multi &&
					multi->subTexId != multi->cameraRig->mainCameraId &&
					frame->cam->getType() == COMMON_LYJ::FISHEYE;
				if (fixed_rig_subcamera)
				{
					const auto iter = multi->cameraRig->subCameraToMain.find(multi->subTexId);
					if (iter == multi->cameraRig->subCameraToMain.end())
						continue;
					auto* factor = rig_factors.emplace(
						static_cast<size_t>(view_to_var[static_cast<size_t>(view_id)]),
						point_var_id, frame->cam.get(), iter->second,
						static_cast<double>(uv.x), static_cast<double>(uv.y), options.robust_scale);
					factors.push_back(factor);
				}
				else if (camera_var_id >= 0 && frame->cam->getType() == COMMON_LYJ::FISHEYE)
				{
					auto* factor = fisheye_factors.emplace(
						static_cast<size_t>(view_to_var[static_cast<size_t>(view_id)]),
						point_var_id,
						static_cast<size_t>(camera_var_id),
						static_cast<double>(uv.x), static_cast<double>(uv.y), options.robust_scale);
					factors.push_back(factor);
				}
				else
				{
					auto* factor = pinhole_factors.emplace(
						static_cast<size_t>(view_to_var[static_cast<size_t>(view_id)]),
						point_var_id,
						static_cast<double>(uv.x), static_cast<double>(uv.y),
						frame->cam->fx(), frame->cam->fy(), frame->cam->cx(), frame->cam->cy(),
						options.robust_scale);
					factors.push_back(factor);
				}
				++observation_count;
			}
			if (factors.size() - factor_begin >= static_cast<size_t>(min_observations))
				factor_ptrs.insert(factor_ptrs.end(), factors.begin() + factor_begin, factors.end());
		}
		if (factor_ptrs.empty() || observation_count < 30)
		{
			return false;
		}

		if (options.optimize_fisheye_intrinsics &&
			options.use_fisheye_camera_prior && !camera_variables.empty())
		{
			for (size_t camera_index = 0; camera_index < camera_variables.size(); ++camera_index)
			{
				const auto &camera_variable = camera_variables[camera_index];
				Eigen::Matrix<double, 8, 1> prior_mean;
				Eigen::Matrix<double, 8, 1> prior_sigma;
				for (int i = 0; i < 8; ++i)
				{
					prior_mean(i) = initial_camera_parameters[camera_index][static_cast<size_t>(i)];
					prior_sigma(i) = options.fisheye_camera_prior_sigma[static_cast<size_t>(i)];
					if (!std::isfinite(prior_sigma(i)) || prior_sigma(i) <= 0.0)
						return false;
				}
				auto& prior_factor = priors.emplace_back(
					static_cast<size_t>(camera_variable_ids[camera_index]), prior_mean, prior_sigma);
				factor_ptrs.push_back(&prior_factor);
				factors.push_back(&prior_factor);
			}

			std::cout << "[global-ba] fisheye_camera_variables=" << camera_variables.size() << "\n";
		}

		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option option;
		option.convergence.maxIter = std::clamp(options.max_iter, 1, 10);
		option.normalDamping = 1e-6;
		option.verbose = false;
		OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_option;
		solver_option.damping = 1e-3;
		solver_option.verbose = option.verbose;
		std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*> optimizer_variables = variables;
		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
			option, std::move(optimizer_variables), std::move(factor_ptrs),
			std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_option));
		if (!optimizer.run())
		{
			return false;
		}

		for (size_t view_id = 0; view_id < frames.size(); ++view_id)
		{
			auto* frame = frames[view_id];
			const auto* multi = fixedRigView(frame);
			int var_id = view_to_var[view_id];
			if (multi && var_id < 0)
			{
				const auto entry = rig_pose_vars.find({multi->cameraRig, multi->frameId});
				if (entry != rig_pose_vars.end())
					var_id = entry->second;
			}
			if (var_id < 0 || !frame)
				continue;
			const auto* pose = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6*>(variables[var_id]);
			const COMMON_LYJ::Pose3D optimized_tcw = poseTcwFromOptimizerTwc(pose->getEigen());
			if (multi)
				frame->Tcw = optimized_tcw;
			else
				frame->setTcw(optimized_tcw);
			frame->syncToPose();
		}
		for (int point_storage_id = 0; point_storage_id < static_cast<int>(point_variables.size()); ++point_storage_id)
		{
			const int landmark_id = point_storage_to_landmark[static_cast<size_t>(point_storage_id)];
			if (landmark_id < 0 || landmark_id >= static_cast<int>(landmarks.size()) ||
				landmarks[static_cast<size_t>(landmark_id)] == nullptr)
			{
				continue;
			}
			const Eigen::Vector3d point = point_variables[point_storage_id].getEigen();
			landmarks[static_cast<size_t>(landmark_id)]->position = cv::Point3d(point(0), point(1), point(2));
			landmarks[static_cast<size_t>(landmark_id)]->syncToPoint();
		}
		if (!camera_variables.empty())
		{
			for (size_t camera_index = 0; camera_index < camera_variables.size(); ++camera_index)
			{
				const auto &camera_variable = camera_variables[camera_index];
				const double* values = camera_variable->getData();
				for (int view_id = 0; view_id < static_cast<int>(frames.size()); ++view_id)
					if (view_to_camera_var[static_cast<size_t>(view_id)] ==
						camera_variable_ids[camera_index] &&
						frames[static_cast<size_t>(view_id)] != nullptr)
						frames[static_cast<size_t>(view_id)]->cam->parameters().assign(values, values + 8);
				std::cout << "[global-ba] fisheye_camera[" << camera_index << "] "
						  << values[0] << " " << values[1] << " " << values[2] << " " << values[3] << "\n";
				if (options.use_fisheye_camera_prior)
				{
					std::cout << "[global-ba] fisheye_camera_delta_sigma[" << camera_index << "]";
					for (int i = 0; i < 8; ++i)
						std::cout << " " <<
							(values[i] - initial_camera_parameters[camera_index][static_cast<size_t>(i)]) /
							options.fisheye_camera_prior_sigma[static_cast<size_t>(i)];
					std::cout << "\n";
				}
			}
		}
		double final_error = 0.0;
		OPTIMIZE_KEY_LYJ::OptFactorMatrix mat;
		for (const auto* factor : factors)
		{
			if (!factor)
			{
				continue;
			}
			int ret = 0;
			if (auto* pinhole_factor = dynamic_cast<const OPTIMIZE_KEY_LYJ::OptFactorSymReprojectionPinhole*>(factor))
				ret = pinhole_factor->cal_hessian(variables, mat);
			else if (auto* fisheye_factor = dynamic_cast<const OPTIMIZE_KEY_LYJ::OptFactorSymReprojectionFisheye*>(factor))
				ret = fisheye_factor->cal_hessian(variables, mat);
			else if (auto* rig_factor = dynamic_cast<const OPTIMIZE_KEY_LYJ::OptFactorSymMultiCameraReprojectionFisheye*>(factor))
				ret = rig_factor->cal_hessian(variables, mat);
			else if (auto* prior_factor = dynamic_cast<const OPTIMIZE_KEY_LYJ::OptFactorSymFisheyeCameraPrior*>(factor))
				ret = prior_factor->cal_hessian(variables, mat);
			if (ret == 0 && std::isfinite(mat.error_))
			{
				final_error += mat.error_;
			}
		}

		int removed_count = 0;
		if (options.filter_observations)
		{
			removed_count = filterLandmarkObservationsByReprojectionTex(
				frames,
				landmarks,
				options.max_reprojection_sq_error);
		}

		std::cout << "[global-ba] optimized poses=" << pose_count
			<< " points=" << point_variables.size()
			<< " obs=" << observation_count
			<< " skipped_points=" << skipped_landmarks
			<< " removed_obs=" << removed_count
			<< " final_err=" << final_error
			<< " robust_scale=" << options.robust_scale << "\n";

		if (result != nullptr)
		{
			result->ok = true;
			result->optimized_pose_count = pose_count;
			result->optimized_point_count = static_cast<int>(point_variables.size());
			result->observation_count = observation_count;
			result->removed_observation_count = removed_count;
			result->final_error = final_error;
		}
		return true;
	}

}
