#include "optimizerTex.h"

#include "optimizerImp/PoseVariableUtils.h"

#include <cmath>
#include <set>

namespace SLAM_LYJ_Tex
{
	namespace
	{
		bool hasPositiveDepthTex(const COMMON_LYJ::Pose3D& Tcw, const cv::Point3d& point)
		{
			const Eigen::Vector3d x_cam = Tcw * Eigen::Vector3d(point.x, point.y, point.z);
			return x_cam(2) > 1e-6;
		}

		bool isActiveIndexTex(const std::set<int>& active_ids, int id)
		{
			return active_ids.empty() || active_ids.count(id) > 0;
		}

	}

	OptimizerTex::OptimizerTex() = default;

	OptimizerTex::~OptimizerTex() = default;

	Eigen::Matrix3d OptimizerTex::projectToSO3(const Eigen::Matrix3d& rotation)
	{
		return optimizer_imp::projectToSO3(rotation);
	}

	void OptimizerTex::clearState()
	{
		frameDatas_.clear();
		landmarks_.clear();
		activeViews_.clear();
		activeLandmarks_.clear();
		fixedViews_.clear();
		fixedLandmarks_.clear();
		observationCount_ = 0;
		optimizedPoseCount_ = 0;
		optimizedPointCount_ = 0;
		lastError_ = 0.0;
	}

	bool OptimizerTex::isActiveView(int viewId) const
	{
		return isActiveIndexTex(activeViews_, viewId);
	}

	bool OptimizerTex::isActiveLandmark(int landmarkId) const
	{
		return isActiveIndexTex(activeLandmarks_, landmarkId);
	}

	int OptimizerTex::countValidObservations(int landmarkId) const
	{
		if (landmarkId < 0 ||
			landmarkId >= static_cast<int>(landmarks_.size()) ||
			landmarks_[static_cast<size_t>(landmarkId)] == nullptr ||
			!isActiveLandmark(landmarkId))
		{
			return 0;
		}
		int valid_observations = 0;
		std::set<int> used_views;
		const Landmark* landmark = landmarks_[static_cast<size_t>(landmarkId)];
		for (const auto& observation : landmark->observations)
		{
			const int view_id = observation.first;
			const int keypoint_id = observation.second;
			if (view_id < 0 || view_id >= static_cast<int>(frameDatas_.size()) ||
				!isActiveView(view_id) ||
				frameDatas_[static_cast<size_t>(view_id)] == nullptr ||
				!frameDatas_[static_cast<size_t>(view_id)]->registered ||
				keypoint_id < 0 ||
				keypoint_id >= static_cast<int>(frameDatas_[static_cast<size_t>(view_id)]->orbKeypoints.size()) ||
				!used_views.insert(view_id).second ||
				!hasPositiveDepthTex(frameDatas_[static_cast<size_t>(view_id)]->getTcw(), landmark->position))
			{
				continue;
			}
			++valid_observations;
		}
		return valid_observations;
	}

	bool OptimizerTex::setData(std::vector<FrameDataTex*>& frameDatas, std::vector<Landmark*>& landmarks)
	{
		const std::set<int> emptySet;
		return setData(frameDatas, landmarks, emptySet, emptySet, emptySet, emptySet);
	}

	bool OptimizerTex::setData(std::vector<FrameDataTex*>& frameDatas,
		std::vector<Landmark*>& landmarks,
		const std::set<int>& activeViews,
		const std::set<int>& activeLandmarks,
		const std::set<int>& fixedViews,
		const std::set<int>& fixedLandmarks)
	{
		clearState();
		frameDatas_ = frameDatas;
		landmarks_ = landmarks;
		activeViews_ = activeViews;
		activeLandmarks_ = activeLandmarks;
		fixedViews_ = fixedViews;
		fixedLandmarks_ = fixedLandmarks;

		int active_pose_count = 0;
		for (int view_id = 0; view_id < static_cast<int>(frameDatas_.size()); ++view_id)
		{
			if (frameDatas_[static_cast<size_t>(view_id)] != nullptr &&
				frameDatas_[static_cast<size_t>(view_id)]->registered &&
				isActiveView(view_id))
			{
				++active_pose_count;
			}
		}
		return active_pose_count >= 2;
	}

	bool OptimizerTex::buildGlobalObservationFactors()
	{
		observationCount_ = 0;
		optimizedPointCount_ = 0;
		for (int landmark_id = 0; landmark_id < static_cast<int>(landmarks_.size()); ++landmark_id)
		{
			const int valid_observations = countValidObservations(landmark_id);
			if (valid_observations < 2)
			{
				continue;
			}
			++optimizedPointCount_;
			observationCount_ += valid_observations;
		}
		optimizedPoseCount_ = 0;
		for (int view_id = 0; view_id < static_cast<int>(frameDatas_.size()); ++view_id)
		{
			if (frameDatas_[static_cast<size_t>(view_id)] != nullptr &&
				frameDatas_[static_cast<size_t>(view_id)]->registered &&
				isActiveView(view_id))
			{
				++optimizedPoseCount_;
			}
		}
		return observationCount_ >= 30 && optimizedPoseCount_ >= 2 && optimizedPointCount_ > 0;
	}

	bool OptimizerTex::run()
	{
		LandmarkOptimizeOptions options;
		options.max_iter = maxIter_;
		options.min_observations_per_landmark = 3;
		options.robust_scale = observationRobustScale_;
		options.filter_observations = false;
		options.active_views = activeViews_;
		options.active_landmarks = activeLandmarks_;
		options.fixed_views = fixedViews_;
		options.fixed_landmarks = fixedLandmarks_;

		LandmarkOptimizeResult result;
		if (!optimizeLandmarksKeyDrive(frameDatas_, landmarks_, options, &result))
		{
			return false;
		}
		observationCount_ = result.observation_count;
		optimizedPoseCount_ = result.optimized_pose_count;
		optimizedPointCount_ = result.optimized_point_count;
		lastError_ = result.final_error;
		return result.ok;
	}

	bool OptimizerTex::runGlobal(int maxIter)
	{
		setMaxIter(maxIter);
		if (!run())
		{
			return false;
		}
		return true;
	}
}
