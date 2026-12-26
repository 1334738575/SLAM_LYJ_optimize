#pragma once

#include "ImageCommon/dataTex.h"
#include "extractor/extractorTex.h"
#include "common/BaseTriMesh.h"
#include <array>
#include <functional>
#include <set>
#include <memory>

namespace SLAM_LYJ_Tex
{
	struct RelativePoseEdge
	{
		int view_a = -1;
		int view_b = -1;
		COMMON_LYJ::Pose3D Tba;
		int triangulated_points = 0;
		double median_parallax_deg = 0.0;
		int inliers = 0;
		double weight = 1.0;
		double prior_distance = 0.0;
		bool has_projection_translation_prior = false;
		Eigen::Vector3d projection_center_delta = Eigen::Vector3d::Zero();
	};

	class OptimizerTex
	{
	public:
		struct RelativePoseBuildOptions
		{
			int min_match_count = 120;
			double max_prior_direction_angle_deg = 60.0;
		};

		struct RelativePoseBuildResult
		{
			bool ok = false;
			int seed_view_a = -1;
			int seed_view_b = -1;
			int edge_count = 0;
			int prior_direction_filtered_count = 0;
			int prior_distance_count = 0;
		};

		struct RelativeRotationOptions
		{
			int max_iter = 30;
			bool fastmap = false;
		};

		struct RelativeRotationResult
		{
			bool ok = false;
			int registered_count = 0;
			std::vector<int> fixed_roots;
		};

		struct RelativeTranslationOptions
		{
			int max_iter = 30;
			double translation_prior_weight = 0.25;
			double direction_weight_scale = 1.0;
			bool fastmap = false;
		};

		struct RelativeTranslationResult
		{
			bool ok = false;
			int optimized_edges = 0;
			int prior_edges = 0;
			double final_error = 0.0;
		};

		struct EpipolarPoseOptions
		{
			int max_iter = 5;
			double weight = 1.0;
			double robust_scale = 1.0;
			double min_normal_norm = 1e-6;
			// BA enforces the calibrated rig exactly with a shared pose. The
			// optional epipolar-stage penalty can bias the trajectory when its
			// scale overwhelms the ray residuals, so leave it off by default.
			double rig_extrinsic_weight = 0.0;
			bool fastmap = false;
		};

		struct EpipolarPoseResult
		{
			bool ok = false;
			int constraint_count = 0;
			int contributing_edges = 0;
			double average_residual = 0.0;
			double max_residual = 0.0;
		};

		struct LandmarkOptimizeOptions
		{
			int max_iter = 10;
			int min_observations_per_landmark = 3;
			double robust_scale = 4.0;
			bool filter_observations = false;
			double max_reprojection_sq_error = 4.0;
			// Camera calibration is fixed by default. Enable explicitly when
			// calibration refinement is intended for a controlled BA run.
			bool optimize_fisheye_intrinsics = false;
			bool enforce_rig_extrinsics = true;
			bool use_fisheye_camera_prior = true;
			std::array<double, 8> fisheye_camera_prior_sigma = {
				0.5, 0.5, 0.5, 0.5, 5e-4, 2e-4, 1e-4, 5e-5 };
			std::set<int> active_views;
			std::set<int> active_landmarks;
			std::set<int> fixed_views;
			std::set<int> fixed_landmarks;
		};

		struct LandmarkOptimizeResult
		{
			bool ok = false;
			int optimized_pose_count = 0;
			int optimized_point_count = 0;
			int observation_count = 0;
			int removed_observation_count = 0;
			double final_error = 0.0;
		};

		struct Line3DState
		{
			Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
			double distance_angle = 0.0;
		};

		struct LineObservation
		{
			int view_id = -1;
			int line_id = -1;
			Eigen::Vector2d point0 = Eigen::Vector2d::Zero();
			Eigen::Vector2d point1 = Eigen::Vector2d::Zero();
		};

		struct LineOptimizeOptions
		{
			int max_iter = 15;
			int min_observations_per_line = 2;
			double robust_scale = 2.0;
			std::set<int> fixed_views;
			std::set<int> fixed_lines;
			bool verbose = false;
		};

		struct LineOptimizeResult
		{
			bool ok = false;
			int optimized_pose_count = 0;
			int optimized_line_count = 0;
			int observation_count = 0;
			double final_error = 0.0;
		};

		struct SurfacePointLineConstraint
		{
			int view_i = -1;
			int view_j = -1;
			const SurfaceLineFeatureTex* feature_i = nullptr;
			const SurfaceLineFeatureTex* feature_j = nullptr;
		};

		struct SurfacePointLineOptions
		{
			double weight = 1.0;
			double robust_scale = 0.02;
			std::vector<Eigen::Vector3d> point_cloud_centers_camera;
			std::set<int> fixed_views;
			bool verbose = false;
		};

		struct SurfacePointLineResult
		{
			bool ok = false;
			int optimized_pose_count = 0;
			int factor_count = 0;
			int constraint_count = 0;
			int contributing_pairs = 0;
			double final_error = 0.0;
		};

		struct MeshDepthPoseOptions
		{
			int max_iter = 5;
			double reprojection_weight = 1.0;
			double plane_weight = 1.0;
			double robust_scale = 4.0;
		};

		struct MeshDepthPoseResult
		{
			bool ok = false;
			int iterations = 0;
			size_t observation_count = 0;
			double final_error = 0.0;
		};

		struct TextureMeshJointOptions
		{
			int max_iter = 5;
			double reprojection_weight = 1.0;
			double plane_weight = 1.0;
			double robust_scale = 4.0;
			bool update_depth_from_mesh_each_iteration = true;
			bool bidirectional_matches = false;
			bool reject_by_face_center_distance = true;
			double max_face_center_distance = 100.0;
			std::set<int> fixed_views;
			// CPU depth re-projection callback: called at the start of every
			// outer iteration when update_depth_from_mesh_each_iteration is
			// true and no Projector (GPU) depth generation is used. It should
			// refresh frame.keypointDepths / fIds from the mesh at the current
			// poses (works for pinhole and fisheye cameras).
			std::function<void()> remap_depth_from_mesh;
		};

		struct TextureMeshJointResult
		{
			bool ok = false;
			int iterations = 0;
			size_t observation_count = 0;
			double final_error = 0.0;
		};

		struct TextureMeshSurfaceLineJointOptions
		{
			TextureMeshJointOptions texture_mesh;
			SurfacePointLineOptions surface_line;
		};

		struct TextureMeshSurfaceLineJointResult
		{
			bool ok = false;
			int iterations = 0;
			size_t texture_observation_count = 0;
			int line_constraint_count = 0;
			double final_error = 0.0;
		};

		OptimizerTex();
		~OptimizerTex();

		static Eigen::Matrix3d projectToSO3(const Eigen::Matrix3d& R);
		static bool buildRelativePoseEdges(
			std::vector<FrameDataTex*>& frames,
			std::vector<MatchDataTex*>& matches,
			const RelativePoseBuildOptions& options,
			std::vector<RelativePoseEdge>& edges,
			RelativePoseBuildResult* result = nullptr);
		static bool initializeRelativeRotations(
			std::vector<FrameDataTex*>& frames,
			const std::vector<RelativePoseEdge>& edges,
			bool spectral,
			RelativeRotationResult& result);
		static bool optimizeRelativeRotations(
			std::vector<FrameDataTex*>& frames,
			const std::vector<RelativePoseEdge>& edges,
			const RelativeRotationOptions& options,
			RelativeRotationResult* result = nullptr);
		// Refine only well-conditioned edges, retaining the input on degeneracy.
		static int refineRelativeDirections(
			const std::vector<FrameDataTex*>& frames,
			const std::vector<MatchDataTex*>& matches,
			std::vector<RelativePoseEdge>& edges);
		static bool optimizeRelativeTranslations(
			std::vector<FrameDataTex*>& frames,
			const std::vector<RelativePoseEdge>& edges,
			const std::vector<int>& fixedRoots,
			const RelativeTranslationOptions& options,
			RelativeTranslationResult* result = nullptr);
		static bool optimizeEpipolarPoses(
			std::vector<FrameDataTex*>& frames,
			const std::vector<MatchDataTex*>& matches,
			int seedViewA,
			int seedViewB,
			const EpipolarPoseOptions& options,
			EpipolarPoseResult* result = nullptr);
		static bool optimizeLandmarksKeyDrive(
			std::vector<FrameDataTex*>& frames,
			std::vector<Landmark*>& landmarks,
			const LandmarkOptimizeOptions& options,
			LandmarkOptimizeResult* result = nullptr);
		static bool makeLine3DState(
			const Eigen::Vector3d& point,
			const Eigen::Vector3d& direction,
			Line3DState& line);
		static Eigen::Vector3d lineDirection(const Line3DState& line);
		static Eigen::Vector3d lineClosestPoint(const Line3DState& line);
		static bool optimizeLinesKeyDrive(
			std::vector<FrameDataTex*>& frames,
			std::vector<Line3DState>& lines,
			const std::vector<LineObservation>& observations,
			const LineOptimizeOptions& options,
			LineOptimizeResult* result = nullptr);
		static bool optimizeSurfacePointLinePoses(
			std::vector<FrameDataTex*>& frames,
			const std::vector<SurfacePointLineConstraint>& constraints,
			const SurfacePointLineOptions& options,
			SurfacePointLineResult* result = nullptr);
		static bool optimizeMeshDepthPoseKeyDrive(
			COMMON_LYJ::BaseTriMesh* mesh,
			std::vector<FrameDataTex*>& frames,
			std::vector<MatchDataTex*>& matches,
			const MeshDepthPoseOptions& options,
			MeshDepthPoseResult* result = nullptr);
		static bool optimizeTextureMeshJoint(
			COMMON_LYJ::BaseTriMesh* mesh,
			std::vector<FrameDataTex*>& frames,
			std::vector<MatchDataTex*>& matches,
			const TextureMeshJointOptions& options,
			TextureMeshJointResult* result = nullptr);
		static bool optimizeTextureMeshSurfaceLineJoint(
			COMMON_LYJ::BaseTriMesh* mesh,
			std::vector<FrameDataTex*>& frames,
			std::vector<MatchDataTex*>& matches,
			const std::vector<SurfacePointLineConstraint>& lineConstraints,
			const TextureMeshSurfaceLineJointOptions& options,
			TextureMeshSurfaceLineJointResult* result = nullptr);

		void setObservationRobustScale(double robustScale) { observationRobustScale_ = robustScale; }
		void setMaxIter(int maxIter) { maxIter_ = maxIter; }
		double getError() const { return lastError_; }
		bool setData(std::vector<FrameDataTex*>& frameDatas, std::vector<Landmark*>& landmarks);
		bool setData(std::vector<FrameDataTex*>& frameDatas,
			std::vector<Landmark*>& landmarks,
			const std::set<int>& activeViews,
			const std::set<int>& activeLandmarks,
			const std::set<int>& fixedViews,
			const std::set<int>& fixedLandmarks);
		bool buildGlobalObservationFactors();
		bool run();
		bool runGlobal(int maxIter = 10);

		int getObservationCount() const { return observationCount_; }
		int getOptimizedPoseCount() const { return optimizedPoseCount_; }
		int getOptimizedPointCount() const { return optimizedPointCount_; }

	private:
		int countValidObservations(int landmarkId) const;
		bool isActiveView(int viewId) const;
		bool isActiveLandmark(int landmarkId) const;
		void clearState();

	private:
		std::vector<FrameDataTex*> frameDatas_;
		std::vector<Landmark*> landmarks_;
		std::set<int> activeViews_;
		std::set<int> activeLandmarks_;
		std::set<int> fixedViews_;
		std::set<int> fixedLandmarks_;
		int observationCount_ = 0;
		int optimizedPoseCount_ = 0;
		int optimizedPointCount_ = 0;
		int maxIter_ = 10;
		double lastError_ = 0.0;
		double observationRobustScale_ = 4.0;
	};
}
