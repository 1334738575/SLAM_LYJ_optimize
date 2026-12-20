#include "optimizerImp/optimizerTex.h"
#include "optimizerImp/RotationInitialization.h"
#include "common/CommonAlgorithm.h"
#include <Eigen/Geometry>
#include "optimizerImp/Factor/SymFactor.h"
#include "optimizerImp/Variable/SymVariable.h"
#include "keydrive/Optimizer/optimizerKeyDrive.h"
#include "keydrive/Optimizer/defaultSolver.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <queue>
#include <set>
#include <vector>

#include "extractor/extractorTex.h"

namespace SLAM_LYJ_Tex
{
	namespace
	{
		struct RelativeEdgeRef
		{
			int edge = -1;
			bool forward = true;
		};

		struct CandidateMatch
		{
			MatchDataTex* match = nullptr;
			int view_a = -1;
			int view_b = -1;
			int score = 0;
		};

		constexpr double kPi = 3.14159265358979323846;

		COMMON_LYJ::Pose3D cameraPoseToPose3D(const CameraPose& pose)
		{
			Eigen::Matrix3d R;
			R << pose.R(0, 0), pose.R(0, 1), pose.R(0, 2),
				pose.R(1, 0), pose.R(1, 1), pose.R(1, 2),
				pose.R(2, 0), pose.R(2, 1), pose.R(2, 2);
			return COMMON_LYJ::Pose3D(R, Eigen::Vector3d(pose.t[0], pose.t[1], pose.t[2]));
		}

		class OptFactorCenterDeltaPrior_Translation3d_Translation3d
			: public OPTIMIZE_KEY_LYJ::OptFactorAbr
		{
		public:
			OptFactorCenterDeltaPrior_Translation3d_Translation3d(size_t translation_a_idx, size_t translation_b_idx)
				: OPTIMIZE_KEY_LYJ::OptFactorAbr(translation_a_idx, translation_b_idx)
			{
			}

			void setObs(
				const Eigen::Matrix3d& Rcw_a,
				const Eigen::Matrix3d& Rcw_b,
				const Eigen::Vector3d& center_delta_ba,
				double weight)
			{
				Rcw_a_ = Rcw_a;
				Rcw_b_ = Rcw_b;
				center_delta_ba_ = center_delta_ba;
				weight_ = std::max(0.0, weight);
			}

			cb genCB() const override { return &OPTIMIZE_KEY_LYJ::cal_hessians<OptFactorCenterDeltaPrior_Translation3d_Translation3d>; }

			int cal_hessian(const std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*>& variables, OPTIMIZE_KEY_LYJ::OptFactorMatrix& mat) const
			{
				const auto* var_a = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymTranslation3*>(variables[variableInds_[0]]);
				const auto* var_b = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymTranslation3*>(variables[variableInds_[1]]);
				if (var_a == nullptr || var_b == nullptr)
				{
					return OPTIMIZE_KEY_LYJ::fillIdentityZeroNormalEquation(*this, variables, mat);
				}

				const Eigen::Vector3d residual =
					weight_ * (Rcw_a_.transpose() * var_a->getEigen() - Rcw_b_.transpose() * var_b->getEigen() - center_delta_ba_);
				const Eigen::Matrix3d jac_a = weight_ * Rcw_a_.transpose();
				const Eigen::Matrix3d jac_b = -weight_ * Rcw_b_.transpose();

				if (!residual.allFinite() || !jac_a.allFinite() || !jac_b.allFinite())
				{
					return OPTIMIZE_KEY_LYJ::fillIdentityZeroNormalEquation(*this, variables, mat);
				}
				const uint32_t translation_a_order = variableOrder_[0];
				const uint32_t translation_b_order = variableOrder_[1];
				mat.prepare(*this);
				mat.hessianRef(translation_a_order, translation_a_order) = jac_a.transpose() * jac_a;
				if (translation_a_order <= translation_b_order)
					mat.hessianRef(translation_a_order, translation_b_order) = jac_a.transpose() * jac_b;
				else
					mat.hessianRef(translation_a_order, translation_b_order) = (jac_a.transpose() * jac_b).transpose();
				mat.hessianRef(translation_b_order, translation_b_order) = jac_b.transpose() * jac_b;
				mat.jteRef(translation_a_order) = jac_a.transpose() * residual;
				mat.jteRef(translation_b_order) = jac_b.transpose() * residual;
				mat.error_ = residual.squaredNorm();
				return 0;
			}

		private:
			Eigen::Matrix3d Rcw_a_ = Eigen::Matrix3d::Identity();
			Eigen::Matrix3d Rcw_b_ = Eigen::Matrix3d::Identity();
			Eigen::Vector3d center_delta_ba_ = Eigen::Vector3d::Zero();
			double weight_ = 1.0;
		};

		bool relativeTranslationMatchesPrior(
			const COMMON_LYJ::Pose3D& relative_pose_ba,
			const Eigen::Matrix3d& prior_Rcw_b,
			const Eigen::Vector3d& prior_center_delta_ba,
			double min_cos_angle)
		{
			if (!relative_pose_ba.gett().allFinite() ||
				!prior_Rcw_b.allFinite() ||
				!prior_center_delta_ba.allFinite())
			{
				return true;
			}

			const double rel_norm = relative_pose_ba.gett().norm();
			const double prior_norm = prior_center_delta_ba.norm();
			if (rel_norm <= 1e-9 || prior_norm <= 1e-9)
			{
				return true;
			}

			const Eigen::Vector3d relative_center_delta =
				-prior_Rcw_b.transpose() * (relative_pose_ba.gett() / rel_norm);
			const Eigen::Vector3d prior_direction = prior_center_delta_ba / prior_norm;
			const double cos_angle = relative_center_delta.dot(prior_direction);
			return std::isfinite(cos_angle) && cos_angle >= min_cos_angle;
		}

		bool isBetterRelativePoseEdge(const RelativePoseEdge& lhs, const RelativePoseEdge& rhs)
		{
			if (lhs.triangulated_points != rhs.triangulated_points)
			{
				return lhs.triangulated_points > rhs.triangulated_points;
			}
			if (std::abs(lhs.median_parallax_deg - rhs.median_parallax_deg) > 1e-9)
			{
				return lhs.median_parallax_deg > rhs.median_parallax_deg;
			}
			if (lhs.inliers != rhs.inliers)
			{
				return lhs.inliers > rhs.inliers;
			}
			if (lhs.view_a != rhs.view_a)
			{
				return lhs.view_a < rhs.view_a;
			}
			return lhs.view_b < rhs.view_b;
		}

		std::vector<std::vector<RelativeEdgeRef>> buildRelativeAdjacency(
			const std::vector<FrameDataTex*>& frames,
			const std::vector<RelativePoseEdge>& edges)
		{
			const int frame_count = static_cast<int>(frames.size());
			std::vector<std::vector<RelativeEdgeRef>> adjacency(static_cast<size_t>(frame_count));
			for (int edge_id = 0; edge_id < static_cast<int>(edges.size()); ++edge_id)
			{
				const RelativePoseEdge& edge = edges[edge_id];
				if (edge.view_a < 0 || edge.view_b < 0 ||
					edge.view_a >= frame_count || edge.view_b >= frame_count ||
					edge.view_a == edge.view_b || !frames[edge.view_a] || !frames[edge.view_b] ||
					!edge.Tba.getR().allFinite())
				{
					continue;
				}
				adjacency[edge.view_a].push_back({ edge_id, true });
				adjacency[edge.view_b].push_back({ edge_id, false });
			}
			return adjacency;
		}

		Eigen::Vector3d relativeCenterDelta(
			const RelativePoseEdge& edge,
			const std::vector<FrameDataTex*>& frames)
		{
			Eigen::Vector3d delta =
				-frames[edge.view_b]->getTcw().getR().transpose() * edge.Tba.gett();
			const double norm = delta.norm();
			if (!std::isfinite(norm) || norm <= 1e-12)
			{
				return Eigen::Vector3d::Zero();
			}
			delta /= norm;
			return delta;
		}

		Eigen::Matrix3d oldEulerToRotation(const Eigen::Vector3d& delta)
		{
			const double cr = std::cos(delta(0));
			const double sr = std::sin(delta(0));
			const double cp = std::cos(delta(1));
			const double sp = std::sin(delta(1));
			const double cw = std::cos(delta(2));
			const double sw = std::sin(delta(2));
			Eigen::Matrix3d rotation;
			rotation << cr * cp, cr * sp * sw - sr * cw, cr * sp * cw + sr * sw,
				sr * cp, sr * sp * sw + cr * cw, sr * sp * cw - cr * sw,
				-sp, cp * sw, cp * cw;
			return rotation;
		}

		Eigen::Vector3d oldRotationResidual(const Eigen::Matrix3d& R1,
			const Eigen::Matrix3d& R2,
			const Eigen::Matrix3d& observed)
		{
			const Eigen::Matrix3d relative = R2 * R1.transpose() * observed;
			Eigen::Vector3d residual;
			residual(0) = std::atan2(relative(1, 0), relative(0, 0));
			residual(1) = std::asin(std::clamp(-relative(2, 0), -1.0, 1.0));
			residual(2) = std::atan2(relative(2, 1), relative(2, 2));
			return residual;
		}

		class RelativeRotationFactor final : public OPTIMIZE_KEY_LYJ::OptFactorAbr
		{
		public:
			RelativeRotationFactor(size_t view_a, size_t view_b,
				const Eigen::Matrix3d& observed, bool geodesic)
				: OptFactorAbr(view_a, view_b), observed_(observed), geodesic_(geodesic) {}

			cb genCB() const override
			{
				return &OPTIMIZE_KEY_LYJ::cal_hessians<RelativeRotationFactor>;
			}

			int cal_hessian(const std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*>& variables,
				OPTIMIZE_KEY_LYJ::OptFactorMatrix& mat) const
			{
				const auto* var_a = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymRotation3*>(variables[variableInds_[0]]);
				const auto* var_b = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymRotation3*>(variables[variableInds_[1]]);
				const Eigen::Matrix3d R1 = var_a->getEigen();
				const Eigen::Matrix3d R2 = var_b->getEigen();
				Eigen::Vector3d residual;
				Eigen::Matrix3d jac_a, jac_b;
				if (geodesic_)
				{
					const Eigen::AngleAxisd error(R2 * R1.transpose() * observed_);
					const double angle = error.angle();
					const Eigen::Vector3d omega = angle * error.axis();
					const Eigen::Matrix3d skew = COMMON_LYJ::skewSymmetric<double>(omega);
					const double coeff = angle < 1e-5 ? 1.0 / 12.0 :
						(1.0 - 0.5 * angle / std::tan(0.5 * angle)) / (angle * angle);
					const Eigen::Matrix3d left_inverse =
						Eigen::Matrix3d::Identity() - 0.5 * skew + coeff * skew * skew;

					// Huber IRLS on the geodesic angle. KeyDrive applies Z,Y,X increments.
					const double weight = std::sqrt(0.01 / std::max(0.01, angle));
					residual = weight * omega;
					jac_b = weight * left_inverse.rowwise().reverse();
					jac_a = -weight * (left_inverse.transpose() * observed_.transpose()).rowwise().reverse();
				}
				else
				{
					residual = oldRotationResidual(R1, R2, observed_);
					constexpr double epsilon = 1e-6;
					for (int c = 0; c < 3; ++c)
					{
						Eigen::Vector3d delta = Eigen::Vector3d::Zero();
						delta(c) = epsilon;
						const Eigen::Matrix3d plus_a = oldEulerToRotation(delta) * R1;
						delta(c) = -epsilon;
						const Eigen::Matrix3d minus_a = oldEulerToRotation(delta) * R1;
						jac_a.col(c) = (oldRotationResidual(plus_a, R2, observed_) -
							oldRotationResidual(minus_a, R2, observed_)) / (2.0 * epsilon);
						delta(c) = epsilon;
						const Eigen::Matrix3d plus_b = oldEulerToRotation(delta) * R2;
						delta(c) = -epsilon;
						const Eigen::Matrix3d minus_b = oldEulerToRotation(delta) * R2;
						jac_b.col(c) = (oldRotationResidual(R1, plus_b, observed_) -
							oldRotationResidual(R1, minus_b, observed_)) / (2.0 * epsilon);
					}
				}
				if (!residual.allFinite() || !jac_a.allFinite() || !jac_b.allFinite())
					return OPTIMIZE_KEY_LYJ::fillIdentityZeroNormalEquation(*this, variables, mat);
				const uint32_t order_a = variableOrder_[0];
				const uint32_t order_b = variableOrder_[1];
				mat.prepare(*this);
				mat.hessianRef(order_a, order_a) = jac_a.transpose() * jac_a;
				if (order_a <= order_b)
					mat.hessianRef(order_a, order_b) = jac_a.transpose() * jac_b;
				else
					mat.hessianRef(order_a, order_b) = (jac_a.transpose() * jac_b).transpose();
				mat.hessianRef(order_b, order_b) = jac_b.transpose() * jac_b;
				mat.jteRef(order_a) = jac_a.transpose() * residual;
				mat.jteRef(order_b) = jac_b.transpose() * residual;
				mat.error_ = residual.squaredNorm();
				return 0;
			}

		private:
			Eigen::Matrix3d observed_ = Eigen::Matrix3d::Identity();
			bool geodesic_;
		};

		class RelativeTranslationFactor final : public OPTIMIZE_KEY_LYJ::OptFactorAbr
		{
		public:
			RelativeTranslationFactor(size_t view_a, size_t view_b,
				const Eigen::Matrix3d& R1, const Eigen::Matrix3d& R2,
				const Eigen::Vector3d& direction, double distance,
				double weight, bool robust)
				: OptFactorAbr(view_a, view_b), R1_(R1), R2_(R2),
				direction_(direction), robust_(robust), distance_(distance), weight_(weight) {}

			cb genCB() const override
			{
				return &OPTIMIZE_KEY_LYJ::cal_hessians<RelativeTranslationFactor>;
			}

			int cal_hessian(const std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*>& variables,
				OPTIMIZE_KEY_LYJ::OptFactorMatrix& mat) const
			{
				const auto* var_a = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymTranslation3*>(variables[variableInds_[0]]);
				const auto* var_b = static_cast<const OPTIMIZE_KEY_LYJ::OptVarSymTranslation3*>(variables[variableInds_[1]]);
				const Eigen::Vector3d offset = R1_.transpose() * var_a->getEigen() -
					R2_.transpose() * var_b->getEigen();
				const double norm = offset.norm();
				if (!std::isfinite(norm) || norm <= 1e-12)
					return OPTIMIZE_KEY_LYJ::fillIdentityZeroNormalEquation(*this, variables, mat);
				const Eigen::Vector3d unit = offset / norm;
				const Eigen::Vector3d direction_error = unit - direction_;
				const double scale = robust_ ? weight_ * std::sqrt(0.05 / std::max(0.05, direction_error.norm())) : weight_;
				const Eigen::Vector3d residual_direction = scale * direction_error;
				const Eigen::Matrix3d dunit =
					(Eigen::Matrix3d::Identity() - unit * unit.transpose()) / norm;
				const Eigen::Matrix3d jac_a_direction = scale * dunit * R1_.transpose();
				const Eigen::Matrix3d jac_b_direction = -scale * dunit * R2_.transpose();
				Eigen::Matrix3d hessian_aa = jac_a_direction.transpose() * jac_a_direction;
				Eigen::Matrix3d hessian_ab = jac_a_direction.transpose() * jac_b_direction;
				Eigen::Matrix3d hessian_bb = jac_b_direction.transpose() * jac_b_direction;
				Eigen::Vector3d jte_a = jac_a_direction.transpose() * residual_direction;
				Eigen::Vector3d jte_b = jac_b_direction.transpose() * residual_direction;
				double error = residual_direction.squaredNorm();

				if (std::isfinite(distance_) && distance_ > 1e-9)
				{
					constexpr double length_weight = 0.02;
					const Eigen::Vector3d residual_length = length_weight *
						(offset - distance_ * direction_);
					const Eigen::Matrix3d jac_a_length = length_weight * R1_.transpose();
					const Eigen::Matrix3d jac_b_length = -length_weight * R2_.transpose();
					hessian_aa += jac_a_length.transpose() * jac_a_length;
					hessian_ab += jac_a_length.transpose() * jac_b_length;
					hessian_bb += jac_b_length.transpose() * jac_b_length;
					jte_a += jac_a_length.transpose() * residual_length;
					jte_b += jac_b_length.transpose() * residual_length;
					error += residual_length.squaredNorm();
				}
				if (!hessian_aa.allFinite() || !hessian_ab.allFinite() || !hessian_bb.allFinite() ||
					!jte_a.allFinite() || !jte_b.allFinite())
					return OPTIMIZE_KEY_LYJ::fillIdentityZeroNormalEquation(*this, variables, mat);

				const uint32_t order_a = variableOrder_[0];
				const uint32_t order_b = variableOrder_[1];
				mat.prepare(*this);
				mat.hessianRef(order_a, order_a) = hessian_aa;
				if (order_a <= order_b)
					mat.hessianRef(order_a, order_b) = hessian_ab;
				else
					mat.hessianRef(order_a, order_b) = hessian_ab.transpose();
				mat.hessianRef(order_b, order_b) = hessian_bb;
				mat.jteRef(order_a) = jte_a;
				mat.jteRef(order_b) = jte_b;
				mat.error_ = error;
				return 0;
			}

		private:
			Eigen::Matrix3d R1_ = Eigen::Matrix3d::Identity();
			Eigen::Matrix3d R2_ = Eigen::Matrix3d::Identity();
			Eigen::Vector3d direction_ = Eigen::Vector3d::UnitX();
			bool robust_;
			double distance_ = -1.0;
			double weight_ = 1.0;
		};

	}

	bool OptimizerTex::buildRelativePoseEdges(
		std::vector<FrameDataTex*>& frames,
		std::vector<MatchDataTex*>& matches,
		const RelativePoseBuildOptions& options,
		std::vector<RelativePoseEdge>& edges,
		RelativePoseBuildResult* result)
	{
		edges.clear();
		if (result != nullptr)
		{
			*result = RelativePoseBuildResult{};
		}
		const int frame_count = static_cast<int>(frames.size());
		if (frame_count < 2 || matches.empty())
		{
			return false;
		}

		std::vector<CandidateMatch> candidates;
		candidates.reserve(matches.size());
		for (MatchDataTex* match : matches)
		{
			if (match == nullptr || match->orbInitialCandidate.model_type == 2)
			{
				continue;
			}
			uint32_t id1 = 0;
			uint32_t id2 = 0;
			MatchDataAbr::uint64toTwoUint32(match->id, id1, id2);
			if (id1 >= frames.size() || id2 >= frames.size() ||
				frames[id1] == nullptr || frames[id2] == nullptr)
			{
				continue;
			}
			const int score = std::max(match->orbMatchInlierCount, static_cast<int>(match->orbMatches.size()));
			if (score < options.min_match_count)
			{
				continue;
			}
			candidates.push_back({ match, static_cast<int>(id1), static_cast<int>(id2), score });
		}

		std::sort(candidates.begin(), candidates.end(),
			[](const CandidateMatch& lhs, const CandidateMatch& rhs)
			{
				if (lhs.score != rhs.score)
				{
					return lhs.score > rhs.score;
				}
				if (lhs.view_a != rhs.view_a)
				{
					return lhs.view_a < rhs.view_a;
				}
				return lhs.view_b < rhs.view_b;
			});

		int prior_direction_filtered_count = 0;
		int prior_distance_count = 0;
		RelativePoseEdge best_edge;
		best_edge.triangulated_points = -1;
		const double max_prior_angle_rad =
			std::max(0.0, options.max_prior_direction_angle_deg) * kPi / 180.0;
		const double min_prior_direction_cos = std::cos(max_prior_angle_rad);

		for (const CandidateMatch& candidate : candidates)
		{
			MatchDataTex* match = candidate.match;
			COMMON_LYJ::Pose3D relative_pose;
			int triangulated_points = 0;
			double median_parallax_deg = 0.0;
			int inliers = candidate.score;
			bool pose_available = false;

			if (match->orbInitialCandidate.valid)
			{
				relative_pose = cameraPoseToPose3D(match->orbInitialCandidate.relative_pose);
				triangulated_points = match->orbInitialCandidate.triangulated_points;
				median_parallax_deg = match->orbInitialCandidate.median_parallax_deg;
				inliers = std::max(inliers, match->orbInitialCandidate.inliers);
				pose_available = true;
			}
			else if (match->T21.getR().allFinite() &&
				match->T21.gett().allFinite() &&
				match->T21.gett().norm() > 1e-9)
			{
				relative_pose = match->T21;
				triangulated_points = inliers;
				pose_available = true;
			}
			if (!pose_available)
			{
				continue;
			}

			RelativePoseEdge edge;
			edge.view_a = candidate.view_a;
			edge.view_b = candidate.view_b;
			edge.Tba = relative_pose;
			edge.triangulated_points = triangulated_points;
			edge.median_parallax_deg = median_parallax_deg;
			edge.inliers = inliers;
			edge.weight = 1.0;

			const Eigen::Vector3d projection_delta =
				COMMON_LYJ::Pose3D::center3D(frames[edge.view_b]->getTcw()) -
				COMMON_LYJ::Pose3D::center3D(frames[edge.view_a]->getTcw());
			if (projection_delta.allFinite() && projection_delta.norm() > 1e-9)
			{
				if (!relativeTranslationMatchesPrior(
					edge.Tba,
					frames[edge.view_b]->getTcw().getR(),
					projection_delta,
					min_prior_direction_cos))
				{
					++prior_direction_filtered_count;
					continue;
				}
				edge.has_projection_translation_prior = true;
				edge.projection_center_delta = projection_delta;
				edge.prior_distance = projection_delta.norm();
				++prior_distance_count;
			}

			edges.push_back(edge);
			if (isBetterRelativePoseEdge(edge, best_edge))
			{
				best_edge = edge;
			}
		}

		if (result != nullptr)
		{
			result->ok = !edges.empty();
			result->edge_count = static_cast<int>(edges.size());
			result->prior_direction_filtered_count = prior_direction_filtered_count;
			result->prior_distance_count = prior_distance_count;
			if (best_edge.triangulated_points >= 0)
			{
				result->seed_view_a = best_edge.view_a;
				result->seed_view_b = best_edge.view_b;
			}
		}
		return !edges.empty();
	}

	bool OptimizerTex::initializeRelativeRotations(
		std::vector<FrameDataTex*>& frames,
		const std::vector<RelativePoseEdge>& edges,
		bool spectral,
		RelativeRotationResult& result)
	{
		result = {};
		const int frame_count = static_cast<int>(frames.size());
		if (frame_count < 2 || edges.empty())
			return false;

		for (FrameDataTex* frame : frames)
		{
			if (frame != nullptr)
			{
				frame->registered = false;
			}
		}

		const auto adjacency = buildRelativeAdjacency(frames, edges);
		std::vector<Eigen::Matrix3d> rotations(static_cast<size_t>(frame_count), Eigen::Matrix3d::Identity());
		std::vector<char> visited(static_cast<size_t>(frame_count), 0);
		std::vector<int> fixed_roots;
		std::vector<int> component(frame_count, -1);

		for (int root = 0; root < frame_count; ++root)
		{
			if (frames[root] == nullptr || visited[root] != 0 || adjacency[root].empty())
			{
				continue;
			}
			component[root] = static_cast<int>(fixed_roots.size());
			fixed_roots.push_back(root);
			visited[root] = 1;
			std::queue<int> queue;
			queue.push(root);

			while (!queue.empty())
			{
				const int current = queue.front();
				queue.pop();
				for (const RelativeEdgeRef& ref : adjacency[current])
				{
					const RelativePoseEdge& edge = edges[ref.edge];
					const int next = ref.forward ? edge.view_b : edge.view_a;
					if (next < 0 || next >= frame_count ||
						frames[next] == nullptr ||
						visited[next] != 0)
					{
						continue;
					}
					if (ref.forward)
					{
						rotations[next] = projectToSO3(edge.Tba.getR() * rotations[current]);
					}
					else
					{
						rotations[next] = projectToSO3(edge.Tba.getR().transpose() * rotations[current]);
					}
					component[next] = component[root];
					visited[next] = 1;
					queue.push(next);
				}
			}
		}

		if (spectral)
			optimizer_imp::initializeSpectralRotations(edges, component, fixed_roots, rotations);

		int registered_count = 0;
		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			if (frames[view_id] == nullptr || visited[view_id] == 0)
			{
				continue;
			}
			frames[view_id]->setTcw(COMMON_LYJ::Pose3D(rotations[view_id], Eigen::Vector3d::Zero()));
			frames[view_id]->registered = true;
			++registered_count;
		}
		if (registered_count < 2)
		{
			return false;
		}

		result.ok = true;
		result.registered_count = registered_count;
		result.fixed_roots = std::move(fixed_roots);
		return true;
	}

	bool OptimizerTex::optimizeRelativeRotations(
		std::vector<FrameDataTex*>& frames,
		const std::vector<RelativePoseEdge>& edges,
		const RelativeRotationOptions& options,
		RelativeRotationResult* result)
	{
		if (result != nullptr)
		{
			*result = RelativeRotationResult{};
		}
		const int frame_count = static_cast<int>(frames.size());
		if (frame_count < 2 || edges.empty())
		{
			return false;
		}

		RelativeRotationResult initial;
		if (!initializeRelativeRotations(frames, edges, options.fastmap, initial))
			return false;
		const auto& fixed_roots = initial.fixed_roots;
		const int registered_count = initial.registered_count;

		std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymRotation3>> rotation_vars;
		std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*> variables;
		rotation_vars.reserve(static_cast<size_t>(frame_count));
		variables.reserve(static_cast<size_t>(frame_count));
		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			auto var = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymRotation3>();
			var->isKey_ = true;
			if (frames[view_id] && frames[view_id]->registered)
				var->setData(frames[view_id]->getTcw().getR().data());
			else
			{
				var->fixed_ = true;
			}
			variables.push_back(var.get());
			rotation_vars.push_back(std::move(var));
		}
		for (int root : fixed_roots)
		{
			rotation_vars[static_cast<size_t>(root)]->fixed_ = true;
		}

		std::vector<std::unique_ptr<RelativeRotationFactor>> factors;
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
		for (int edge_id = 0; edge_id < static_cast<int>(edges.size()); ++edge_id)
		{
			const RelativePoseEdge& edge = edges[edge_id];
			if (edge.view_a < 0 || edge.view_b < 0 ||
				edge.view_a >= frame_count || edge.view_b >= frame_count ||
				edge.view_a == edge.view_b || !edge.Tba.getR().allFinite() ||
				!frames[edge.view_a] || !frames[edge.view_b] ||
				!frames[edge.view_a]->registered || !frames[edge.view_b]->registered)
			{
				continue;
			}
			auto factor = std::make_unique<RelativeRotationFactor>(
				static_cast<size_t>(edge.view_a),
				static_cast<size_t>(edge.view_b),
				edge.Tba.getR().transpose(), options.fastmap);
			factor_ptrs.push_back(factor.get());
			factors.push_back(std::move(factor));
		}

		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option option;
		option.convergence.maxIter = std::max(1, options.max_iter);
		option.convergence.minFinishIter = 0;
		option.convergence.minErrTh = 1e-6;
		option.convergence.absErrDeltaTh = 1e-6;
		option.convergence.relErrDeltaTh = 0.0;
		option.normalDamping = 1e-3;
		option.verbose = false;
		OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_option;
		solver_option.damping = 1e-6;
		solver_option.verbose = option.verbose;
		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
			option, std::move(variables), std::move(factor_ptrs),
			std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_option));
		const bool ok = optimizer.run();
		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			if (frames[view_id] == nullptr || !frames[view_id]->registered)
			{
				continue;
			}
			const Eigen::Matrix3d R = projectToSO3(rotation_vars[static_cast<size_t>(view_id)]->getEigen());
			frames[view_id]->setTcw(COMMON_LYJ::Pose3D(R, Eigen::Vector3d::Zero()));
		}
		synchronizeMultiCameraRigPoses(frames);

		if (result != nullptr)
		{
			result->ok = ok;
			result->registered_count = registered_count;
			result->fixed_roots = fixed_roots;
		}
		return ok && registered_count >= 2;
	}

	bool OptimizerTex::optimizeRelativeTranslations(
		std::vector<FrameDataTex*>& frames,
		const std::vector<RelativePoseEdge>& edges,
		const std::vector<int>& fixedRoots,
		const RelativeTranslationOptions& options,
		RelativeTranslationResult* result)
	{
		if (result != nullptr)
		{
			*result = RelativeTranslationResult{};
		}
		const int frame_count = static_cast<int>(frames.size());
		if (frame_count < 2 || edges.empty())
		{
			return false;
		}

		const auto adjacency = buildRelativeAdjacency(frames, edges);
		std::vector<Eigen::Vector3d> centers(static_cast<size_t>(frame_count), Eigen::Vector3d::Zero());
		std::vector<char> visited(static_cast<size_t>(frame_count), 0);

		for (int root = 0; root < frame_count; ++root)
		{
			if (frames[root] == nullptr || !frames[root]->registered ||
				visited[root] != 0 || adjacency[root].empty())
			{
				continue;
			}
			visited[root] = 1;
			centers[root] = COMMON_LYJ::Pose3D::center3D(frames[root]->getTcw());
			std::queue<int> queue;
			queue.push(root);

			while (!queue.empty())
			{
				const int current = queue.front();
				queue.pop();
				for (const RelativeEdgeRef& ref : adjacency[current])
				{
					const RelativePoseEdge& edge = edges[ref.edge];
					const int next = ref.forward ? edge.view_b : edge.view_a;
					if (next < 0 || next >= frame_count ||
						frames[next] == nullptr ||
						!frames[next]->registered ||
						visited[next] != 0)
					{
						continue;
					}
					Eigen::Vector3d delta = relativeCenterDelta(edge, frames);
					if (options.fastmap && std::isfinite(edge.prior_distance) && edge.prior_distance > 1e-9)
						delta *= edge.prior_distance;
					if (delta.norm() <= 1e-12)
					{
						continue;
					}
					centers[next] = centers[current] + (ref.forward ? delta : -delta);
					visited[next] = 1;
					queue.push(next);
				}
			}
		}

		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			if (frames[view_id] == nullptr || !frames[view_id]->registered || visited[view_id] == 0)
			{
				continue;
			}
			const Eigen::Matrix3d R = frames[view_id]->getTcw().getR();
			frames[view_id]->setTcw(COMMON_LYJ::Pose3D(R, -R * centers[view_id]));
		}
		synchronizeMultiCameraRigPoses(frames);

		std::vector<std::unique_ptr<OPTIMIZE_KEY_LYJ::OptVarSymTranslation3>> translation_vars;
		std::vector<OPTIMIZE_KEY_LYJ::OptVarAbr*> variables;
		translation_vars.reserve(static_cast<size_t>(frame_count));
		variables.reserve(static_cast<size_t>(frame_count));
		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			auto var = std::make_unique<OPTIMIZE_KEY_LYJ::OptVarSymTranslation3>();
			var->isKey_ = true;
			Eigen::Vector3d t = frames[view_id] != nullptr ? frames[view_id]->getTcw().gett() : Eigen::Vector3d::Zero();
			var->setData(t.data());
			if (frames[view_id] == nullptr || !frames[view_id]->registered || visited[view_id] == 0)
			{
				var->fixed_ = true;
			}
			variables.push_back(var.get());
			translation_vars.push_back(std::move(var));
		}
		for (int root : fixedRoots)
		{
			if (root >= 0 && root < frame_count)
			{
				translation_vars[static_cast<size_t>(root)]->fixed_ = true;
			}
		}

		std::vector<std::unique_ptr<RelativeTranslationFactor>> translation_factors;
		std::vector<std::unique_ptr<OptFactorCenterDeltaPrior_Translation3d_Translation3d>> prior_factors;
		std::vector<OPTIMIZE_KEY_LYJ::OptFactorAbr *> factor_ptrs;
		int optimized_edges = 0;
		int prior_edges = 0;
		for (int edge_id = 0; edge_id < static_cast<int>(edges.size()); ++edge_id)
		{
			const RelativePoseEdge& edge = edges[edge_id];
			if (edge.view_a < 0 || edge.view_b < 0 ||
				edge.view_a >= frame_count || edge.view_b >= frame_count ||
				frames[edge.view_a] == nullptr || frames[edge.view_b] == nullptr ||
				!frames[edge.view_a]->registered || !frames[edge.view_b]->registered ||
				visited[edge.view_a] == 0 || visited[edge.view_b] == 0)
			{
				continue;
			}

			const bool has_distance = edge.prior_distance > 1e-9 && std::isfinite(edge.prior_distance);
			const Eigen::Vector3d direction = relativeCenterDelta(edge, frames);
			if (edge.view_a == edge.view_b || direction.isZero())
				continue;
			auto translation_factor = std::make_unique<RelativeTranslationFactor>(
				static_cast<size_t>(edge.view_a),
				static_cast<size_t>(edge.view_b),
				frames[edge.view_a]->getTcw().getR(),
				frames[edge.view_b]->getTcw().getR(),
				direction,
				has_distance ? edge.prior_distance : 0.0,
				std::max(0.0, options.direction_weight_scale), options.fastmap);
			factor_ptrs.push_back(translation_factor.get());
			translation_factors.push_back(std::move(translation_factor));
			++optimized_edges;

			if (options.translation_prior_weight > 0.0 &&
				edge.has_projection_translation_prior &&
				edge.projection_center_delta.allFinite() &&
				edge.projection_center_delta.norm() > 1e-9)
			{
				auto prior_factor = std::make_unique<OptFactorCenterDeltaPrior_Translation3d_Translation3d>(
					static_cast<size_t>(edge.view_a),
					static_cast<size_t>(edge.view_b));
				prior_factor->setObs(
					frames[edge.view_a]->getTcw().getR(),
					frames[edge.view_b]->getTcw().getR(),
					edge.projection_center_delta,
					options.translation_prior_weight * std::max(1e-6, edge.weight));
				factor_ptrs.push_back(prior_factor.get());
				prior_factors.push_back(std::move(prior_factor));
				++prior_edges;
			}
		}
		if (optimized_edges <= 0)
		{
			return false;
		}

		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive::Option option;
		option.convergence.maxIter = std::max(1, options.max_iter);
		option.convergence.minFinishIter = 0;
		option.convergence.minErrTh = 1e-6;
		option.convergence.absErrDeltaTh = 1e-6;
		option.convergence.relErrDeltaTh = 0.0;
		option.normalDamping = 1e-3;
		option.verbose = false;
		OPTIMIZE_KEY_LYJ::DefaultSolver::Option solver_option;
		solver_option.damping = 1e-6;
		solver_option.verbose = option.verbose;
		OPTIMIZE_KEY_LYJ::OptimizerKeyDrive optimizer(
			option, std::move(variables), std::move(factor_ptrs),
			std::make_unique<OPTIMIZE_KEY_LYJ::DefaultSolver>(solver_option));
		const bool ok = optimizer.run();
		for (int view_id = 0; view_id < frame_count; ++view_id)
		{
			if (frames[view_id] == nullptr || !frames[view_id]->registered || visited[view_id] == 0)
			{
				continue;
			}
			frames[view_id]->setTcw(COMMON_LYJ::Pose3D(
				frames[view_id]->getTcw().getR(),
				translation_vars[static_cast<size_t>(view_id)]->getEigen()));
		}
		synchronizeMultiCameraRigPoses(frames);

		if (result != nullptr)
		{
			result->ok = ok;
			result->optimized_edges = optimized_edges;
			result->prior_edges = prior_edges;
			result->final_error = 0.0;
		}
		return ok;
	}

}
