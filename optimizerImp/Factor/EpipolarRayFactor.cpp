#include "EpipolarRayFactor.h"

#include "common/CommonAlgorithm.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    namespace
    {
        using Vector9 = Eigen::Matrix<double, 9, 1>;
        using Jacobian = Eigen::Matrix<double, 9, 6>;
        using RayPair = OptFactorSymEpipolarRay::RayPair;

        Vector9 flatten(const Eigen::Matrix3d &matrix)
        {
            return Eigen::Map<const Vector9>(matrix.data());
        }

        Vector9 coefficients(const RayPair &pair)
        {
            return flatten(pair.second * pair.first.transpose());
        }

        // Twc is left-multiplied by (Rz Ry Rx, dt). Both cameras moving
        // together leave E unchanged, so the two origin Jacobians are opposites.
        bool essential(const OptVarSymPoseEuler6 &first, const OptVarSymPoseEuler6 &second,
                       Vector9 &e, Jacobian *jacobian)
        {
            const auto ti = first.getEigen();
            const auto tj = second.getEigen();
            const Eigen::Vector3d baseline = tj.col(3) - ti.col(3);
            const double length = baseline.norm();
            if (!std::isfinite(length) || length <= 1e-12)
                return false;

            const double sqrtTwo = std::sqrt(2.0);
            const double denominator = sqrtTwo * length + 1e-8;
            const Eigen::Matrix3d left = tj.leftCols<3>().transpose() / denominator;
            const Eigen::Matrix3d right = ti.leftCols<3>();
            const Eigen::Matrix3d cross = COMMON_LYJ::skewSymmetric<double>(baseline);
            e = flatten(left * cross * right);
            if (!jacobian)
                return e.allFinite();

            for (int axis = 0; axis < 3; ++axis)
            {
                const Eigen::Vector3d unit = Eigen::Vector3d::Unit(axis);
                const Eigen::Matrix3d skew = COMMON_LYJ::skewSymmetric<double>(unit);
                // Translation of camera i changes b = Cj - Ci, including its norm.
                jacobian->col(3 + axis) = -flatten(left * skew * right)
                    + e * (sqrtTwo * baseline[axis] / (length * denominator));
                jacobian->col(2 - axis) = flatten(left * cross * skew * right);
            }
            // Left rotation also rotates Ci around the world origin.
            const Eigen::Vector3d center = ti.col(3);
            jacobian->leftCols<3>() -= jacobian->rightCols<3>()
                * COMMON_LYJ::skewSymmetric<double>(center).rowwise().reverse();
            return e.allFinite() && jacobian->allFinite();
        }
    }

    void OptFactorSymEpipolarRay::setMatches(std::vector<RayPair> pairs, bool useIrls)
    {
        pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [](const RayPair &pair) {
            return !pair.first.allFinite() || !pair.second.allFinite();
        }), pairs.end());

        matchCount_ = static_cast<int>(pairs.size());
        activeCount_ = matchCount_;
        useIrls_ = useIrls;
        normal_.setZero();
        double maxProduct = 0.0;
        if (!useIrls_)
        {
            for (const auto &pair : pairs)
            {
                const Vector9 w = coefficients(pair);
                normal_.selfadjointView<Eigen::Lower>().rankUpdate(w);
                maxProduct = std::max(maxProduct, w.squaredNorm());
            }
            normal_.triangularView<Eigen::StrictlyUpper>() = normal_.transpose();
        }
        // ||E||_F <= 1. If the Huber threshold cannot be reached, the
        // sufficient statistic is all the factor needs for its entire lifetime.
        if (useIrls_ || std::abs(weight_) * std::sqrt(maxProduct) > robustScale_ * 0.99999)
            rayPairs_ = std::move(pairs);
        else
            rayPairs_ = {};
    }

    void OptFactorSymEpipolarRay::updateIrlsWeights(
        const std::vector<OptVarAbr *> &variables, double cutoff)
    {
        if (!useIrls_)
            return;
        Vector9 e;
        const auto &first = *static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
        const auto &second = *static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);
        normal_.setZero();
        activeCount_ = 0;
        if (!essential(first, second, e, nullptr))
            return;

        // Freeze the weights for the inner solve. Normalize their sum to
        // preserve the scale of the pair relative to priors and damping.
        double totalWeight = 0.0;
        for (const auto &pair : rayPairs_)
        {
            const Vector9 w = coefficients(pair);
            const double error = std::abs(w.dot(e));
            if (error > cutoff)
                continue;
            const double alpha = 1.0 / (error + 1e-4);
            normal_.selfadjointView<Eigen::Lower>().rankUpdate(w, alpha);
            totalWeight += alpha;
            ++activeCount_;
        }
        if (activeCount_ > 0)
            normal_ *= activeCount_ / totalWeight;
        normal_.triangularView<Eigen::StrictlyUpper>() = normal_.transpose();
    }

    int OptFactorSymEpipolarRay::cal_hessian(const std::vector<OptVarAbr *> &variables,
                                             OptFactorMatrix &mat) const
    {
        const auto &first = *static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
        const auto &second = *static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);
        Vector9 e;
        Jacobian jacobian;
        if (activeCount_ == 0 || !essential(first, second, e, &jacobian))
            return fillIdentityZeroNormalEquation(*this, variables, mat);

        const Jacobian ji = jacobian * first.centeredIncrementMap();
        const Jacobian jj = -jacobian * second.centeredIncrementMap();
        Matrix9 normal = normal_;
        if (!useIrls_ && !rayPairs_.empty() &&
            weight_ * weight_ * e.dot(normal * e) > robustScale_ * robustScale_)
        {
            // Only clipped observations need a correction to the cached sum.
            for (const auto &pair : rayPairs_)
            {
                const Vector9 w = coefficients(pair);
                const double residual = std::abs(weight_ * w.dot(e));
                if (residual > robustScale_)
                    normal.noalias() += (robustScale_ / residual - 1.0) * w * w.transpose();
            }
        }
        normal *= weight_ * weight_;
        const Vector9 gradient = normal * e;
        const Jacobian weightedI = normal * ji;
        const Jacobian weightedJ = normal * jj;
        mat.prepare(*this);
        const uint32_t i = variableOrder_[0];
        const uint32_t j = variableOrder_[1];
        mat.hessianRef(i, i).noalias() = ji.transpose() * weightedI;
        mat.hessianRef(j, j).noalias() = jj.transpose() * weightedJ;
        if (i < j)
            mat.hessianRef(i, j).noalias() = ji.transpose() * weightedJ;
        else
            mat.hessianRef(j, i).noalias() = jj.transpose() * weightedI;
        mat.jteRef(i).noalias() = ji.transpose() * gradient;
        mat.jteRef(j).noalias() = jj.transpose() * gradient;
        mat.error_ = std::max(0.0, e.dot(gradient)) / activeCount_;
        return 0;
    }
}
