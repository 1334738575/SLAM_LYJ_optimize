#ifndef OPTIMIZE_KEY_FACTORMANUAL_H
#define OPTIMIZE_KEY_FACTORMANUAL_H

#include "keydrive/Factor/FactorAbr.h"
#include "optimizerImp/Variable/SymVariable.h"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    namespace manual_factor_detail
    {
        inline Eigen::Matrix<double, 3, 4> applyPoseDelta(const Eigen::Matrix<double, 3, 4> &pose,
                                                          const Eigen::Matrix<double, 6, 1> &delta)
        {
            OptVarSymPoseEuler6 variable;
            variable.setData(pose.data());
            double detX[6] = {delta(0), delta(1), delta(2), delta(3), delta(4), delta(5)};
            variable.update(detX);
            return variable.getEigen();
        }

        inline Eigen::Vector3d applyPointDelta(const Eigen::Vector3d &point,
                                               const Eigen::Vector3d &delta)
        {
            OptVarSymPoint3 variable;
            variable.setData(point.data());
            double detX[3] = {delta(0), delta(1), delta(2)};
            variable.update(detX);
            return variable.getEigen();
        }

        inline Eigen::Vector3d pixelToRay(const Eigen::Vector2d &uv,
                                          double fx,
                                          double fy,
                                          double cx,
                                          double cy)
        {
            Eigen::Vector3d ray((uv(0) - cx) / fx, (uv(1) - cy) / fy, 1.0);
            const double norm = ray.norm();
            if (norm > 0.0)
                ray /= norm;
            return ray;
        }
    }

    class OptFactorManualReprojectionPinhole final : public OptFactorAbr
    {
    public:
        OptFactorManualReprojectionPinhole(size_t poseIdx,
                                           size_t pointIdx,
                                           double mx,
                                           double my,
                                           double focal)
            : OptFactorAbr(poseIdx, pointIdx),
              mx_(mx),
              my_(my),
              fx_(focal),
              fy_(focal) {}

        OptFactorManualReprojectionPinhole(size_t poseIdx,
                                           size_t pointIdx,
                                           double mx,
                                           double my,
                                           double fx,
                                           double fy,
                                           double cx,
                                           double cy)
            : OptFactorAbr(poseIdx, pointIdx),
              mx_(mx),
              my_(my),
              fx_(fx),
              fy_(fy),
              cx_(cx),
              cy_(cy) {}

        cb genCB() const override { return &cal_hessians<OptFactorManualReprojectionPinhole>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *pose = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *point = static_cast<const OptVarSymPoint3 *>(variables[variableInds_[1]]);

            const Eigen::Matrix<double, 3, 4> Twc = pose->getEigen();
            const Eigen::Vector3d worldPoint = point->getEigen();

            Eigen::Vector2d residual;
            if (!evaluateResidual(Twc, worldPoint, residual))
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 2, 6> jacPose;
            Eigen::Matrix<double, 2, 3> jacPoint;
            if (!numericPoseJacobian(Twc, worldPoint, jacPose) ||
                !numericPointJacobian(Twc, worldPoint, jacPoint))
            {
                return fillIdentityZeroNormalEquation(*this, variables, mat);
            }

            if (!residual.allFinite() || !jacPose.allFinite() || !jacPoint.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const double residualSquaredNorm = residual.squaredNorm();
            constexpr double penaltyScaleSquared = 1.0;
            const double penaltyWeight = penaltyScaleSquared / (penaltyScaleSquared + residualSquaredNorm);

            mat.prepare(*this);
            const uint32_t poseOrder = variableOrder_[0];
            const uint32_t pointOrder = variableOrder_[1];
            mat.hessianRef(poseOrder, poseOrder) = penaltyWeight * (jacPose.transpose() * jacPose);
            if (poseOrder <= pointOrder)
                mat.hessianRef(poseOrder, pointOrder) = penaltyWeight * (jacPose.transpose() * jacPoint);
            else
                mat.hessianRef(poseOrder, pointOrder) = penaltyWeight * (jacPose.transpose() * jacPoint).transpose();
            mat.hessianRef(pointOrder, pointOrder) = penaltyWeight * (jacPoint.transpose() * jacPoint);
            mat.jteRef(poseOrder) = penaltyWeight * (jacPose.transpose() * residual);
            mat.jteRef(pointOrder) = penaltyWeight * (jacPoint.transpose() * residual);
            mat.error_ = penaltyWeight * residualSquaredNorm;
            return 0;
        }

    private:
        bool evaluateResidual(const Eigen::Matrix<double, 3, 4> &Twc,
                              const Eigen::Vector3d &worldPoint,
                              Eigen::Vector2d &residual) const
        {
            const Eigen::Vector3d pc = Twc.block<3, 3>(0, 0).transpose() * (worldPoint - Twc.col(3));
            if (!pc.allFinite() || std::abs(pc.z()) < 1e-12)
                return false;

            const double invZ = 1.0 / pc.z();
            residual(0) = fx_ * pc.x() * invZ + cx_ - mx_;
            residual(1) = fy_ * pc.y() * invZ + cy_ - my_;
            return residual.allFinite();
        }

        bool numericPoseJacobian(const Eigen::Matrix<double, 3, 4> &Twc,
                                 const Eigen::Vector3d &worldPoint,
                                 Eigen::Matrix<double, 2, 6> &jacobian) const
        {
            constexpr double eps = 1e-6;
            for (int col = 0; col < 6; ++col)
            {
                Eigen::Matrix<double, 6, 1> delta = Eigen::Matrix<double, 6, 1>::Zero();
                delta(col) = eps;
                Eigen::Vector2d residualPlus;
                if (!evaluateResidual(manual_factor_detail::applyPoseDelta(Twc, delta), worldPoint, residualPlus))
                    return false;

                delta(col) = -eps;
                Eigen::Vector2d residualMinus;
                if (!evaluateResidual(manual_factor_detail::applyPoseDelta(Twc, delta), worldPoint, residualMinus))
                    return false;

                jacobian.col(col) = (residualPlus - residualMinus) / (2.0 * eps);
            }
            return jacobian.allFinite();
        }

        bool numericPointJacobian(const Eigen::Matrix<double, 3, 4> &Twc,
                                  const Eigen::Vector3d &worldPoint,
                                  Eigen::Matrix<double, 2, 3> &jacobian) const
        {
            constexpr double eps = 1e-6;
            for (int col = 0; col < 3; ++col)
            {
                Eigen::Vector3d delta = Eigen::Vector3d::Zero();
                delta(col) = eps;
                Eigen::Vector2d residualPlus;
                if (!evaluateResidual(Twc, manual_factor_detail::applyPointDelta(worldPoint, delta), residualPlus))
                    return false;

                delta(col) = -eps;
                Eigen::Vector2d residualMinus;
                if (!evaluateResidual(Twc, manual_factor_detail::applyPointDelta(worldPoint, delta), residualMinus))
                    return false;

                jacobian.col(col) = (residualPlus - residualMinus) / (2.0 * eps);
            }
            return jacobian.allFinite();
        }

        double mx_ = 0.0;
        double my_ = 0.0;
        double fx_ = 0.0;
        double fy_ = 0.0;
        double cx_ = 0.0;
        double cy_ = 0.0;
    };

    class OptFactorManualEpipolarRay final : public OptFactorAbr
    {
    public:
        OptFactorManualEpipolarRay(size_t poseIIdx,
                                   size_t poseJIdx,
                                   const Eigen::Vector2d &uvI,
                                   const Eigen::Vector2d &uvJ,
                                   double fx,
                                   double fy,
                                   double cx,
                                   double cy,
                                   double weight = 1.0,
                                   double robustScale = 1.0)
            : OptFactorAbr(poseIIdx, poseJIdx),
              rayI_(manual_factor_detail::pixelToRay(uvI, fx, fy, cx, cy)),
              rayJ_(manual_factor_detail::pixelToRay(uvJ, fx, fy, cx, cy)),
              weight_(weight),
              robustScaleSquared_(robustScale * robustScale) {}

        cb genCB() const override { return &cal_hessians<OptFactorManualEpipolarRay>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *poseI = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *poseJ = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);

            const Eigen::Matrix<double, 3, 4> Ti = poseI->getEigen();
            const Eigen::Matrix<double, 3, 4> Tj = poseJ->getEigen();

            Eigen::Matrix<double, 1, 1> residual;
            if (!evaluateResidual(Ti, Tj, residual))
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 1, 6> jacPoseI;
            Eigen::Matrix<double, 1, 6> jacPoseJ;
            if (!numericJacobian(Ti, Tj, true, jacPoseI) ||
                !numericJacobian(Ti, Tj, false, jacPoseJ))
            {
                return fillIdentityZeroNormalEquation(*this, variables, mat);
            }

            residual *= weight_;
            jacPoseI *= weight_;
            jacPoseJ *= weight_;

            if (!residual.allFinite() || !jacPoseI.allFinite() || !jacPoseJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const double residualSquaredNorm = residual.squaredNorm();
            const double penaltyWeight = robustScaleSquared_ / (robustScaleSquared_ + residualSquaredNorm);
            mat.prepare(*this);
            const uint32_t poseIOrder = variableOrder_[0];
            const uint32_t poseJOrder = variableOrder_[1];
            mat.hessianRef(poseIOrder, poseIOrder) = penaltyWeight * (jacPoseI.transpose() * jacPoseI);
            if (poseIOrder <= poseJOrder)
                mat.hessianRef(poseIOrder, poseJOrder) = penaltyWeight * (jacPoseI.transpose() * jacPoseJ);
            else
                mat.hessianRef(poseIOrder, poseJOrder) = penaltyWeight * (jacPoseI.transpose() * jacPoseJ).transpose();
            mat.hessianRef(poseJOrder, poseJOrder) = penaltyWeight * (jacPoseJ.transpose() * jacPoseJ);
            mat.jteRef(poseIOrder) = penaltyWeight * (jacPoseI.transpose() * residual);
            mat.jteRef(poseJOrder) = penaltyWeight * (jacPoseJ.transpose() * residual);
            mat.error_ = penaltyWeight * residualSquaredNorm;
            return 0;
        }

    private:
        bool evaluateResidual(const Eigen::Matrix<double, 3, 4> &Ti,
                              const Eigen::Matrix<double, 3, 4> &Tj,
                              Eigen::Matrix<double, 1, 1> &residual) const
        {
            const Eigen::Matrix3d Ri = Ti.block<3, 3>(0, 0);
            const Eigen::Matrix3d Rj = Tj.block<3, 3>(0, 0);
            const Eigen::Vector3d ti = Ti.col(3);
            const Eigen::Vector3d tj = Tj.col(3);

            const Eigen::Vector3d rayIWorld = Ri * rayI_;
            const Eigen::Vector3d rayJWorld = Rj * rayJ_;
            const Eigen::Vector3d baseline = tj - ti;
            const double baselineNorm = baseline.norm();
            if (!std::isfinite(baselineNorm) || baselineNorm < 1e-12)
                return false;

            residual(0) = baseline.dot(rayIWorld.cross(rayJWorld)) /
                          (std::sqrt(2.0) * baselineNorm + 1e-8);
            return residual.allFinite();
        }

        bool numericJacobian(const Eigen::Matrix<double, 3, 4> &Ti,
                             const Eigen::Matrix<double, 3, 4> &Tj,
                             bool perturbFirstPose,
                             Eigen::Matrix<double, 1, 6> &jacobian) const
        {
            constexpr double eps = 1e-6;
            for (int col = 0; col < 6; ++col)
            {
                Eigen::Matrix<double, 6, 1> delta = Eigen::Matrix<double, 6, 1>::Zero();
                delta(col) = eps;
                const Eigen::Matrix<double, 3, 4> plusI =
                    perturbFirstPose ? manual_factor_detail::applyPoseDelta(Ti, delta) : Ti;
                const Eigen::Matrix<double, 3, 4> plusJ =
                    perturbFirstPose ? Tj : manual_factor_detail::applyPoseDelta(Tj, delta);
                Eigen::Matrix<double, 1, 1> residualPlus;
                if (!evaluateResidual(plusI, plusJ, residualPlus))
                    return false;

                delta(col) = -eps;
                const Eigen::Matrix<double, 3, 4> minusI =
                    perturbFirstPose ? manual_factor_detail::applyPoseDelta(Ti, delta) : Ti;
                const Eigen::Matrix<double, 3, 4> minusJ =
                    perturbFirstPose ? Tj : manual_factor_detail::applyPoseDelta(Tj, delta);
                Eigen::Matrix<double, 1, 1> residualMinus;
                if (!evaluateResidual(minusI, minusJ, residualMinus))
                    return false;

                jacobian(0, col) = (residualPlus(0) - residualMinus(0)) / (2.0 * eps);
            }
            return jacobian.allFinite();
        }

        Eigen::Vector3d rayI_ = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d rayJ_ = Eigen::Vector3d::UnitZ();
        double weight_ = 1.0;
        double robustScaleSquared_ = 1.0;
    };

    class OptFactorManualRelativeRotation final : public OptFactorAbr
    {
    public:
        OptFactorManualRelativeRotation(size_t rotationIIdx,
                                        size_t rotationJIdx,
                                        const Eigen::Matrix3d &relativeRotation,
                                        double weight = 1.0)
            : OptFactorAbr(rotationIIdx, rotationJIdx),
              relR_(relativeRotation),
              weight_(weight) {}

        cb genCB() const override { return &cal_hessians<OptFactorManualRelativeRotation>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *rotationI = static_cast<const OptVarSymRotation3 *>(variables[variableInds_[0]]);
            const auto *rotationJ = static_cast<const OptVarSymRotation3 *>(variables[variableInds_[1]]);

            const Eigen::Matrix3d Ri = rotationI->getEigen();
            const Eigen::Matrix3d Rj = rotationJ->getEigen();
            Eigen::Vector3d residual = calculateResidual(Ri, Rj);
            if (!residual.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix3d jacRotationI;
            Eigen::Matrix3d jacRotationJ;
            numericJacobian(Ri, Rj, true, jacRotationI);
            numericJacobian(Ri, Rj, false, jacRotationJ);
            if (!jacRotationI.allFinite() || !jacRotationJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            residual *= weight_;
            jacRotationI *= weight_;
            jacRotationJ *= weight_;

            mat.prepare(*this);
            const uint32_t rotationIOrder = variableOrder_[0];
            const uint32_t rotationJOrder = variableOrder_[1];
            mat.hessianRef(rotationIOrder, rotationIOrder) = jacRotationI.transpose() * jacRotationI;
            if (rotationIOrder <= rotationJOrder)
                mat.hessianRef(rotationIOrder, rotationJOrder) = jacRotationI.transpose() * jacRotationJ;
            else
                mat.hessianRef(rotationIOrder, rotationJOrder) = (jacRotationI.transpose() * jacRotationJ).transpose();
            mat.hessianRef(rotationJOrder, rotationJOrder) = jacRotationJ.transpose() * jacRotationJ;
            mat.jteRef(rotationIOrder) = jacRotationI.transpose() * residual;
            mat.jteRef(rotationJOrder) = jacRotationJ.transpose() * residual;
            mat.error_ = residual.squaredNorm();
            return 0;
        }

    private:
        static Eigen::Vector3d logSO3(const Eigen::Matrix3d &R)
        {
            const double cosTheta = std::max(-1.0, std::min(1.0, (R.trace() - 1.0) * 0.5));
            const double theta = std::acos(cosTheta);
            if (theta < 1e-12)
            {
                Eigen::Vector3d omega;
                omega << R(2, 1) - R(1, 2),
                    R(0, 2) - R(2, 0),
                    R(1, 0) - R(0, 1);
                return 0.5 * omega;
            }

            const double sinTheta = std::sin(theta);
            if (std::abs(sinTheta) < 1e-12)
                return Eigen::Vector3d::Zero();

            Eigen::Vector3d omega;
            omega << R(2, 1) - R(1, 2),
                R(0, 2) - R(2, 0),
                R(1, 0) - R(0, 1);
            return (theta / (2.0 * sinTheta)) * omega;
        }

        Eigen::Vector3d calculateResidual(const Eigen::Matrix3d &rotationI,
                                          const Eigen::Matrix3d &rotationJ) const
        {
            return logSO3(relR_.transpose() * rotationI * rotationJ.transpose());
        }

        static Eigen::Matrix3d applyDelta(const Eigen::Matrix3d &rotation,
                                          const Eigen::Vector3d &delta)
        {
            OptVarSymRotation3 variable;
            variable.setData(rotation.data());
            double detX[3] = {delta.x(), delta.y(), delta.z()};
            variable.update(detX);
            return variable.getEigen();
        }

        void numericJacobian(const Eigen::Matrix3d &rotationI,
                             const Eigen::Matrix3d &rotationJ,
                             bool perturbFirstRotation,
                             Eigen::Matrix3d &jacobian) const
        {
            constexpr double eps = 1e-6;
            for (int col = 0; col < 3; ++col)
            {
                Eigen::Vector3d delta = Eigen::Vector3d::Zero();
                delta(col) = eps;
                const Eigen::Matrix3d plusI = perturbFirstRotation ? applyDelta(rotationI, delta) : rotationI;
                const Eigen::Matrix3d plusJ = perturbFirstRotation ? rotationJ : applyDelta(rotationJ, delta);

                delta(col) = -eps;
                const Eigen::Matrix3d minusI = perturbFirstRotation ? applyDelta(rotationI, delta) : rotationI;
                const Eigen::Matrix3d minusJ = perturbFirstRotation ? rotationJ : applyDelta(rotationJ, delta);

                jacobian.col(col) = (calculateResidual(plusI, plusJ) -
                                     calculateResidual(minusI, minusJ)) /
                                    (2.0 * eps);
            }
        }

        Eigen::Matrix3d relR_ = Eigen::Matrix3d::Identity();
        double weight_ = 1.0;
    };

    class OptFactorManualRelativeTranslationDirection final : public OptFactorAbr
    {
    public:
        OptFactorManualRelativeTranslationDirection(size_t translationIIdx,
                                                    size_t translationJIdx,
                                                    const Eigen::Matrix3d &rotationI,
                                                    const Eigen::Matrix3d &rotationJ,
                                                    const Eigen::Vector3d &translationIJ,
                                                    double weight = 1.0)
            : OptFactorAbr(translationIIdx, translationJIdx),
              rotationI_(rotationI),
              rotationJ_(rotationJ),
              translationIJ_(translationIJ),
              weight_(weight)
        {
            const double norm = translationIJ_.norm();
            if (norm > 1e-12)
                translationIJ_ /= norm;
        }

        cb genCB() const override { return &cal_hessians<OptFactorManualRelativeTranslationDirection>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *translationI = static_cast<const OptVarSymTranslation3 *>(variables[variableInds_[0]]);
            const auto *translationJ = static_cast<const OptVarSymTranslation3 *>(variables[variableInds_[1]]);

            const Eigen::Vector3d ti = translationI->getEigen();
            const Eigen::Vector3d tj = translationJ->getEigen();
            const Eigen::Vector3d baseline = rotationI_ * ti - rotationJ_ * tj;
            const double baselineNorm = baseline.norm();
            if (!std::isfinite(baselineNorm) || baselineNorm < 1e-12)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const Eigen::Vector3d direction = baseline / baselineNorm;
            Eigen::Vector3d residual = rotationJ_ * translationIJ_ + direction;
            Eigen::Matrix3d normalizeJacobian =
                (Eigen::Matrix3d::Identity() - direction * direction.transpose()) / baselineNorm;
            Eigen::Matrix3d jacTranslationI = normalizeJacobian * rotationI_;
            Eigen::Matrix3d jacTranslationJ = -normalizeJacobian * rotationJ_;

            if (!residual.allFinite() || !jacTranslationI.allFinite() || !jacTranslationJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            residual *= weight_;
            jacTranslationI *= weight_;
            jacTranslationJ *= weight_;

            mat.prepare(*this);
            const uint32_t translationIOrder = variableOrder_[0];
            const uint32_t translationJOrder = variableOrder_[1];
            mat.hessianRef(translationIOrder, translationIOrder) = jacTranslationI.transpose() * jacTranslationI;
            if (translationIOrder <= translationJOrder)
                mat.hessianRef(translationIOrder, translationJOrder) = jacTranslationI.transpose() * jacTranslationJ;
            else
                mat.hessianRef(translationIOrder, translationJOrder) = (jacTranslationI.transpose() * jacTranslationJ).transpose();
            mat.hessianRef(translationJOrder, translationJOrder) = jacTranslationJ.transpose() * jacTranslationJ;
            mat.jteRef(translationIOrder) = jacTranslationI.transpose() * residual;
            mat.jteRef(translationJOrder) = jacTranslationJ.transpose() * residual;
            mat.error_ = residual.squaredNorm();
            return 0;
        }

    private:
        Eigen::Matrix3d rotationI_ = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d rotationJ_ = Eigen::Matrix3d::Identity();
        Eigen::Vector3d translationIJ_ = Eigen::Vector3d::UnitX();
        double weight_ = 1.0;
    };
}

#endif // OPTIMIZE_KEY_FACTORMANUAL_H
