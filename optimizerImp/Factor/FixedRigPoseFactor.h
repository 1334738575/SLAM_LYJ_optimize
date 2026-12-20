#pragma once

#include "keydrive/Factor/FactorAbr.h"
#include "optimizerImp/PoseVariableUtils.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptFactorFixedRigPose final : public OptFactorAbr
    {
    public:
        OptFactorFixedRigPose(size_t mainPoseIdx, size_t subPoseIdx,
                              const COMMON_LYJ::Pose3D& mainFromSub,
                              double weight)
            : OptFactorAbr(mainPoseIdx, subPoseIdx),
              subFromMain_(mainFromSub.inversed()), weight_(weight) {}

        cb genCB() const override { return &cal_hessians<OptFactorFixedRigPose>; }

        int cal_hessian(const std::vector<OptVarAbr*>& variables,
                        OptFactorMatrix& mat) const
        {
            const auto* mainPose = static_cast<const OptVarSymPoseEuler6*>(variables[variableInds_[0]]);
            const auto* subPose = static_cast<const OptVarSymPoseEuler6*>(variables[variableInds_[1]]);
            Eigen::Matrix<double, 6, 1> residual;
            if (!evaluate(mainPose->getEigen(), subPose->getEigen(), residual))
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 6, 6> jacMain;
            Eigen::Matrix<double, 6, 6> jacSub;
            constexpr double eps = 1e-6;
            for (int col = 0; col < 6; ++col)
            {
                double delta[6] = {};
                delta[col] = eps;
                OptVarSymPoseEuler6 plusMain = *mainPose;
                plusMain.update(delta);
                delta[col] = -eps;
                OptVarSymPoseEuler6 minusMain = *mainPose;
                minusMain.update(delta);
                Eigen::Matrix<double, 6, 1> rp, rm;
                if (!evaluate(plusMain.getEigen(), subPose->getEigen(), rp) ||
                    !evaluate(minusMain.getEigen(), subPose->getEigen(), rm))
                    return fillIdentityZeroNormalEquation(*this, variables, mat);
                jacMain.col(col) = (rp - rm) / (2.0 * eps);

                delta[col] = eps;
                OptVarSymPoseEuler6 plusSub = *subPose;
                plusSub.update(delta);
                delta[col] = -eps;
                OptVarSymPoseEuler6 minusSub = *subPose;
                minusSub.update(delta);
                if (!evaluate(mainPose->getEigen(), plusSub.getEigen(), rp) ||
                    !evaluate(mainPose->getEigen(), minusSub.getEigen(), rm))
                    return fillIdentityZeroNormalEquation(*this, variables, mat);
                jacSub.col(col) = (rp - rm) / (2.0 * eps);
            }

            residual *= weight_;
            jacMain *= weight_;
            jacSub *= weight_;
            if (!residual.allFinite() || !jacMain.allFinite() || !jacSub.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t mainOrder = variableOrder_[0];
            const uint32_t subOrder = variableOrder_[1];
            mat.hessianRef(mainOrder, mainOrder) = jacMain.transpose() * jacMain;
            const Eigen::Matrix<double, 6, 6> cross = jacMain.transpose() * jacSub;
            if (mainOrder <= subOrder)
                mat.hessianRef(mainOrder, subOrder) = cross;
            else
                mat.hessianRef(mainOrder, subOrder) = cross.transpose();
            mat.hessianRef(subOrder, subOrder) = jacSub.transpose() * jacSub;
            mat.jteRef(mainOrder) = jacMain.transpose() * residual;
            mat.jteRef(subOrder) = jacSub.transpose() * residual;
            mat.error_ = residual.squaredNorm();
            return 0;
        }

    private:
        bool evaluate(const Eigen::Matrix<double, 3, 4>& mainTwc,
                      const Eigen::Matrix<double, 3, 4>& subTwc,
                      Eigen::Matrix<double, 6, 1>& residual) const
        {
            const COMMON_LYJ::Pose3D mainTcw =
                SLAM_LYJ_Tex::optimizer_imp::poseTcwFromOptimizerTwc(mainTwc);
            const COMMON_LYJ::Pose3D subTcw =
                SLAM_LYJ_Tex::optimizer_imp::poseTcwFromOptimizerTwc(subTwc);
            COMMON_LYJ::Pose3D subFromMain = subFromMain_;
            const COMMON_LYJ::Pose3D expected = subFromMain * mainTcw;
            const Eigen::Matrix3d rotationError = subTcw.getR() * expected.getR().transpose();
            Eigen::AngleAxisd angleAxis(rotationError);
            Eigen::Vector3d rotationResidual = angleAxis.axis() * angleAxis.angle();
            if (!rotationResidual.allFinite())
                rotationResidual.setZero();
            residual.head<3>() = rotationResidual;
            residual.tail<3>() = subTcw.gett() - expected.gett();
            return residual.allFinite();
        }

        COMMON_LYJ::Pose3D subFromMain_;
        double weight_ = 100.0;
    };
}
