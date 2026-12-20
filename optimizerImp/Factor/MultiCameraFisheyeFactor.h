#pragma once

#include "keydrive/Factor/FactorAbr.h"
#include "ImageCommon/dataTex.h"
#include "optimizerImp/Variable/SymVariable.h"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    // Reprojection factor with one shared main-camera pose and a fixed
    // camera-to-main extrinsic. Numeric derivatives keep this independent of
    // the generated fisheye model while preserving the exact rig transform.
    class OptFactorSymMultiCameraReprojectionFisheye final : public OptFactorAbr
    {
    public:
        OptFactorSymMultiCameraReprojectionFisheye(
            size_t poseIdx, size_t pointIdx,
            const COMMON_LYJ::CameraModule* camera,
            const COMMON_LYJ::Pose3D& mainFromCamera,
            double mx, double my, double robustScale = 4.0)
            : OptFactorAbr(poseIdx, pointIdx), camera_(camera),
              mainFromCamera_(mainFromCamera), mx_(mx), my_(my),
              robustScaleSquared_(std::max(1e-12, robustScale) *
                                  std::max(1e-12, robustScale)) {}

        cb genCB() const override
        {
            return &cal_hessians<OptFactorSymMultiCameraReprojectionFisheye>;
        }

        int cal_hessian(const std::vector<OptVarAbr*>& variables,
                        OptFactorMatrix& mat) const
        {
            const auto* pose = static_cast<const OptVarSymPoseEuler6*>(variables[variableInds_[0]]);
            const auto* point = static_cast<const OptVarSymPoint3*>(variables[variableInds_[1]]);
            Eigen::Vector2d residual;
            if (!evaluate(pose->getEigen(), point->getEigen(), residual))
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 2, 6> jacPose;
            Eigen::Matrix<double, 2, 3> jacPoint;
            constexpr double eps = 1e-6;
            for (int col = 0; col < 6; ++col)
            {
                double delta[6] = {};
                delta[col] = eps;
                OptVarSymPoseEuler6 plus = *pose;
                plus.update(delta);
                delta[col] = -eps;
                OptVarSymPoseEuler6 minus = *pose;
                minus.update(delta);
                Eigen::Vector2d rp, rm;
                if (!evaluate(plus.getEigen(), point->getEigen(), rp) ||
                    !evaluate(minus.getEigen(), point->getEigen(), rm))
                    return fillIdentityZeroNormalEquation(*this, variables, mat);
                jacPose.col(col) = (rp - rm) / (2.0 * eps);
            }
            for (int col = 0; col < 3; ++col)
            {
                double delta[3] = {};
                delta[col] = eps;
                OptVarSymPoint3 plus = *point;
                plus.update(delta);
                delta[col] = -eps;
                OptVarSymPoint3 minus = *point;
                minus.update(delta);
                Eigen::Vector2d rp, rm;
                if (!evaluate(pose->getEigen(), plus.getEigen(), rp) ||
                    !evaluate(pose->getEigen(), minus.getEigen(), rm))
                    return fillIdentityZeroNormalEquation(*this, variables, mat);
                jacPoint.col(col) = (rp - rm) / (2.0 * eps);
            }
            if (!residual.allFinite() || !jacPose.allFinite() || !jacPoint.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            // No robust distance penalty during the first three iterations.
            const double penalty = currentOptimizationIteration() < 3
                ? 1.0
                : robustScaleSquared_ / (robustScaleSquared_ + residual.squaredNorm());
            mat.prepare(*this);
            const uint32_t poseOrder = variableOrder_[0];
            const uint32_t pointOrder = variableOrder_[1];
            mat.hessianRef(poseOrder, poseOrder) = penalty * jacPose.transpose() * jacPose;
            const Eigen::Matrix<double, 6, 3> cross = penalty * jacPose.transpose() * jacPoint;
            if (poseOrder <= pointOrder)
                mat.hessianRef(poseOrder, pointOrder) = cross;
            else
                mat.hessianRef(poseOrder, pointOrder) = cross.transpose();
            mat.hessianRef(pointOrder, pointOrder) = penalty * jacPoint.transpose() * jacPoint;
            mat.jteRef(poseOrder) = penalty * jacPose.transpose() * residual;
            mat.jteRef(pointOrder) = penalty * jacPoint.transpose() * residual;
            mat.error_ = penalty * residual.squaredNorm();
            return 0;
        }

    private:
        bool evaluate(const Eigen::Matrix<double, 3, 4>& twc,
                      const Eigen::Vector3d& point,
                      Eigen::Vector2d& residual) const
        {
            if (camera_ == nullptr || !twc.allFinite() || !point.allFinite())
                return false;
            const Eigen::Matrix3d rwc = twc.block<3, 3>(0, 0);
            const Eigen::Vector3d center = twc.col(3);
            const COMMON_LYJ::Pose3D mainTcw(rwc.transpose(), -rwc.transpose() * center);
            const COMMON_LYJ::Pose3D cameraTcw = mainFromCamera_.inversed() * mainTcw;
            const Eigen::Vector3d cameraPoint = cameraTcw * point;
            if (!cameraPoint.allFinite() || cameraPoint.norm() <= 1e-8)
                return false;
            Eigen::Vector2d projected;
            camera_->world2Image(cameraPoint, projected);
            if (!projected.allFinite())
                return false;
            residual = projected - Eigen::Vector2d(mx_, my_);
            return residual.allFinite();
        }

        const COMMON_LYJ::CameraModule* camera_ = nullptr;
        COMMON_LYJ::Pose3D mainFromCamera_;
        double mx_ = 0.0;
        double my_ = 0.0;
        double robustScaleSquared_ = 16.0;
    };
}
