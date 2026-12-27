#ifndef OPTIMIZE_KEY_SYMFACTOR_H
#define OPTIMIZE_KEY_SYMFACTOR_H

#include "keydrive/Factor/FactorAbr.h"
#include "optimizerImp/Factor/EpipolarRayFactor.h"
#include "keydrive/Factor/generated/OptFactorFrameCameraReprojectFunc.h"
#include "keydrive/Factor/generated/OptFactorRelRotationFunc.h"
#include "keydrive/Factor/generated/OptFactorRelTranslationDirectionFunc.h"
#include "keydrive/Factor/generated/OptFactorRelTranslationDistanceFunc.h"
#include "keydrive/Factor/generated/OptFactorRelposeFunc.h"
#include "keydrive/Factor/generated/OptFactorPointPlaneFunc.h"
#include "keydrive/Factor/generated/OptFactorFisheyeReprojectFunc.h"
#include "keydrive/Factor/generated/OptFactorLineReprojectFunc.h"
#include "keydrive/Factor/generated/OptFactorReprojectFunc.h"
#include "keydrive/Factor/generated/OptFactorSurfacePointLineFunc.h"
#include "ImageCommon/dataTex.h"
#include "optimizerImp/Variable/SymVariable.h"

#include <algorithm>
#include <Eigen/Core>
#include <Eigen/QR>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace OPTIMIZE_KEY_LYJ
{
    class OptFactorSymReprojectionPinhole final : public OptFactorAbr
    {
    public:
        OptFactorSymReprojectionPinhole(size_t poseIdx,
                                        size_t pointIdx,
                                        double mx,
                                        double my,
                                        double focal,
                                        double robustScale = 4.0)
            : OptFactorAbr(poseIdx, pointIdx),
              mx_(mx),
              my_(my),
              fx_(focal),
              fy_(focal),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        OptFactorSymReprojectionPinhole(size_t poseIdx,
                                        size_t pointIdx,
                                        double mx,
                                        double my,
                                        double fx,
                                        double fy,
                                        double cx,
                                        double cy,
                                        double robustScale = 4.0)
            : OptFactorAbr(poseIdx, pointIdx),
              mx_(mx),
              my_(my),
              fx_(fx),
              fy_(fy),
              cx_(cx),
              cy_(cy),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        cb genCB() const override { return &cal_hessians<OptFactorSymReprojectionPinhole>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *pose = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *point = static_cast<const OptVarSymPoint3 *>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 2, 1> residual;
            Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPose;
            Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacPoint;
            OptFactorReprojectFunc::calErrAndJac(
                pose->getData(),
                point->getData(),
                residual.data(),
                jacPose.data(),
                jacPoint.data(),
                mx_,
                my_,
                fx_,
                fy_,
                cx_,
                cy_);

            if (!residual.allFinite() || !jacPose.allFinite() || !jacPoint.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const double residualSquaredNorm = residual.squaredNorm();
            // No robust distance penalty during the first three iterations.
            const double penaltyWeight = currentOptimizationIteration() < 3
                ? 1.0
                : robustScaleSquared_ / (robustScaleSquared_ + residualSquaredNorm);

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
        double mx_ = 0.0;
        double my_ = 0.0;
        double fx_ = 0.0;
        double fy_ = 0.0;
        double cx_ = 0.0;
        double cy_ = 0.0;
        double robustScaleSquared_ = 16.0;
    };

    class OptFactorSymMultiCameraReprojectionPinhole final : public OptFactorAbr
    {
    public:
        struct CameraObservation
        {
            CameraObservation()
            {
                camera_to_frame.setZero();
                camera_to_frame.template block<3, 3>(0, 0).setIdentity();
            }

            CameraObservation(int cameraId,
                              const Eigen::Matrix<double, 3, 4>& cameraToFrame,
                              const Eigen::Vector2d& pixel,
                              double fxValue,
                              double fyValue,
                              double cxValue,
                              double cyValue)
                : camera_id(cameraId),
                  camera_to_frame(cameraToFrame),
                  measurement(pixel),
                  fx(fxValue),
                  fy(fyValue),
                  cx(cxValue),
                  cy(cyValue) {}

            int camera_id = -1;
            // T_fc maps camera coordinates into the frame coordinate system.
            Eigen::Matrix<double, 3, 4> camera_to_frame;
            Eigen::Vector2d measurement = Eigen::Vector2d::Zero();
            double fx = 0.0;
            double fy = 0.0;
            double cx = 0.0;
            double cy = 0.0;
        };

        OptFactorSymMultiCameraReprojectionPinhole(
            size_t framePoseIdx,
            size_t pointIdx,
            std::vector<CameraObservation> observations,
            double robustScale = 4.0)
            : OptFactorAbr(framePoseIdx, pointIdx),
              observations_(std::move(observations)),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        void addObservation(CameraObservation observation)
        {
            observations_.push_back(std::move(observation));
        }

        size_t observationCount() const { return observations_.size(); }

        cb genCB() const override
        {
            return &cal_hessians<OptFactorSymMultiCameraReprojectionPinhole>;
        }

        int cal_hessian(const std::vector<OptVarAbr*>& variables, OptFactorMatrix& mat) const
        {
            const auto* frame_pose =
                static_cast<const OptVarSymPoseEuler6*>(variables[variableInds_[0]]);
            const auto* point =
                static_cast<const OptVarSymPoint3*>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 6, 6> hessian_frame =
                Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 3> hessian_frame_point =
                Eigen::Matrix<double, 6, 3>::Zero();
            Eigen::Matrix3d hessian_point = Eigen::Matrix3d::Zero();
            Eigen::Matrix<double, 6, 1> jte_frame =
                Eigen::Matrix<double, 6, 1>::Zero();
            Eigen::Vector3d jte_point = Eigen::Vector3d::Zero();
            double error = 0.0;
            size_t valid_observations = 0;

            for (const CameraObservation& observation : observations_)
            {
                Eigen::Vector2d residual;
                Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jac_frame;
                Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jac_point;
                OptFactorFrameCameraReprojectFunc::calErrAndJac(
                    frame_pose->getData(),
                    observation.camera_to_frame.data(),
                    point->getData(),
                    residual.data(),
                    jac_frame.data(),
                    jac_point.data(),
                    observation.measurement.x(),
                    observation.measurement.y(),
                    observation.fx,
                    observation.fy,
                    observation.cx,
                    observation.cy);

                if (!residual.allFinite() || !jac_frame.allFinite() || !jac_point.allFinite())
                    continue;

                const double residual_squared_norm = residual.squaredNorm();
                // No robust distance penalty during the first three iterations.
                const double penalty_weight = currentOptimizationIteration() < 3
                    ? 1.0
                    : robustScaleSquared_ / (robustScaleSquared_ + residual_squared_norm);
                hessian_frame.noalias() +=
                    penalty_weight * (jac_frame.transpose() * jac_frame);
                hessian_frame_point.noalias() +=
                    penalty_weight * (jac_frame.transpose() * jac_point);
                hessian_point.noalias() +=
                    penalty_weight * (jac_point.transpose() * jac_point);
                jte_frame.noalias() += penalty_weight * (jac_frame.transpose() * residual);
                jte_point.noalias() += penalty_weight * (jac_point.transpose() * residual);
                error += penalty_weight * residual_squared_norm;
                ++valid_observations;
            }

            if (valid_observations == 0)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t frame_order = variableOrder_[0];
            const uint32_t point_order = variableOrder_[1];
            mat.hessianRef(frame_order, frame_order) = hessian_frame;
            if (frame_order <= point_order)
                mat.hessianRef(frame_order, point_order) = hessian_frame_point;
            else
                mat.hessianRef(frame_order, point_order) = hessian_frame_point.transpose();
            mat.hessianRef(point_order, point_order) = hessian_point;
            mat.jteRef(frame_order) = jte_frame;
            mat.jteRef(point_order) = jte_point;
            mat.error_ = error;
            return 0;
        }

    private:
        std::vector<CameraObservation> observations_;
        double robustScaleSquared_ = 16.0;
    };

    class OptFactorSymLineReprojectionPinhole final : public OptFactorAbr
    {
    public:
        OptFactorSymLineReprojectionPinhole(size_t poseIdx,
                                            size_t lineIdx,
                                            const Eigen::Vector2d &point0,
                                            const Eigen::Vector2d &point1,
                                            double fx,
                                            double fy,
                                            double cx,
                                            double cy,
                                            double robustScale = 2.0)
            : OptFactorAbr(poseIdx, lineIdx),
              point0_(point0),
              point1_(point1),
              fx_(fx),
              fy_(fy),
              cx_(cx),
              cy_(cy),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        cb genCB() const override { return &cal_hessians<OptFactorSymLineReprojectionPinhole>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *pose = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *line = static_cast<const OptVarSymLine3 *>(variables[variableInds_[1]]);
            if (!hasValidProjection(*pose, *line))
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 2, 1> residual;
            Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPose;
            Eigen::Matrix<double, 2, 4, Eigen::RowMajor> jacLine;
            OptFactorLineReprojectFunc::calErrAndJac(
                pose->getData(),
                line->getData(),
                residual.data(),
                jacPose.data(),
                jacLine.data(),
                point0_.x(),
                point0_.y(),
                point1_.x(),
                point1_.y(),
                fx_,
                fy_,
                cx_,
                cy_);

            if (!residual.allFinite() || !jacPose.allFinite() || !jacLine.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const double residualSquaredNorm = residual.squaredNorm();
            const double penaltyWeight = robustScaleSquared_ / (robustScaleSquared_ + residualSquaredNorm);

            mat.prepare(*this);
            const uint32_t poseOrder = variableOrder_[0];
            const uint32_t lineOrder = variableOrder_[1];
            mat.hessianRef(poseOrder, poseOrder) = penaltyWeight * (jacPose.transpose() * jacPose);
            if (poseOrder <= lineOrder)
                mat.hessianRef(poseOrder, lineOrder) = penaltyWeight * (jacPose.transpose() * jacLine);
            else
                mat.hessianRef(poseOrder, lineOrder) = penaltyWeight * (jacPose.transpose() * jacLine).transpose();
            mat.hessianRef(lineOrder, lineOrder) = penaltyWeight * (jacLine.transpose() * jacLine);
            mat.jteRef(poseOrder) = penaltyWeight * (jacPose.transpose() * residual);
            mat.jteRef(lineOrder) = penaltyWeight * (jacLine.transpose() * residual);
            mat.error_ = penaltyWeight * residualSquaredNorm;
            return 0;
        }

    private:
        bool hasValidProjection(const OptVarSymPoseEuler6 &pose,
                                const OptVarSymLine3 &line) const
        {
            if (!(std::isfinite(fx_) && std::isfinite(fy_)) ||
                std::abs(fx_) < 1e-12 || std::abs(fy_) < 1e-12)
                return false;

            const Eigen::Matrix<double, 3, 4> Twc = pose.getEigen();
            const Eigen::Matrix3d Rcw = Twc.block<3, 3>(0, 0).transpose();
            const Eigen::Vector3d tcw = -Rcw * Twc.col(3);
            const Eigen::Vector3d directionCamera = Rcw * line.direction();
            const Eigen::Vector3d momentCamera =
                Rcw * line.moment() + tcw.cross(directionCamera);
            const double a = momentCamera.x() / fx_;
            const double b = momentCamera.y() / fy_;
            return momentCamera.allFinite() && a * a + b * b > 1e-20;
        }

        Eigen::Vector2d point0_ = Eigen::Vector2d::Zero();
        Eigen::Vector2d point1_ = Eigen::Vector2d::Zero();
        double fx_ = 0.0;
        double fy_ = 0.0;
        double cx_ = 0.0;
        double cy_ = 0.0;
        double robustScaleSquared_ = 4.0;
    };

    class OptFactorSymSurfacePointLine final : public OptFactorAbr
    {
    public:
        struct MeasurementRef
        {
            const double *pointI = nullptr;
            const double *pointJ = nullptr;
            const double *normalJ = nullptr;
            const double *crossNormalJ = nullptr;
        };

        OptFactorSymSurfacePointLine(size_t poseIIdx,
                                     size_t poseJIdx,
                                     std::vector<MeasurementRef> measurements,
                                     double weight = 1.0,
                                     double robustScale = 0.02)
            : OptFactorAbr(poseIIdx, poseJIdx),
              measurements_(std::move(measurements)),
              weight_(weight),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        int measurementCount() const { return static_cast<int>(measurements_.size()); }

        cb genCB() const override { return &cal_hessians<OptFactorSymSurfacePointLine>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            if (measurements_.empty())
                return fillIdentityZeroNormalEquation(*this, variables, mat);
            const auto *poseI = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *poseJ = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 6, 6> jtjII = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> jtjIJ = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> jtjJJ = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> jteI = Eigen::Matrix<double, 6, 1>::Zero();
            Eigen::Matrix<double, 6, 1> jteJ = Eigen::Matrix<double, 6, 1>::Zero();
            double error = 0.0;
            int validCount = 0;
            for (const MeasurementRef &measurement : measurements_)
            {
                if (!measurementValid(measurement))
                    continue;
                Eigen::Matrix<double, 2, 1> residual;
                Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPoseI;
                Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPoseJ;
                OptFactorSurfacePointLineFunc::calErrAndJac(
                    poseI->getData(),
                    poseJ->getData(),
                    measurement.pointI,
                    measurement.pointJ,
                    measurement.normalJ,
                    measurement.crossNormalJ,
                    residual.data(),
                    jacPoseI.data(),
                    jacPoseJ.data());

                jacPoseI = jacPoseI * poseI->centeredIncrementMap();
                jacPoseJ = jacPoseJ * poseJ->centeredIncrementMap();

                residual *= weight_;
                jacPoseI *= weight_;
                jacPoseJ *= weight_;
                if (!residual.allFinite() || !jacPoseI.allFinite() || !jacPoseJ.allFinite())
                    continue;
                const double residualSquaredNorm = residual.squaredNorm();
                const double penaltyWeight =
                    robustScaleSquared_ / (robustScaleSquared_ + residualSquaredNorm);
                jtjII += penaltyWeight * (jacPoseI.transpose() * jacPoseI);
                jtjIJ += penaltyWeight * (jacPoseI.transpose() * jacPoseJ);
                jtjJJ += penaltyWeight * (jacPoseJ.transpose() * jacPoseJ);
                jteI += penaltyWeight * (jacPoseI.transpose() * residual);
                jteJ += penaltyWeight * (jacPoseJ.transpose() * residual);
                error += penaltyWeight * residualSquaredNorm;
                ++validCount;
            }
            if (validCount <= 0)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t poseIOrder = variableOrder_[0];
            const uint32_t poseJOrder = variableOrder_[1];
            mat.hessianRef(poseIOrder, poseIOrder) = jtjII;
            if (poseIOrder <= poseJOrder)
                mat.hessianRef(poseIOrder, poseJOrder) = jtjIJ;
            else
                mat.hessianRef(poseIOrder, poseJOrder) = jtjIJ.transpose();
            mat.hessianRef(poseJOrder, poseJOrder) = jtjJJ;
            mat.jteRef(poseIOrder) = jteI;
            mat.jteRef(poseJOrder) = jteJ;
            mat.error_ = error / static_cast<double>(validCount);
            return 0;
        }

    private:
        static bool measurementValid(const MeasurementRef &measurement)
        {
            if (measurement.pointI == nullptr || measurement.pointJ == nullptr ||
                measurement.normalJ == nullptr || measurement.crossNormalJ == nullptr)
            {
                return false;
            }
            const Eigen::Map<const Eigen::Vector3d> pointI(measurement.pointI);
            const Eigen::Map<const Eigen::Vector3d> pointJ(measurement.pointJ);
            const Eigen::Map<const Eigen::Vector3d> normalJ(measurement.normalJ);
            const Eigen::Map<const Eigen::Vector3d> crossNormalJ(measurement.crossNormalJ);
            return pointI.allFinite() && pointJ.allFinite() &&
                   normalJ.allFinite() && crossNormalJ.allFinite() &&
                   normalJ.norm() > 1e-8 && crossNormalJ.norm() > 1e-8;
        }

        std::vector<MeasurementRef> measurements_;
        double weight_ = 1.0;
        double robustScaleSquared_ = 4e-4;
    };

    class OptFactorSymReprojectionFisheye final : public OptFactorAbr
    {
    public:
        OptFactorSymReprojectionFisheye(size_t poseIdx,
                                        size_t pointIdx,
                                        size_t cameraIdx,
                                        double mx,
                                        double my,
                                        double robustScale = 4.0)
            : OptFactorAbr(poseIdx, pointIdx, cameraIdx),
              mx_(mx),
              my_(my),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        cb genCB() const override { return &cal_hessians<OptFactorSymReprojectionFisheye>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *pose = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *point = static_cast<const OptVarSymPoint3 *>(variables[variableInds_[1]]);
            const auto *camera = static_cast<const OptVarSymFisheyeCamera8 *>(variables[variableInds_[2]]);

            Eigen::Matrix<double, 2, 1> residual;
            Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPose;
            Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacPoint;
            Eigen::Matrix<double, 2, 8, Eigen::RowMajor> jacCamera;
            OptFactorFisheyeReprojectFunc::calErrAndJac(
                pose->getData(),
                point->getData(),
                camera->getData(),
                residual.data(),
                jacPose.data(),
                jacPoint.data(),
                jacCamera.data(),
                mx_,
                my_);

            if (!residual.allFinite() || !jacPose.allFinite() ||
                !jacPoint.allFinite() || !jacCamera.allFinite())
            {
                // The symbolic theta/r expression has a removable singularity
                // on the optical axis (r=0). Use its analytic limit there.
                const Eigen::Map<const Eigen::Vector3d> pointData(point->getData());
                const double *poseValues = pose->getData();
                const Eigen::Matrix3d Rwc = (Eigen::Matrix3d() <<
                    poseValues[0], poseValues[1], poseValues[2],
                    poseValues[3], poseValues[4], poseValues[5],
                    poseValues[6], poseValues[7], poseValues[8]).finished();
                const Eigen::Vector3d twc(poseValues[9], poseValues[10], poseValues[11]);
                const Eigen::Vector3d pc = Rwc.transpose() * (pointData - twc);
                const double radius = std::hypot(pc.x(), pc.y());
                if (pc.allFinite() && pc.z() > 1e-9 && radius <= 1e-9 &&
                    camera->getData()[0] > 0.0 && camera->getData()[1] > 0.0)
                {
                    residual << camera->getData()[2] - mx_, camera->getData()[3] - my_;
                    jacPose.setZero();
                    jacPoint.setZero();
                    jacPoint(0, 0) = camera->getData()[0] / pc.z();
                    jacPoint(1, 1) = camera->getData()[1] / pc.z();
                    jacCamera.setZero();
                    jacCamera(0, 2) = 1.0;
                    jacCamera(1, 3) = 1.0;
                }
                else
                {
                    return fillIdentityZeroNormalEquation(*this, variables, mat);
                }
            }

            const double residualSquaredNorm = residual.squaredNorm();
            if (!std::isfinite(residualSquaredNorm))
                return fillIdentityZeroNormalEquation(*this, variables, mat);
            const double penaltyWeight = robustScaleSquared_ / (robustScaleSquared_ + residualSquaredNorm);

            const Eigen::Matrix<double, 6, 6> hPosePose = penaltyWeight * (jacPose.transpose() * jacPose);
            const Eigen::Matrix<double, 6, 3> hPosePoint = penaltyWeight * (jacPose.transpose() * jacPoint);
            const Eigen::Matrix<double, 6, 8> hPoseCamera = penaltyWeight * (jacPose.transpose() * jacCamera);
            const Eigen::Matrix<double, 3, 3> hPointPoint = penaltyWeight * (jacPoint.transpose() * jacPoint);
            const Eigen::Matrix<double, 3, 8> hPointCamera = penaltyWeight * (jacPoint.transpose() * jacCamera);
            const Eigen::Matrix<double, 8, 8> hCameraCamera = penaltyWeight * (jacCamera.transpose() * jacCamera);
            const Eigen::Matrix<double, 6, 1> jPose = penaltyWeight * (jacPose.transpose() * residual);
            const Eigen::Matrix<double, 3, 1> jPoint = penaltyWeight * (jacPoint.transpose() * residual);
            const Eigen::Matrix<double, 8, 1> jCamera = penaltyWeight * (jacCamera.transpose() * residual);

            if (!hPosePose.allFinite() || !hPosePoint.allFinite() ||
                !hPoseCamera.allFinite() || !hPointPoint.allFinite() ||
                !hPointCamera.allFinite() || !hCameraCamera.allFinite() ||
                !jPose.allFinite() || !jPoint.allFinite() || !jCamera.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t poseOrder = variableOrder_[0];
            const uint32_t pointOrder = variableOrder_[1];
            const uint32_t cameraOrder = variableOrder_[2];
            auto setCrossBlock = [&](uint32_t rowOrder, uint32_t colOrder, const Eigen::MatrixXd &block)
            {
                if (rowOrder <= colOrder)
                    mat.hessianRef(rowOrder, colOrder) = block;
                else
                    mat.hessianRef(rowOrder, colOrder) = block.transpose();
            };

            mat.hessianRef(poseOrder, poseOrder) = hPosePose;
            setCrossBlock(poseOrder, pointOrder, hPosePoint);
            setCrossBlock(poseOrder, cameraOrder, hPoseCamera);
            mat.hessianRef(pointOrder, pointOrder) = hPointPoint;
            setCrossBlock(pointOrder, cameraOrder, hPointCamera);
            mat.hessianRef(cameraOrder, cameraOrder) = hCameraCamera;
            mat.jteRef(poseOrder) = jPose;
            mat.jteRef(pointOrder) = jPoint;
            mat.jteRef(cameraOrder) = jCamera;
            mat.error_ = penaltyWeight * residualSquaredNorm;
            return 0;
        }

    private:
        double mx_ = 0.0;
        double my_ = 0.0;
        double robustScaleSquared_ = 16.0;
    };

    class OptFactorSymFisheyeCameraPrior final : public OptFactorAbr
    {
    public:
        OptFactorSymFisheyeCameraPrior(
            size_t cameraIdx,
            const Eigen::Matrix<double, 8, 1> &mean,
            const Eigen::Matrix<double, 8, 1> &sigma)
            : OptFactorAbr(cameraIdx), mean_(mean)
        {
            for (int i = 0; i < 8; ++i)
            {
                const double safeSigma = std::max(1e-12, std::abs(sigma(i)));
                inverseVariance_(i) = 1.0 / (safeSigma * safeSigma);
            }
        }

        cb genCB() const override { return &cal_hessians<OptFactorSymFisheyeCameraPrior>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *camera = static_cast<const OptVarSymFisheyeCamera8 *>(variables[variableInds_[0]]);
            if (camera == nullptr)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            const Eigen::Matrix<double, 8, 1> delta = camera->getEigen() - mean_;
            const Eigen::Matrix<double, 8, 1> jte = inverseVariance_.cwiseProduct(delta);
            if (!delta.allFinite() || !jte.allFinite() || !inverseVariance_.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            mat.hessianRef(0, 0) = inverseVariance_.asDiagonal();
            mat.jteRef(0) = jte;
            mat.error_ = delta.dot(jte);
            return 0;
        }

    private:
        Eigen::Matrix<double, 8, 1> mean_ = Eigen::Matrix<double, 8, 1>::Zero();
        Eigen::Matrix<double, 8, 1> inverseVariance_ = Eigen::Matrix<double, 8, 1>::Ones();
    };

    class OptFactorSymRelativePoseEuler final : public OptFactorAbr
    {
    public:
        OptFactorSymRelativePoseEuler(size_t poseIIdx,
                                      size_t poseJIdx,
                                      double mr,
                                      double mp,
                                      double my,
                                      double mtx,
                                      double mty,
                                      double mtz,
                                      double weight = 1.0)
            : OptFactorAbr(poseIIdx, poseJIdx),
              weight_(weight)
        {
            relposeData_.setZero();
            relposeData_.block<3, 3>(0, 0) = eulerToRot(mr, mp, my);
            relposeData_.col(3) = Eigen::Vector3d(mtx, mty, mtz);
        }

        OptFactorSymRelativePoseEuler(size_t poseIIdx,
                                      size_t poseJIdx,
                                      const Eigen::Matrix3d &relativeRotation,
                                      const Eigen::Vector3d &relativeTranslation,
                                      double weight = 1.0)
            : OptFactorAbr(poseIIdx, poseJIdx),
              weight_(weight)
        {
            relposeData_.block<3, 3>(0, 0) = relativeRotation;
            relposeData_.col(3) = relativeTranslation;
        }

        cb genCB() const override { return &cal_hessians<OptFactorSymRelativePoseEuler>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *poseI = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *poseJ = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 6, 1> residual;
            Eigen::Matrix<double, 6, 6, Eigen::RowMajor> jacPoseI;
            Eigen::Matrix<double, 6, 6, Eigen::RowMajor> jacPoseJ;
            OptFactorRelposeFunc::calErrAndJac(
                poseI->getData(),
                poseJ->getData(),
                relposeData_.data(),
                residual.data(),
                jacPoseI.data(),
                jacPoseJ.data());

            residual *= weight_;
            jacPoseI *= weight_;
            jacPoseJ *= weight_;

            if (!residual.allFinite() || !jacPoseI.allFinite() || !jacPoseJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t poseIOrder = variableOrder_[0];
            const uint32_t poseJOrder = variableOrder_[1];
            mat.hessianRef(poseIOrder, poseIOrder) = jacPoseI.transpose() * jacPoseI;
            if (poseIOrder <= poseJOrder)
                mat.hessianRef(poseIOrder, poseJOrder) = jacPoseI.transpose() * jacPoseJ;
            else
                mat.hessianRef(poseIOrder, poseJOrder) = (jacPoseI.transpose() * jacPoseJ).transpose();
            mat.hessianRef(poseJOrder, poseJOrder) = jacPoseJ.transpose() * jacPoseJ;
            mat.jteRef(poseIOrder) = jacPoseI.transpose() * residual;
            mat.jteRef(poseJOrder) = jacPoseJ.transpose() * residual;
            mat.error_ = residual.squaredNorm();
            return 0;
        }

    private:
        static Eigen::Matrix3d eulerToRot(double r, double p, double w)
        {
            const double cr = std::cos(r);
            const double sr = std::sin(r);
            const double cp = std::cos(p);
            const double sp = std::sin(p);
            const double cw = std::cos(w);
            const double sw = std::sin(w);
            Eigen::Matrix3d R;
            R << cr * cp, cr * sp * sw - sr * cw, cr * sp * cw + sr * sw,
                sr * cp, sr * sp * sw + cr * cw, sr * sp * cw - cr * sw,
                -sp, cp * sw, cp * cw;
            return R;
        }

        Eigen::Matrix<double, 3, 4> relposeData_ = Eigen::Matrix<double, 3, 4>::Zero();
        double weight_ = 1.0;
    };

    class OptFactorSymRelativeRotation final : public OptFactorAbr
    {
    public:
        OptFactorSymRelativeRotation(size_t rotationIIdx,
                                     size_t rotationJIdx,
                                     const Eigen::Matrix3d &relativeRotation,
                                     double weight = 1.0)
            : OptFactorAbr(rotationIIdx, rotationJIdx),
              relR_(relativeRotation),
              weight_(weight) {}

        cb genCB() const override { return &cal_hessians<OptFactorSymRelativeRotation>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *rotationI = static_cast<const OptVarSymRotation3 *>(variables[variableInds_[0]]);
            const auto *rotationJ = static_cast<const OptVarSymRotation3 *>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 3, 1> residual;
            Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacRotationI;
            Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacRotationJ;
            OptFactorRelRotationFunc::calErrAndJac(
                rotationI->getData(),
                rotationJ->getData(),
                relR_.data(),
                residual.data(),
                jacRotationI.data(),
                jacRotationJ.data());

            residual *= weight_;
            jacRotationI *= weight_;
            jacRotationJ *= weight_;

            if (!residual.allFinite() || !jacRotationI.allFinite() || !jacRotationJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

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
        Eigen::Matrix3d relR_ = Eigen::Matrix3d::Identity();
        double weight_ = 1.0;
    };

    class OptFactorSymRelativeTranslation final : public OptFactorAbr
    {
    public:
        OptFactorSymRelativeTranslation(size_t translationIIdx,
                                        size_t translationJIdx,
                                        const Eigen::Matrix3d &rotationI,
                                        const Eigen::Matrix3d &rotationJ,
                                        const Eigen::Vector3d &translationIJ,
                                        double weight = 1.0,
                                        double distance = 0.0)
            : OptFactorAbr(translationIIdx, translationJIdx),
              rotationI_(rotationI),
              rotationJ_(rotationJ),
              translationIJ_(translationIJ),
              weight_(weight),
              distance_(distance) {}

        cb genCB() const override { return &cal_hessians<OptFactorSymRelativeTranslation>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *translationI = static_cast<const OptVarSymTranslation3 *>(variables[variableInds_[0]]);
            const auto *translationJ = static_cast<const OptVarSymTranslation3 *>(variables[variableInds_[1]]);

            Eigen::Matrix<double, 3, 1> residualDirection;
            Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacDirectionI;
            Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacDirectionJ;
            const Eigen::Matrix3d rotationIForGenerated = rotationI_.transpose();
            const Eigen::Matrix3d rotationJForGenerated = rotationJ_.transpose();
            OptFactorRelTranslationDirectionFunc::calErrAndJac(
                translationI->getData(),
                translationJ->getData(),
                rotationIForGenerated.data(),
                rotationJForGenerated.data(),
                translationIJ_.data(),
                residualDirection.data(),
                jacDirectionI.data(),
                jacDirectionJ.data());

            residualDirection *= weight_;
            jacDirectionI *= weight_;
            jacDirectionJ *= weight_;

            if (!residualDirection.allFinite() || !jacDirectionI.allFinite() || !jacDirectionJ.allFinite())
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix3d hessianII = jacDirectionI.transpose() * jacDirectionI;
            Eigen::Matrix3d hessianIJ = jacDirectionI.transpose() * jacDirectionJ;
            Eigen::Matrix3d hessianJJ = jacDirectionJ.transpose() * jacDirectionJ;
            Eigen::Vector3d jteI = jacDirectionI.transpose() * residualDirection;
            Eigen::Vector3d jteJ = jacDirectionJ.transpose() * residualDirection;
            double error = residualDirection.squaredNorm();

            if (std::isfinite(distance_) && distance_ > 1e-9)
            {
                Eigen::Matrix<double, 1, 1> residualDistance;
                Eigen::Matrix<double, 1, 3, Eigen::RowMajor> jacDistanceI;
                Eigen::Matrix<double, 1, 3, Eigen::RowMajor> jacDistanceJ;
                OptFactorRelTranslationDistanceFunc::calErrAndJac(
                    translationI->getData(),
                    translationJ->getData(),
                    rotationIForGenerated.data(),
                    rotationJForGenerated.data(),
                    distance_,
                    residualDistance.data(),
                    jacDistanceI.data(),
                    jacDistanceJ.data());

                const double distanceWeight = weight_ / std::max(distance_, 1.0);
                residualDistance *= distanceWeight;
                jacDistanceI *= distanceWeight;
                jacDistanceJ *= distanceWeight;

                if (!residualDistance.allFinite() || !jacDistanceI.allFinite() || !jacDistanceJ.allFinite())
                    return fillIdentityZeroNormalEquation(*this, variables, mat);

                hessianII += jacDistanceI.transpose() * jacDistanceI;
                hessianIJ += jacDistanceI.transpose() * jacDistanceJ;
                hessianJJ += jacDistanceJ.transpose() * jacDistanceJ;
                jteI += jacDistanceI.transpose() * residualDistance;
                jteJ += jacDistanceJ.transpose() * residualDistance;
                error += residualDistance.squaredNorm();
            }

            mat.prepare(*this);
            const uint32_t translationIOrder = variableOrder_[0];
            const uint32_t translationJOrder = variableOrder_[1];
            mat.hessianRef(translationIOrder, translationIOrder) = hessianII;
            if (translationIOrder <= translationJOrder)
                mat.hessianRef(translationIOrder, translationJOrder) = hessianIJ;
            else
                mat.hessianRef(translationIOrder, translationJOrder) = hessianIJ.transpose();
            mat.hessianRef(translationJOrder, translationJOrder) = hessianJJ;
            mat.jteRef(translationIOrder) = jteI;
            mat.jteRef(translationJOrder) = jteJ;
            mat.error_ = error;
            return 0;
        }

    private:
        Eigen::Matrix3d rotationI_ = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d rotationJ_ = Eigen::Matrix3d::Identity();
        Eigen::Vector3d translationIJ_ = Eigen::Vector3d::UnitX();
        double weight_ = 1.0;
        double distance_ = 0.0;
    };

    class OptFactorSymTextureMeshDepthMatch final : public OptFactorAbr
    {
    public:
        struct DepthMatch
        {
            const SLAM_LYJ_Tex::FrameDataTex *srcFrame = nullptr;
            const SLAM_LYJ_Tex::FrameDataTex *dstFrame = nullptr;
            std::vector<cv::DMatch> orbMatches;
            // Fixed multi-camera rig: the pose variable is the rig main-camera
            // Twc shared by all views of a frame.  For a sub-camera view the
            // effective camera Twc is Twc_main * T_main_sub, where (rigR, rigT)
            // is T_main_sub (sub-camera coordinates -> main-camera coordinates).
            bool srcHasRigExtrinsic = false;
            bool dstHasRigExtrinsic = false;
            Eigen::Matrix3d srcRigR = Eigen::Matrix3d::Identity();
            Eigen::Vector3d srcRigT = Eigen::Vector3d::Zero();
            Eigen::Matrix3d dstRigR = Eigen::Matrix3d::Identity();
            Eigen::Vector3d dstRigT = Eigen::Vector3d::Zero();
        };

        OptFactorSymTextureMeshDepthMatch(size_t poseIIdx,
                                          size_t poseJIdx,
                                          DepthMatch match,
                                          double reprojectionWeight = 1.0,
                                          double planeWeight = 1.0,
                                          double robustScale = 1.0)
            : OptFactorAbr(poseIIdx, poseJIdx),
              match_(std::move(match)),
              reprojectionWeight_(reprojectionWeight),
              planeWeight_(planeWeight),
              robustScaleSquared_(std::max(1e-12, robustScale) * std::max(1e-12, robustScale)) {}

        void setFaceGeometry(const std::vector<Eigen::Vector3f> *faceCenters,
                             const std::vector<Eigen::Vector3f> *faceNormals)
        {
            faceCenters_ = faceCenters;
            faceNormals_ = faceNormals;
        }

        int matchCount() const { return static_cast<int>(match_.orbMatches.size()); }

        cb genCB() const override { return &cal_hessians<OptFactorSymTextureMeshDepthMatch>; }

        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const
        {
            const auto *poseI = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[0]]);
            const auto *poseJ = static_cast<const OptVarSymPoseEuler6 *>(variables[variableInds_[1]]);

            if (faceCenters_ == nullptr || faceNormals_ == nullptr)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            Eigen::Matrix<double, 6, 6> jtjII = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> jtjIJ = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> jtjJJ = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> jteI = Eigen::Matrix<double, 6, 1>::Zero();
            Eigen::Matrix<double, 6, 1> jteJ = Eigen::Matrix<double, 6, 1>::Zero();
            double error = 0.0;
            int validCount = 0;

            // Fixed rig: the shared pose variable stores the main-camera Twc;
            // compose each view's own camera pose from its rig extrinsic.
            const Eigen::Matrix<double, 3, 4> poseIData = effectivePose(poseI->getData(),
                match_.srcHasRigExtrinsic, match_.srcRigR, match_.srcRigT);
            const Eigen::Matrix<double, 3, 4> poseJData = effectivePose(poseJ->getData(),
                match_.dstHasRigExtrinsic, match_.dstRigR, match_.dstRigT);
            for (const cv::DMatch &dmatch : match_.orbMatches)
            {
                Eigen::Matrix<double, 2, 1> residual;
                Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPoseI;
                Eigen::Matrix<double, 2, 6, Eigen::RowMajor> jacPoseJ;
                if (!linearize(dmatch, poseIData.data(), poseJData.data(), residual, jacPoseI, jacPoseJ))
                    continue;

                jtjII += jacPoseI.transpose() * jacPoseI;
                jtjIJ += jacPoseI.transpose() * jacPoseJ;
                jtjJJ += jacPoseJ.transpose() * jacPoseJ;
                jteI += jacPoseI.transpose() * residual;
                jteJ += jacPoseJ.transpose() * residual;
                error += residual.squaredNorm();
                ++validCount;
            }

            if (validCount <= 0)
                return fillIdentityZeroNormalEquation(*this, variables, mat);

            mat.prepare(*this);
            const uint32_t poseIOrder = variableOrder_[0];
            const uint32_t poseJOrder = variableOrder_[1];
            mat.hessianRef(poseIOrder, poseIOrder) = jtjII;
            if (poseIOrder <= poseJOrder)
                mat.hessianRef(poseIOrder, poseJOrder) = jtjIJ;
            else
                mat.hessianRef(poseIOrder, poseJOrder) = jtjIJ.transpose();
            mat.hessianRef(poseJOrder, poseJOrder) = jtjJJ;
            mat.jteRef(poseIOrder) = jteI;
            mat.jteRef(poseJOrder) = jteJ;
            mat.error_ = error / static_cast<double>(validCount);
            return 0;
        }

    private:
        static Eigen::Matrix<double, 3, 4> poseMatrix(const double *data)
        {
            return Eigen::Map<const Eigen::Matrix<double, 3, 4>>(data);
        }

        // Effective camera Twc for a view from the (possibly shared rig main
        // camera) pose variable data.  The pose-variable increment is a left
        // multiplication, so the numeric Jacobians computed by linearize()
        // for this composed Twc are also valid for the shared main-camera
        // variable.
        static Eigen::Matrix<double, 3, 4> effectivePose(const double *variableData,
                                                         bool hasRigExtrinsic,
                                                         const Eigen::Matrix3d &rigR,
                                                         const Eigen::Vector3d &rigT)
        {
            const Eigen::Map<const Eigen::Matrix<double, 3, 4>> mainTwc(variableData);
            if (!hasRigExtrinsic)
                return mainTwc;
            Eigen::Matrix<double, 3, 4> viewTwc;
            viewTwc.leftCols<3>() = mainTwc.leftCols<3>() * rigR;
            viewTwc.col(3) = mainTwc.leftCols<3>() * rigT + mainTwc.col(3);
            return viewTwc;
        }

        static bool pixelToCameraPoint(const Eigen::Vector2d &uv,
                                       double depth,
                                       double fx,
                                       double fy,
                                       double cx,
                                       double cy,
                                       Eigen::Vector3d &pointCamera)
        {
            if (!uv.allFinite() ||
                !std::isfinite(depth) ||
                !std::isfinite(fx) ||
                !std::isfinite(fy) ||
                std::abs(fx) < 1e-12 ||
                std::abs(fy) < 1e-12 ||
                depth <= 1e-9)
            {
                return false;
            }

            pointCamera.x() = (uv.x() - cx) * depth / fx;
            pointCamera.y() = (uv.y() - cy) * depth / fy;
            pointCamera.z() = depth;
            return pointCamera.allFinite();
        }

        bool linearize(const cv::DMatch &dmatch,
                       const double *poseIData,
                       const double *poseJData,
                       Eigen::Matrix<double, 2, 1> &residual,
                       Eigen::Matrix<double, 2, 6, Eigen::RowMajor> &jacPoseI,
                       Eigen::Matrix<double, 2, 6, Eigen::RowMajor> &jacPoseJ) const
        {
            if (match_.srcFrame == nullptr ||
                match_.dstFrame == nullptr ||
                faceCenters_ == nullptr ||
                faceNormals_ == nullptr)
            {
                return false;
            }

            const int srcKpId = dmatch.queryIdx;
            const int dstKpId = dmatch.trainIdx;
            if (srcKpId < 0 || dstKpId < 0 ||
                srcKpId >= static_cast<int>(match_.srcFrame->orbKeypoints.size()) ||
                dstKpId >= static_cast<int>(match_.dstFrame->orbKeypoints.size()) ||
                srcKpId >= static_cast<int>(match_.srcFrame->keypointDepths.size()) ||
                srcKpId >= static_cast<int>(match_.srcFrame->fIds.size()))
            {
                return false;
            }

            const float depth = match_.srcFrame->keypointDepths[static_cast<size_t>(srcKpId)];
            const int faceId = match_.srcFrame->fIds[static_cast<size_t>(srcKpId)];
            if (!std::isfinite(depth) ||
                depth <= 1e-6f ||
                faceId < 0 ||
                faceId >= static_cast<int>(faceCenters_->size()) ||
                faceId >= static_cast<int>(faceNormals_->size()))
            {
                return false;
            }

            const cv::Point2f &srcUv = match_.srcFrame->orbKeypoints[static_cast<size_t>(srcKpId)].pt;
            const cv::Point2f &dstUv = match_.dstFrame->orbKeypoints[static_cast<size_t>(dstKpId)].pt;
            const Eigen::Vector2d uvI(srcUv.x, srcUv.y);
            const Eigen::Vector2d uvJ(dstUv.x, dstUv.y);
            const double depthI = static_cast<double>(depth);
            const double fxI = match_.srcFrame->cam->fx();
            const double fyI = match_.srcFrame->cam->fy();
            const double cxI = match_.srcFrame->cam->cx();
            const double cyI = match_.srcFrame->cam->cy();
            const double fxJ = match_.dstFrame->cam->fx();
            const double fyJ = match_.dstFrame->cam->fy();
            const double cxJ = match_.dstFrame->cam->cx();
            const double cyJ = match_.dstFrame->cam->cy();
            const Eigen::Vector3d planePointWorld = (*faceCenters_)[static_cast<size_t>(faceId)].cast<double>();
            const Eigen::Vector3d planeNormalWorldRaw = (*faceNormals_)[static_cast<size_t>(faceId)].cast<double>();

            const Eigen::Matrix<double, 3, 4> poseI = poseMatrix(poseIData);
            const Eigen::Matrix<double, 3, 4> poseJ = poseMatrix(poseJData);
            const Eigen::Matrix3d RwcI = poseI.block<3, 3>(0, 0);
            const Eigen::Vector3d twcI = poseI.col(3);
            const Eigen::Matrix3d RwcJ = poseJ.block<3, 3>(0, 0);
            const Eigen::Vector3d twcJ = poseJ.col(3);

            Eigen::Vector3d sourcePointCamera;
            const bool sourcePointValid = match_.srcFrame->cam->getType() == COMMON_LYJ::FISHEYE
                ? (match_.srcFrame->cam->image2World(uvI, depthI, sourcePointCamera), sourcePointCamera.allFinite())
                : pixelToCameraPoint(uvI, depthI, fxI, fyI, cxI, cyI, sourcePointCamera);
            if (!sourcePointValid ||
                !uvJ.allFinite() ||
                !planePointWorld.allFinite() ||
                !planeNormalWorldRaw.allFinite() ||
                std::abs(fxJ) < 1e-12 ||
                std::abs(fyJ) < 1e-12)
            {
                return false;
            }

            const Eigen::Vector3d pointWorld = RwcI * sourcePointCamera + twcI;
            const Eigen::Vector3d pointCameraJ = RwcJ.transpose() * (pointWorld - twcJ);
            const bool fisheye_projection =
                match_.srcFrame->cam->getType() == COMMON_LYJ::FISHEYE ||
                match_.dstFrame->cam->getType() == COMMON_LYJ::FISHEYE;
            if (!pointWorld.allFinite() || !pointCameraJ.allFinite() ||
                (!fisheye_projection && pointCameraJ.z() <= 1e-9))
            {
                return false;
            }

            const double normalNorm = planeNormalWorldRaw.norm();
            if (normalNorm <= 1e-12)
            {
                return false;
            }
            const Eigen::Vector3d planeNormalWorld = planeNormalWorldRaw / normalNorm;
            const double planeD = -planeNormalWorld.dot(planePointWorld);
            if (!planeNormalWorld.allFinite() || !std::isfinite(planeD))
            {
                return false;
            }

            Eigen::Matrix<double, 2, 1> reprojI;
            Eigen::Matrix<double, 2, 1> reprojJ;
            Eigen::Matrix<double, 2, 6, Eigen::RowMajor> directJacPoseI;
            Eigen::Matrix<double, 2, 6, Eigen::RowMajor> directJacPoseJ;
            Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacReprojIWorldPoint;
            Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacReprojJWorldPoint;
            if (!fisheye_projection)
            {
                OptFactorReprojectFunc::calErrAndJac(
                    poseIData,
                    pointWorld.data(),
                    reprojI.data(),
                    directJacPoseI.data(),
                    jacReprojIWorldPoint.data(),
                    uvI.x(),
                    uvI.y(),
                    fxI,
                    fyI,
                    cxI,
                    cyI);
                OptFactorReprojectFunc::calErrAndJac(
                    poseJData,
                    pointWorld.data(),
                    reprojJ.data(),
                    directJacPoseJ.data(),
                    jacReprojJWorldPoint.data(),
                    uvJ.x(),
                    uvJ.y(),
                    fxJ,
                    fyJ,
                    cxJ,
                    cyJ);
            }
            else
            {
                // Fisheye cameras need the camera model for the projection and
                // its derivative; pinhole keeps the analytic helper above.
                // Numeric derivatives follow the same 6-dof increment the pose
                // variable applies (OptVarPose3DFunc::update) so the normal
                // equations stay consistent with the solver.
                const auto projectPoint = [](const COMMON_LYJ::CameraModule &camera,
                                             const double *poseData,
                                             const Eigen::Vector3d &pw,
                                             Eigen::Vector2d &uv) -> bool
                {
                    // poseData is the column-major Twc (same layout that
                    // poseMatrix() maps).  Eigen's comma initializer fills a
                    // matrix row by row, so feeding the column-major array to
                    // << gives Rcw, not Rwc, and transposing it then gave
                    // Rwc * (pw - twc) instead of the correct
                    // pc = Rwc^T * (pw - twc).  Map the 3x4 directly instead.
                    const Eigen::Map<const Eigen::Matrix<double, 3, 4>> Twc(poseData);
                    const Eigen::Vector3d pc = Twc.block<3, 3>(0, 0).transpose() * (pw - Twc.col(3));
                    if (!pc.allFinite())
                        return false;
                    uv.setZero();
                    camera.world2Image(pc, uv);
                    return std::isfinite(uv.x()) && std::isfinite(uv.y());
                };
                Eigen::Vector2d projected;
                if (!projectPoint(*match_.srcFrame->cam, poseIData, pointWorld, projected))
                    return false;
                reprojI = projected - uvI;
                if (!projectPoint(*match_.dstFrame->cam, poseJData, pointWorld, projected))
                    return false;
                reprojJ = projected - uvJ;

                const double pointStep = 1e-5;
                for (int axis = 0; axis < 3; ++axis)
                {
                    Eigen::Vector3d plus = pointWorld;
                    Eigen::Vector3d minus = pointWorld;
                    plus[axis] += pointStep;
                    minus[axis] -= pointStep;
                    Eigen::Vector2d uvPlus, uvMinus;
                    if (!projectPoint(*match_.srcFrame->cam, poseIData, plus, uvPlus) ||
                        !projectPoint(*match_.srcFrame->cam, poseIData, minus, uvMinus))
                        return false;
                    jacReprojIWorldPoint.col(axis) = (uvPlus - uvMinus) / (2.0 * pointStep);
                    if (!projectPoint(*match_.dstFrame->cam, poseJData, plus, uvPlus) ||
                        !projectPoint(*match_.dstFrame->cam, poseJData, minus, uvMinus))
                        return false;
                    jacReprojJWorldPoint.col(axis) = (uvPlus - uvMinus) / (2.0 * pointStep);
                }
                const double poseStep[6] = { 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5 };
                const auto poseJacobian = [&](const COMMON_LYJ::CameraModule &camera,
                                              const double *poseData,
                                              Eigen::Matrix<double, 2, 6, Eigen::RowMajor> &jac) -> bool
                {
                    for (int k = 0; k < 6; ++k)
                    {
                        double plusData[12];
                        double minusData[12];
                        std::memcpy(plusData, poseData, sizeof(plusData));
                        std::memcpy(minusData, poseData, sizeof(minusData));
                        double delta[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
                        delta[k] = poseStep[k];
                        OptVarPose3DFunc::update(plusData, delta);
                        delta[k] = -poseStep[k];
                        OptVarPose3DFunc::update(minusData, delta);
                        Eigen::Vector2d uvPlus, uvMinus;
                        if (!projectPoint(camera, plusData, pointWorld, uvPlus) ||
                            !projectPoint(camera, minusData, pointWorld, uvMinus))
                            return false;
                        jac.col(k) = (uvPlus - uvMinus) / (2.0 * poseStep[k]);
                    }
                    return true;
                };
                if (!poseJacobian(*match_.srcFrame->cam, poseIData, directJacPoseI) ||
                    !poseJacobian(*match_.dstFrame->cam, poseJData, directJacPoseJ))
                    return false;
            }

            Eigen::Matrix<double, 1, 1> planeResidual;
            Eigen::Matrix<double, 1, 3, Eigen::RowMajor> jacPlaneWorldPoint;
            OptFactorPointPlaneFunc::calErrAndJac(
                pointWorld.data(),
                planeResidual.data(),
                jacPlaneWorldPoint.data(),
                planeNormalWorld.x(),
                planeNormalWorld.y(),
                planeNormalWorld.z(),
                planeD);

            if (!reprojI.allFinite() ||
                !reprojJ.allFinite() ||
                !planeResidual.allFinite() ||
                !directJacPoseI.allFinite() ||
                !directJacPoseJ.allFinite() ||
                !jacReprojIWorldPoint.allFinite() ||
                !jacReprojJWorldPoint.allFinite() ||
                !jacPlaneWorldPoint.allFinite())
            {
                return false;
            }

            Eigen::Matrix<double, 5, 1> rawResidual;
            Eigen::Matrix<double, 5, 6, Eigen::RowMajor> rawJacPoseI =
                Eigen::Matrix<double, 5, 6, Eigen::RowMajor>::Zero();
            Eigen::Matrix<double, 5, 6, Eigen::RowMajor> rawJacPoseJ =
                Eigen::Matrix<double, 5, 6, Eigen::RowMajor>::Zero();
            Eigen::Matrix<double, 5, 3, Eigen::RowMajor> rawJacPoint =
                Eigen::Matrix<double, 5, 3, Eigen::RowMajor>::Zero();

            rawResidual.template segment<2>(0) = reprojI;
            rawResidual.template segment<2>(2) = reprojJ;
            rawResidual(4) = planeResidual(0);

            rawJacPoseI.template block<2, 6>(0, 0) = directJacPoseI;
            rawJacPoseJ.template block<2, 6>(2, 0) = directJacPoseJ;
            rawJacPoint.template block<2, 3>(0, 0) = jacReprojIWorldPoint;
            rawJacPoint.template block<2, 3>(2, 0) = jacReprojJWorldPoint;
            rawJacPoint.template block<1, 3>(4, 0) = jacPlaneWorldPoint;

            const double reprojectionSquaredNorm =
                rawResidual.template segment<2>(0).squaredNorm() +
                rawResidual.template segment<2>(2).squaredNorm();
            const double robustWeight = std::sqrt(robustScaleSquared_ / (robustScaleSquared_ + reprojectionSquaredNorm));
            rawResidual.template segment<2>(0) *= reprojectionWeight_ * robustWeight;
            rawResidual.template segment<2>(2) *= reprojectionWeight_ * robustWeight;
            rawResidual(4) *= planeWeight_;
            rawJacPoseI.template block<2, 6>(0, 0) *= reprojectionWeight_ * robustWeight;
            rawJacPoseJ.template block<2, 6>(2, 0) *= reprojectionWeight_ * robustWeight;
            rawJacPoint.template block<2, 3>(0, 0) *= reprojectionWeight_ * robustWeight;
            rawJacPoint.template block<2, 3>(2, 0) *= reprojectionWeight_ * robustWeight;
            rawJacPoint.row(4) *= planeWeight_;

            Eigen::HouseholderQR<Eigen::Matrix<double, 5, 3>> qr(rawJacPoint);
            const Eigen::Matrix<double, 3, 3> r = qr.matrixQR().template topRows<3>().template triangularView<Eigen::Upper>();
            const double rankThreshold = 1e-10 * std::max(1.0, rawJacPoint.norm());
            for (int i = 0; i < 3; ++i)
            {
                if (std::abs(r(i, i)) <= rankThreshold)
                {
                    return false;
                }
            }

            Eigen::Matrix<double, 5, 5> q = qr.householderQ();
            const Eigen::Matrix<double, 5, 2> nullspace = q.template rightCols<2>();
            residual = nullspace.transpose() * rawResidual;
            jacPoseI = nullspace.transpose() * rawJacPoseI;
            jacPoseJ = nullspace.transpose() * rawJacPoseJ;

            return residual.allFinite() && jacPoseI.allFinite() && jacPoseJ.allFinite();
        }

        DepthMatch match_;
        const std::vector<Eigen::Vector3f> *faceCenters_ = nullptr;
        const std::vector<Eigen::Vector3f> *faceNormals_ = nullptr;
        double reprojectionWeight_ = 1.0;
        double planeWeight_ = 1.0;
        double robustScaleSquared_ = 1.0;
    };
}

#endif // OPTIMIZE_KEY_SYMFACTOR_H
