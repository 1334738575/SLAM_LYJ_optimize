#ifndef OPTIMIZE_KEY_SYMVARIABLE_H
#define OPTIMIZE_KEY_SYMVARIABLE_H

#include "keydrive/Variable/VariableAbr.h"
#include "keydrive/Variable/generated/OptVarFisheyeCamera8Func.h"
#include "keydrive/Variable/generated/OptVarLine3DFunc.h"
#include "keydrive/Variable/generated/OptVarPoint3DFunc.h"
#include "keydrive/Variable/generated/OptVarPose3DFunc.h"
#include "keydrive/Variable/generated/OptVarRotation3DFunc.h"
#include "keydrive/Variable/generated/OptVarTranslation3DFunc.h"

#include <Eigen/Core>
#include <Eigen/SVD>
#include <cmath>
#include <cstring>

namespace OPTIMIZE_KEY_LYJ
{
    class OptVarSymPoint3 final : public OptVarAbr
    {
    public:
        OptVarSymPoint3() : OptVarAbr(3) {}

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix<double, 3, 1> getEigen() const
        {
            return Eigen::Map<const Eigen::Matrix<double, 3, 1>>(data_);
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            return OptVarPoint3DFunc::update(data_, detX);
        }

    private:
        double data_[3] = {};
    };

    class OptVarSymPoseEuler6 final : public OptVarAbr
    {
    public:
        // Most pose factors only have image-space measurements and therefore
        // rotate around the world origin unless a 3D center is supplied.
        OptVarSymPoseEuler6()
            : OptVarAbr(6), rotationCenter_(Eigen::Vector3d::Zero()) {}

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix<double, 3, 4> getEigen() const
        {
            return Eigen::Map<const Eigen::Matrix<double, 3, 4>>(data_);
        }

        void setRotationCenter(const Eigen::Vector3d &center)
        {
            rotationCenter_ = center;
        }

        const Eigen::Vector3d &rotationCenter() const
        {
            return rotationCenter_;
        }

        Eigen::Matrix<double, 6, 6> centeredIncrementMap() const
        {
            Eigen::Matrix<double, 6, 6> map =
                Eigen::Matrix<double, 6, 6>::Identity();
            const double cx = rotationCenter_.x();
            const double cy = rotationCenter_.y();
            const double cz = rotationCenter_.z();

            // Euler increment order is Rz(r) * Ry(p) * Rx(w).
            map.block<3, 3>(3, 0) <<
                cy, -cz, 0.0,
                -cx, 0.0, cz,
                0.0, cx, -cy;
            return map;
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 6; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            if (!rotationCenter_.allFinite())
                return false;

            Eigen::Map<Eigen::Vector3d> translation(data_ + 9);
            translation -= rotationCenter_;
            const bool updated = OptVarPose3DFunc::update(data_, detX);
            translation += rotationCenter_;
            return updated;
        }

    private:
        double data_[12] = {};
        Eigen::Vector3d rotationCenter_ = Eigen::Vector3d::Zero();
    };

    class OptVarSymLine3 final : public OptVarAbr
    {
    public:
        OptVarSymLine3() : OptVarAbr(4)
        {
            Eigen::Map<Eigen::Matrix3d> U(data_);
            U.setIdentity();
        }

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix3d basis() const
        {
            return Eigen::Map<const Eigen::Matrix3d>(data_);
        }

        double distanceAngle() const { return data_[9]; }

        Eigen::Vector3d moment() const
        {
            return std::sin(data_[9]) * basis().col(0);
        }

        Eigen::Vector3d direction() const
        {
            return std::cos(data_[9]) * basis().col(1);
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 4; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            if (!OptVarLine3DFunc::update(data_, detX))
                return false;

            Eigen::Map<Eigen::Matrix3d> U(data_);
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(U, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d left = svd.matrixU();
            U = left * svd.matrixV().transpose();
            if (U.determinant() < 0.0)
            {
                left.col(2) *= -1.0;
                U = left * svd.matrixV().transpose();
            }
            return U.allFinite() && std::isfinite(data_[9]);
        }

    private:
        double data_[10] = {};
    };

    class OptVarSymRotation3 final : public OptVarAbr
    {
    public:
        OptVarSymRotation3() : OptVarAbr(3) {}

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix<double, 3, 3> getEigen() const
        {
            return Eigen::Map<const Eigen::Matrix<double, 3, 3>>(data_);
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            if (!OptVarRotation3DFunc::update(data_, detX))
                return false;

            Eigen::Map<Eigen::Matrix3d> R(data_);
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
            R = svd.matrixU() * svd.matrixV().transpose();
            if (R.determinant() < 0.0)
            {
                Eigen::Matrix3d U = svd.matrixU();
                U.col(2) *= -1.0;
                R = U * svd.matrixV().transpose();
            }
            return R.allFinite();
        }

    private:
        double data_[9] = {};
    };

    class OptVarSymTranslation3 final : public OptVarAbr
    {
    public:
        OptVarSymTranslation3() : OptVarAbr(3) {}

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix<double, 3, 1> getEigen() const
        {
            return Eigen::Map<const Eigen::Matrix<double, 3, 1>>(data_);
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            return OptVarTranslation3DFunc::update(data_, detX);
        }

    private:
        double data_[3] = {};
    };

    class OptVarSymFisheyeCamera8 final : public OptVarAbr
    {
    public:
        OptVarSymFisheyeCamera8() : OptVarAbr(8) {}

        void setData(const double *data) { std::memcpy(data_, data, sizeof(data_)); }
        double *getData() { return data_; }
        const double *getData() const { return data_; }

        Eigen::Matrix<double, 8, 1> getEigen() const
        {
            return Eigen::Map<const Eigen::Matrix<double, 8, 1>>(data_);
        }

        bool update(double *detX) override
        {
            for (int i = 0; i < 8; ++i)
                if (!std::isfinite(detX[i]))
                    return false;
            return OptVarFisheyeCamera8Func::update(data_, detX);
        }

    private:
        double data_[8] = {};
    };
}

#endif // OPTIMIZE_KEY_SYMVARIABLE_H
