#pragma once

#include "ImageCommon/dataTex.h"
#include "optimizerImp/Variable/SymVariable.h"

#include <Eigen/Dense>

namespace SLAM_LYJ_Tex::optimizer_imp
{
	inline Eigen::Matrix3d projectToSO3(const Eigen::Matrix3d& rotation)
	{
		Eigen::JacobiSVD<Eigen::Matrix3d> svd(rotation, Eigen::ComputeFullU | Eigen::ComputeFullV);
		Eigen::Matrix3d u = svd.matrixU();
		Eigen::Matrix3d projected = u * svd.matrixV().transpose();
		if (projected.determinant() < 0.0)
		{
			u.col(2) *= -1.0;
			projected = u * svd.matrixV().transpose();
		}
		return projected;
	}

	inline void setPoseVarData(
		OPTIMIZE_KEY_LYJ::OptVarSymPoseEuler6& variable,
		const COMMON_LYJ::Pose3D& Tcw,
		const Eigen::Vector3d& rotationCenter = Eigen::Vector3d::Zero())
	{
		Eigen::Matrix<double, 3, 4> Twc;
		Tcw.inversed().getMatrix34d(Twc);
		variable.setData(Twc.data());
		// A missing 3D center (for example, 2D reprojection) means the origin.
		variable.setRotationCenter(
			rotationCenter.allFinite() ? rotationCenter : Eigen::Vector3d::Zero());
	}

	inline COMMON_LYJ::Pose3D poseTcwFromOptimizerTwc(
		const Eigen::Matrix<double, 3, 4>& Twc)
	{
		const Eigen::Matrix3d Rwc = projectToSO3(Twc.block<3, 3>(0, 0));
		const Eigen::Vector3d twc = Twc.block<3, 1>(0, 3);
		const Eigen::Matrix3d Rcw = Rwc.transpose();
		return COMMON_LYJ::Pose3D(Rcw, -Rcw * twc);
	}
}
