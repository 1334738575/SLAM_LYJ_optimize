#pragma once

#include "optimizerImp/optimizerTex.h"

namespace SLAM_LYJ_Tex::optimizer_imp
{
    void initializeSpectralRotations(const std::vector<RelativePoseEdge>& edges,
                                     const std::vector<int>& component,
                                     const std::vector<int>& roots,
                                     std::vector<Eigen::Matrix3d>& rotations);
}
