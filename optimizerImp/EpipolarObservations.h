#pragma once

#include "ImageCommon/dataTex.h"
#include "optimizerImp/Factor/EpipolarRayFactor.h"

namespace SLAM_LYJ_Tex::optimizer_imp
{
    using RayPair = OPTIMIZE_KEY_LYJ::OptFactorSymEpipolarRay::RayPair;
    std::vector<RayPair> epipolarRays(const MatchDataTex& match,
                                       const FrameDataTex& first,
                                       const FrameDataTex& second);
}
