#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptFactorFrameCameraReprojectFunc
    {
    public:
        OptFactorFrameCameraReprojectFunc() {}
        ~OptFactorFrameCameraReprojectFunc() {}

        static void calErrAndJac(
            const double *framePoseData,
        const double *cameraToFrameData,
        const double *pointData,
        double *err,
        double *jacFramePose,
        double *jacPoint,
        const double &uObs,
        const double &vObs,
        const double &fxObs,
        const double &fyObs,
        const double &cxObs,
        const double &cyObs)
        {
        const double tmp0 = cameraToFrameData[0]*framePoseData[0] + cameraToFrameData[1]*framePoseData[3] + cameraToFrameData[2]*framePoseData[6];
        const double tmp1 = cameraToFrameData[10]*framePoseData[3] + cameraToFrameData[11]*framePoseData[6] + cameraToFrameData[9]*framePoseData[0] + framePoseData[9];
        const double tmp2 = pointData[0] - tmp1;
        const double tmp3 = cameraToFrameData[0]*framePoseData[1] + cameraToFrameData[1]*framePoseData[4] + cameraToFrameData[2]*framePoseData[7];
        const double tmp4 = cameraToFrameData[10]*framePoseData[4] + cameraToFrameData[11]*framePoseData[7] + cameraToFrameData[9]*framePoseData[1] + framePoseData[10];
        const double tmp5 = pointData[1] - tmp4;
        const double tmp6 = cameraToFrameData[0]*framePoseData[2] + cameraToFrameData[1]*framePoseData[5] + cameraToFrameData[2]*framePoseData[8];
        const double tmp7 = cameraToFrameData[10]*framePoseData[5] + cameraToFrameData[11]*framePoseData[8] + cameraToFrameData[9]*framePoseData[2] + framePoseData[11];
        const double tmp8 = pointData[2] - tmp7;
        const double tmp9 = tmp0*tmp2 + tmp3*tmp5 + tmp6*tmp8;
        const double tmp10 = cameraToFrameData[6]*framePoseData[0] + cameraToFrameData[7]*framePoseData[3] + cameraToFrameData[8]*framePoseData[6];
        const double tmp11 = cameraToFrameData[6]*framePoseData[1] + cameraToFrameData[7]*framePoseData[4] + cameraToFrameData[8]*framePoseData[7];
        const double tmp12 = cameraToFrameData[6]*framePoseData[2] + cameraToFrameData[7]*framePoseData[5] + cameraToFrameData[8]*framePoseData[8];
        const double tmp13 = tmp10*tmp2 + tmp11*tmp5 + tmp12*tmp8;
        const double tmp14 = 1.0/tmp13;
        const double tmp15 = fxObs*tmp14;
        const double tmp16 = cameraToFrameData[3]*framePoseData[0] + cameraToFrameData[4]*framePoseData[3] + cameraToFrameData[5]*framePoseData[6];
        const double tmp17 = cameraToFrameData[3]*framePoseData[1] + cameraToFrameData[4]*framePoseData[4] + cameraToFrameData[5]*framePoseData[7];
        const double tmp18 = cameraToFrameData[3]*framePoseData[2] + cameraToFrameData[4]*framePoseData[5] + cameraToFrameData[5]*framePoseData[8];
        const double tmp19 = tmp16*tmp2 + tmp17*tmp5 + tmp18*tmp8;
        const double tmp20 = fyObs*tmp14;
        const double tmp21 = -tmp1;
        const double tmp22 = -tmp3;
        const double tmp23 = pow(tmp13, -2);
        const double tmp24 = -tmp10;
        const double tmp25 = -tmp11;
        const double tmp26 = tmp23*(-tmp10*tmp5 - tmp11*tmp21 - tmp2*tmp25 + tmp24*tmp4);
        const double tmp27 = fxObs*tmp9;
        const double tmp28 = -tmp7;
        const double tmp29 = -tmp0;
        const double tmp30 = -tmp1*tmp12 - tmp10*tmp28 + tmp10*tmp8 - tmp12*tmp2;
        const double tmp31 = tmp23*tmp27;
        const double tmp32 = -tmp4;
        const double tmp33 = -tmp6;
        const double tmp34 = -tmp12;
        const double tmp35 = -tmp11*tmp8 - tmp12*tmp32 + tmp25*tmp7 - tmp34*tmp5;
        const double tmp36 = -tmp17;
        const double tmp37 = fyObs*tmp19;
        const double tmp38 = -tmp16;
        const double tmp39 = tmp23*tmp37;
        const double tmp40 = -tmp18;
        err[0] = cxObs + tmp15*tmp9 - uObs;
        err[1] = cyObs + tmp19*tmp20 - vObs;
        jacFramePose[0] = tmp15*(tmp0*tmp4 + tmp0*tmp5 + tmp2*tmp22 + tmp21*tmp3) + tmp26*tmp27;
        jacFramePose[1] = tmp15*(tmp0*tmp28 + tmp1*tmp6 + tmp2*tmp6 + tmp29*tmp8) + tmp30*tmp31;
        jacFramePose[2] = tmp15*(tmp3*tmp7 + tmp3*tmp8 + tmp32*tmp6 + tmp33*tmp5) + tmp31*tmp35;
        jacFramePose[3] = tmp10*tmp31 + tmp15*tmp29;
        jacFramePose[4] = tmp11*tmp31 + tmp15*tmp22;
        jacFramePose[5] = tmp12*tmp31 + tmp15*tmp33;
        jacPoint[0] = tmp0*tmp15 + tmp24*tmp31;
        jacPoint[1] = tmp15*tmp3 + tmp25*tmp31;
        jacPoint[2] = tmp15*tmp6 + tmp31*tmp34;
        jacFramePose[6] = tmp20*(tmp16*tmp4 + tmp16*tmp5 + tmp17*tmp21 + tmp2*tmp36) + tmp26*tmp37;
        jacFramePose[7] = tmp20*(tmp1*tmp18 + tmp16*tmp28 + tmp18*tmp2 + tmp38*tmp8) + tmp30*tmp39;
        jacFramePose[8] = tmp20*(tmp17*tmp7 + tmp17*tmp8 + tmp18*tmp32 + tmp40*tmp5) + tmp35*tmp39;
        jacFramePose[9] = tmp10*tmp39 + tmp20*tmp38;
        jacFramePose[10] = tmp11*tmp39 + tmp20*tmp36;
        jacFramePose[11] = tmp12*tmp39 + tmp20*tmp40;
        jacPoint[3] = tmp16*tmp20 + tmp24*tmp39;
        jacPoint[4] = tmp17*tmp20 + tmp25*tmp39;
        jacPoint[5] = tmp18*tmp20 + tmp34*tmp39;
        }
    };
}
