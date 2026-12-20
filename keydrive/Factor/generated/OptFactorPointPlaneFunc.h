#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptFactorPointPlaneFunc
    {
    public:
        OptFactorPointPlaneFunc() {}
        ~OptFactorPointPlaneFunc() {}

        static void calErrAndJac(
            const double *pointData,
        double *err,
        double *jacPoint,
        const double &plane0,
        const double &plane1,
        const double &plane2,
        const double &plane3)
        {
        err[0] = plane0*pointData[0] + plane1*pointData[1] + plane2*pointData[2] + plane3;
        jacPoint[0 * 3 + 0] = plane0;
        jacPoint[0 * 3 + 1] = plane1;
        jacPoint[0 * 3 + 2] = plane2;
        }
    };
}
