#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptVarFisheyeCamera8Func
    {
    public:
        OptVarFisheyeCamera8Func() {}
        ~OptVarFisheyeCamera8Func() {}

        static bool update(double *_data, double *_detX)
        {
            double tmp0 = _data[0] + _detX[0];
            double tmp1 = _data[1] + _detX[1];
            double tmp2 = _data[2] + _detX[2];
            double tmp3 = _data[3] + _detX[3];
            double tmp4 = _data[4] + _detX[4];
            double tmp5 = _data[5] + _detX[5];
            double tmp6 = _data[6] + _detX[6];
            double tmp7 = _data[7] + _detX[7];
            _data[0] = tmp0;
            _data[1] = tmp1;
            _data[2] = tmp2;
            _data[3] = tmp3;
            _data[4] = tmp4;
            _data[5] = tmp5;
            _data[6] = tmp6;
            _data[7] = tmp7;
            return true;
        }
    };
}
