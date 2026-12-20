#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptVarPose3DFunc
    {
    public:
        OptVarPose3DFunc() {}
        ~OptVarPose3DFunc() {}

        static bool update(double *_data, double *_detX)
        {
            double tmp0 = _data[0]*cos(_detX[0])*cos(_detX[1]) + _data[1]*(-sin(_detX[0])*cos(_detX[2]) + sin(_detX[1])*sin(_detX[2])*cos(_detX[0])) + _data[2]*(sin(_detX[0])*sin(_detX[2]) + sin(_detX[1])*cos(_detX[0])*cos(_detX[2]));
            double tmp1 = _data[3]*cos(_detX[0])*cos(_detX[1]) + _data[4]*(-sin(_detX[0])*cos(_detX[2]) + sin(_detX[1])*sin(_detX[2])*cos(_detX[0])) + _data[5]*(sin(_detX[0])*sin(_detX[2]) + sin(_detX[1])*cos(_detX[0])*cos(_detX[2]));
            double tmp2 = _data[6]*cos(_detX[0])*cos(_detX[1]) + _data[7]*(-sin(_detX[0])*cos(_detX[2]) + sin(_detX[1])*sin(_detX[2])*cos(_detX[0])) + _data[8]*(sin(_detX[0])*sin(_detX[2]) + sin(_detX[1])*cos(_detX[0])*cos(_detX[2]));
            double tmp3 = _data[0]*sin(_detX[0])*cos(_detX[1]) + _data[1]*(sin(_detX[0])*sin(_detX[1])*sin(_detX[2]) + cos(_detX[0])*cos(_detX[2])) + _data[2]*(sin(_detX[0])*sin(_detX[1])*cos(_detX[2]) - sin(_detX[2])*cos(_detX[0]));
            double tmp4 = _data[3]*sin(_detX[0])*cos(_detX[1]) + _data[4]*(sin(_detX[0])*sin(_detX[1])*sin(_detX[2]) + cos(_detX[0])*cos(_detX[2])) + _data[5]*(sin(_detX[0])*sin(_detX[1])*cos(_detX[2]) - sin(_detX[2])*cos(_detX[0]));
            double tmp5 = _data[6]*sin(_detX[0])*cos(_detX[1]) + _data[7]*(sin(_detX[0])*sin(_detX[1])*sin(_detX[2]) + cos(_detX[0])*cos(_detX[2])) + _data[8]*(sin(_detX[0])*sin(_detX[1])*cos(_detX[2]) - sin(_detX[2])*cos(_detX[0]));
            double tmp6 = -_data[0]*sin(_detX[1]) + _data[1]*sin(_detX[2])*cos(_detX[1]) + _data[2]*cos(_detX[1])*cos(_detX[2]);
            double tmp7 = -_data[3]*sin(_detX[1]) + _data[4]*sin(_detX[2])*cos(_detX[1]) + _data[5]*cos(_detX[1])*cos(_detX[2]);
            double tmp8 = -_data[6]*sin(_detX[1]) + _data[7]*sin(_detX[2])*cos(_detX[1]) + _data[8]*cos(_detX[1])*cos(_detX[2]);
            double tmp9 = _data[10]*(-sin(_detX[0])*cos(_detX[2]) + sin(_detX[1])*sin(_detX[2])*cos(_detX[0])) + _data[11]*(sin(_detX[0])*sin(_detX[2]) + sin(_detX[1])*cos(_detX[0])*cos(_detX[2])) + _data[9]*cos(_detX[0])*cos(_detX[1]) + _detX[3];
            double tmp10 = _data[10]*(sin(_detX[0])*sin(_detX[1])*sin(_detX[2]) + cos(_detX[0])*cos(_detX[2])) + _data[11]*(sin(_detX[0])*sin(_detX[1])*cos(_detX[2]) - sin(_detX[2])*cos(_detX[0])) + _data[9]*sin(_detX[0])*cos(_detX[1]) + _detX[4];
            double tmp11 = _data[10]*sin(_detX[2])*cos(_detX[1]) + _data[11]*cos(_detX[1])*cos(_detX[2]) - _data[9]*sin(_detX[1]) + _detX[5];
            _data[0] = tmp0;
            _data[3] = tmp1;
            _data[6] = tmp2;
            _data[1] = tmp3;
            _data[4] = tmp4;
            _data[7] = tmp5;
            _data[2] = tmp6;
            _data[5] = tmp7;
            _data[8] = tmp8;
            _data[9] = tmp9;
            _data[10] = tmp10;
            _data[11] = tmp11;
            return true;
        }
    };
}
