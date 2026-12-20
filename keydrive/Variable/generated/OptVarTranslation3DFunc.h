#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{
    class OptVarTranslation3DFunc
    {
    public:
        OptVarTranslation3DFunc() {}
        ~OptVarTranslation3DFunc() {}

        static bool update(double *_data, double *_detX)
        {
            double tmp0 = _data[0] + _detX[0];
            double tmp1 = _data[1] + _detX[1];
            double tmp2 = _data[2] + _detX[2];
            _data[0] = tmp0;
            _data[1] = tmp1;
            _data[2] = tmp2;
            return true;
        }
    };
}
