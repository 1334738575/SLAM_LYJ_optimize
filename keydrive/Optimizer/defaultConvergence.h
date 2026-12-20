#ifndef OPTIMIZE_KEY_DEFAULTCONVERGENCE_H
#define OPTIMIZE_KEY_DEFAULTCONVERGENCE_H

#include "convergenceAbr.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace OPTIMIZE_KEY_LYJ
{
    class OPTIMIZE_KEY_LYJ_API DefaultConvergence : public ConvergenceAbr
    {
    public:
        struct Option
        {
            int maxIter = 30;
            int minFinishIter = 1;
            double minErrTh = 0.0;
            double absErrDeltaTh = 1e-12;
            double relErrDeltaTh = 1e-6;
        };

        DefaultConvergence() = default;
        explicit DefaultConvergence(Option _option)
            : ConvergenceAbr(_option.maxIter), option_(_option)
        {
            option_.minFinishIter = std::max(0, option_.minFinishIter);
            option_.absErrDeltaTh = std::max(0.0, option_.absErrDeltaTh);
            option_.relErrDeltaTh = std::max(0.0, option_.relErrDeltaTh);
        }

        void reset() override
        {
            lastErr_ = 1e6;
            errIncCnt_ = 0;
            lastDown_ = true;
            vibration_ = 0;
        }

        bool isFinish(int _iter, double _err) override
        {
            if (!std::isfinite(_err))
                return true;

            const double detErr = static_cast<double>(std::abs(lastErr_ - _err));
            const double errScale = std::max(std::max(std::abs(lastErr_), std::abs(_err)), 1e-12);
            const double relDetErr = detErr / errScale;
            std::cout << "iter: " << _iter
                      << ", err: " << _err
                      << ", detErr: " << detErr
                      << ", relDetErr: " << relDetErr << std::endl;

            if (lastErr_ < _err)
            {
                if (lastDown_)
                    ++vibration_;
                else
                    vibration_ = 0;
                lastDown_ = false;
                ++errIncCnt_;
            }
            else
            {
                if (!lastDown_)
                    ++vibration_;
                else
                    vibration_ = 0;
                lastDown_ = true;
            }
            lastErr_ = _err;

            if (_iter < option_.minFinishIter)
                return false;

            const bool reachedMinError = option_.minErrTh > 0.0 && _err <= option_.minErrTh;
            const bool smallAbsoluteDelta = detErr <= option_.absErrDeltaTh;
            const bool smallRelativeDelta = relDetErr <= option_.relErrDeltaTh;
            return reachedMinError || smallAbsoluteDelta || smallRelativeDelta ||
                   errIncCnt_ > 2 || vibration_ > 2;
        }

    private:
        Option option_;
        double lastErr_ = 1e6;
        int errIncCnt_ = 0;
        bool lastDown_ = true;
        int vibration_ = 0;
    };
}

#endif // OPTIMIZE_KEY_DEFAULTCONVERGENCE_H
