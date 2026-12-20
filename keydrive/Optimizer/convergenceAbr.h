#ifndef OPTIMIZE_KEY_CONVERGENCEABR_H
#define OPTIMIZE_KEY_CONVERGENCEABR_H

#ifndef OPTIMIZE_KEY_LYJ_API
#define OPTIMIZE_KEY_LYJ_API
#endif

namespace OPTIMIZE_KEY_LYJ
{
    class OPTIMIZE_KEY_LYJ_API ConvergenceAbr
    {
    public:
        explicit ConvergenceAbr(int _maxIter = 30) : maxIter_(_maxIter) {}
        ConvergenceAbr(const ConvergenceAbr &) = delete;
        ConvergenceAbr &operator=(const ConvergenceAbr &) = delete;
        ConvergenceAbr(ConvergenceAbr &&) = delete;
        ConvergenceAbr &operator=(ConvergenceAbr &&) = delete;
        virtual ~ConvergenceAbr() = default;

        int maxIter() const { return maxIter_; }
        virtual void reset() = 0;
        virtual bool isFinish(int _iter, double _err) = 0;

    private:
        int maxIter_ = 30;
    };
}

#endif // OPTIMIZE_KEY_CONVERGENCEABR_H
