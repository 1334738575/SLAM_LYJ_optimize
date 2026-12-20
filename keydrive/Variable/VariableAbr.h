#ifndef OPTIMIZE_KEY_VARIABLEABR_H
#define OPTIMIZE_KEY_VARIABLEABR_H

namespace OPTIMIZE_KEY_LYJ
{
    class OptVarAbr
    {
    public:
        explicit OptVarAbr(const int _tangentDim = 0) : tangentDim_(_tangentDim) {}
        virtual ~OptVarAbr() {}

        virtual bool update(double *_det) = 0;

    public:
        bool fixed_ = false;
        bool isKey_ = false;
        int tangentDim_ = 0;
    };
}

#endif // OPTIMIZE_KEY_VARIABLEABR_H
