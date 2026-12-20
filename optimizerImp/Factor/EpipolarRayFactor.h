#pragma once

#include "keydrive/Factor/FactorAbr.h"
#include "optimizerImp/Variable/SymVariable.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace OPTIMIZE_KEY_LYJ
{
    class OptFactorSymEpipolarRay final : public OptFactorAbr
    {
    public:
        using RayPair = std::pair<Eigen::Vector3d, Eigen::Vector3d>;

        OptFactorSymEpipolarRay(size_t poseIIdx,
                                size_t poseJIdx,
                                double weight = 1.0,
                                double robustScale = 1.0)
            : OptFactorAbr(poseIIdx, poseJIdx),
              weight_(weight),
              robustScale_(std::max(1e-12, robustScale)) {}

        // The default mode exactly reweights Huber outliers at each linearization.
        void setMatches(std::vector<RayPair> rayPairs, bool useIrls = false);
        void updateIrlsWeights(const std::vector<OptVarAbr *> &variables, double cutoff);
        int matchCount() const { return matchCount_; }
        int activeCount() const { return activeCount_; }

        cb genCB() const override { return &cal_hessians<OptFactorSymEpipolarRay>; }
        int cal_hessian(const std::vector<OptVarAbr *> &variables, OptFactorMatrix &mat) const;

    private:
        using Matrix9 = Eigen::Matrix<double, 9, 9>;
        Matrix9 normal_ = Matrix9::Zero();
        std::vector<RayPair> rayPairs_;
        int matchCount_ = 0;
        int activeCount_ = 0;
        bool useIrls_ = false;
        double weight_ = 1.0;
        double robustScale_ = 1.0;
    };
}
