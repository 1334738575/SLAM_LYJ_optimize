#ifndef OPTIMIZE_KEY_FACTORABR_H
#define OPTIMIZE_KEY_FACTORABR_H

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <functional>
#include <typeinfo>
#include <utility>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Sparse>
#include "keydrive/Variable/VariableAbr.h"
#include "common/ThreadPool.h"

namespace OPTIMIZE_KEY_LYJ
{
    struct OptFactorMatrix;

    // Current optimization iteration, maintained by OptimizerAbr::run so
    // factors can apply iteration-dependent policies (e.g. no robust
    // distance penalty during the first few iterations).
    inline int gCurrentOptimizationIteration = 0;
    inline int currentOptimizationIteration() { return gCurrentOptimizationIteration; }

    class OptFactorAbr
    {
    public:
        typedef std::function<int(const std::vector<OptFactorAbr *> &_factors,
                                  const std::vector<OptVarAbr *> &_variables,
                                  std::vector<OptFactorMatrix> &_mats,
                                  COMMON_LYJ::ThreadPool *_threadPool)>
            cb;
        OptFactorAbr() : info_(&typeid(OptFactorAbr)) {}
        explicit OptFactorAbr(std::vector<size_t> _variableInds)
            : info_(&typeid(OptFactorAbr))
        {
            setVariableInds(std::move(_variableInds));
        }
        template <typename... TInds>
        explicit OptFactorAbr(TInds... _variableInds)
            : info_(&typeid(OptFactorAbr))
        {
            setVariableInds({static_cast<size_t>(_variableInds)...});
        }

        virtual ~OptFactorAbr() {}

        const std::type_info *getType() const { return &typeid(*this); }
        bool isValidType() const { return true; }

        virtual cb genCB() const = 0;

        const std::vector<size_t> &variableInds() const { return variableInds_; }
        const std::vector<size_t> &orderedVariableInds() const
        {
            return orderedVariableInds_.empty() ? variableInds_ : orderedVariableInds_;
        }
        const std::vector<uint32_t> &variableOrder() const { return variableOrder_; }

        void setVariableInds(std::vector<size_t> variableInds)
        {
            variableInds_ = std::move(variableInds);
            const size_t variableCount = variableInds_.size();
            variableOrder_.resize(variableCount);
            // Pose-point factors usually arrive in variable order. Keep just one index list.
            if (std::is_sorted(variableInds_.begin(), variableInds_.end()))
            {
                orderedVariableInds_.clear();
                for (size_t i = 0; i < variableCount; ++i)
                    variableOrder_[i] = static_cast<uint32_t>(i);
                return;
            }

            // Use the destination as the permutation workspace before materializing the indices.
            orderedVariableInds_.resize(variableCount);
            for (size_t i = 0; i < variableCount; ++i)
                orderedVariableInds_[i] = i;
            std::sort(orderedVariableInds_.begin(), orderedVariableInds_.end(),
                      [&](size_t lhs, size_t rhs) { return variableInds_[lhs] < variableInds_[rhs]; });
            for (size_t i = 0; i < variableCount; ++i)
            {
                const size_t originalIndex = orderedVariableInds_[i];
                orderedVariableInds_[i] = variableInds_[originalIndex];
                variableOrder_[originalIndex] = static_cast<uint32_t>(i);
            }
        }

    protected:
        const std::type_info *info_;
        std::vector<size_t> variableInds_;
        std::vector<size_t> orderedVariableInds_;
        std::vector<uint32_t> variableOrder_;
    };

    struct OptFactorMatrix
    {
        std::vector<Eigen::MatrixXd> hessians_;
        std::vector<size_t> locs_;
        std::vector<Eigen::VectorXd> jtes_;
        double error_ = 0.0;

        static inline size_t hessianBlockCount(size_t blockCount)
        {
            return blockCount * (blockCount + 1) / 2;
        }

        static inline size_t upperBlockIndex(size_t row, size_t col, size_t blockCount)
        {
            if (row > col)
                std::swap(row, col);
            return row * blockCount - (row * (row - 1)) / 2 + (col - row);
        }

        inline const Eigen::MatrixXd &upperBlock(size_t row, size_t col) const
        {
            return hessians_[upperBlockIndex(row, col, locs_.size())];
        }

        inline Eigen::MatrixXd &hessianRef(size_t row, size_t col)
        {
            return hessians_[upperBlockIndex(row, col, locs_.size())];
        }

        inline Eigen::VectorXd &jteRef(size_t variableOrder)
        {
            return jtes_[variableOrder];
        }

        inline Eigen::MatrixXd &hessianRef(const OptFactorAbr &factor, size_t row, size_t col)
        {
            return hessianRef(factor.variableOrder()[row], factor.variableOrder()[col]);
        }

        inline Eigen::VectorXd &jteRef(const OptFactorAbr &factor, size_t index)
        {
            return jteRef(factor.variableOrder()[index]);
        }

        inline bool needsTranspose(const OptFactorAbr &factor, size_t row, size_t col) const
        {
            return factor.variableOrder()[row] > factor.variableOrder()[col];
        }

        void prepare(const std::vector<size_t> &locs)
        {
            const size_t blockCount = locs.size();
            locs_.resize(blockCount);
            hessians_.resize(hessianBlockCount(blockCount));
            jtes_.resize(blockCount);
            for (size_t i = 0; i < blockCount; ++i)
                locs_[i] = locs[i];
        }

        void prepare(const OptFactorAbr &factor)
        {
            prepare(factor.orderedVariableInds());
        }
    };

    inline int fillIdentityZeroNormalEquation(const OptFactorAbr &factor,
                                              const std::vector<OptVarAbr *> &variables,
                                              OptFactorMatrix &mat)
    {
        mat.prepare(factor);
        const size_t blockCount = mat.locs_.size();
        for (size_t i = 0; i < blockCount; ++i)
        {
            const size_t varIdx = mat.locs_[i];
            const int dim = varIdx < variables.size() && variables[varIdx] != nullptr
                                ? variables[varIdx]->tangentDim_
                                : 0;
            mat.jteRef(i).setZero(dim);
        }

        for (size_t row = 0; row < blockCount; ++row)
        {
            const Eigen::Index rows = mat.jteRef(row).size();
            for (size_t col = row; col < blockCount; ++col)
            {
                if (row == col)
                    mat.hessianRef(row, col).setIdentity(rows, rows);
                else
                    mat.hessianRef(row, col).setZero(rows, mat.jteRef(col).size());
            }
        }
        mat.error_ = 0.0;
        return 0;
    }

    template <typename T>
    int cal_hessians(const std::vector<OptFactorAbr *> &_factors,
                     const std::vector<OptVarAbr *> &_variables,
                     std::vector<OptFactorMatrix> &_mats,
                     COMMON_LYJ::ThreadPool *_threadPool)
    {
        _mats.resize(_factors.size());
        const uint64_t factorCount = static_cast<uint64_t>(_factors.size());
        if (!_threadPool)
        {
            for (uint64_t i = 0; i < factorCount; ++i)
            {
                const int curRet = static_cast<const T *>(_factors[i])->cal_hessian(_variables, _mats[i]);
                if (curRet != 0)
                    return curRet;
            }
            return 0;
        }

        std::vector<int> rets(static_cast<size_t>(_threadPool->currentThreadNum()), 0);
        _threadPool->processWithId(
            [&](uint64_t begin, uint64_t end, uint32_t threadId)
            {
                int &ret = rets[static_cast<size_t>(threadId)];
                for (uint64_t i = begin; i < end; ++i)
                {
                    if (ret != 0)
                        continue;
                    ret = static_cast<const T *>(_factors[i])->cal_hessian(_variables, _mats[i]);
                }
            },
            0, factorCount);
        for (int ret : rets)
        {
            if (ret != 0)
                return ret;
        };
        return 0;
    }

    template <typename T>
    int init_factor_caches(const std::vector<OptFactorAbr *> &_factors,
                           const std::vector<OptVarAbr *> &_variables,
                           COMMON_LYJ::ThreadPool *_threadPool)
    {
        const uint64_t factorCount = static_cast<uint64_t>(_factors.size());
        if (!_threadPool)
        {
            for (uint64_t i = 0; i < factorCount; ++i)
            {
                if (!static_cast<const T *>(_factors[i])->initCache(_variables))
                    return -1;
            }
            return 0;
        }

        std::vector<int> rets(static_cast<size_t>(_threadPool->currentThreadNum()), 0);
        _threadPool->processWithId(
            [&](uint64_t begin, uint64_t end, uint32_t threadId)
            {
                int &ret = rets[static_cast<size_t>(threadId)];
                for (uint64_t i = begin; i < end; ++i)
                {
                    if (ret != 0)
                        continue;
                    ret = static_cast<const T *>(_factors[i])->initCache(_variables) ? 0 : -1;
                }
            },
            0, factorCount);
        for (int ret : rets)
        {
            if (ret != 0)
                return ret;
        };
        return 0;
    }

    template <typename T>
    int update_factor_caches(const std::vector<OptFactorAbr *> &_factors,
                             const std::vector<OptVarAbr *> &_variables,
                             COMMON_LYJ::ThreadPool *_threadPool)
    {
        const uint64_t factorCount = static_cast<uint64_t>(_factors.size());
        if (!_threadPool)
        {
            for (uint64_t i = 0; i < factorCount; ++i)
            {
                if (!static_cast<const T *>(_factors[i])->updateCache(_variables))
                    return -1;
            }
            return 0;
        }

        std::vector<int> rets(static_cast<size_t>(_threadPool->currentThreadNum()), 0);
        _threadPool->processWithId(
            [&](uint64_t begin, uint64_t end, uint32_t threadId)
            {
                int &ret = rets[static_cast<size_t>(threadId)];
                for (uint64_t i = begin; i < end; ++i)
                {
                    if (ret != 0)
                        continue;
                    ret = static_cast<const T *>(_factors[i])->updateCache(_variables) ? 0 : -1;
                }
            },
            0, factorCount);
        for (int ret : rets)
        {
            if (ret != 0)
                return ret;
        };
        return 0;
    }
}

#endif // OPTIMIZE_KEY_FACTORABR_H
