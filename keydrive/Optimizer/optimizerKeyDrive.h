#ifndef OPTIMIZE_KEY_LYJ_OPTIMIZER_H
#define OPTIMIZE_KEY_LYJ_OPTIMIZER_H

#include "optimizerAbr.h"
#include "solverAbr.h"
#include "keydrive/Variable/VariableAbr.h"
#include "keydrive/Factor/FactorAbr.h"
#include "common/ThreadPool.h"

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <cstdint>
#include <memory>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace OPTIMIZE_KEY_LYJ
{
    class OPTIMIZE_KEY_LYJ_API OptimizerKeyDrive : public OptimizerAbr
    {
    public:
        struct Option
        {
            DefaultConvergence::Option convergence;
            double normalDamping = 1e-3;
            bool verbose = false;
        };

        OptimizerKeyDrive(Option _option,
                          std::vector<OptVarAbr *> _variables,
                          std::vector<OptFactorAbr *> _factors,
                          std::unique_ptr<SolverAbr> _solver,
                          std::unique_ptr<ConvergenceAbr> _convergence = nullptr);
        OptimizerKeyDrive(const OptimizerKeyDrive &) = delete;
        OptimizerKeyDrive &operator=(const OptimizerKeyDrive &) = delete;
        OptimizerKeyDrive(OptimizerKeyDrive &&) = delete;
        OptimizerKeyDrive &operator=(OptimizerKeyDrive &&) = delete;
        ~OptimizerKeyDrive() override;

        bool init() override;
        bool generateAB(double &_err) override;
        bool solveDetX() override;
        bool updateX() override;
        bool isVerbose() const override { return option_.verbose; }

        struct MatrixBlock
        {
            int rowOffset = 0;
            int colOffset = 0;
            int rowDim = 0;
            int colDim = 0;
            Eigen::Index valueOffset = 0;

            Eigen::Map<Eigen::MatrixXd> value(Eigen::VectorXd &storage) const
            {
                return Eigen::Map<Eigen::MatrixXd>(storage.data() + valueOffset, rowDim, colDim);
            }
        };

        struct SparseNormalData
        {
            std::vector<MatrixBlock> blocks;
            std::unordered_map<uint64_t, int> slots;
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        };

        struct NormalSchurData
        {
            size_t varBegin = 0;
            int varCount = 0;
            int dim = 0;
            size_t keyBegin = 0;
            int keyCount = 0;
            int keyDim = 0;
            Eigen::Index rhsOffset = 0;
            Eigen::Index hnnOffset = 0;
            std::unique_ptr<SparseNormalData> sparse;
            bool solverReady = false;

            // The first column is J^T e, followed by the Hnk blocks in key order.
            Eigen::Map<Eigen::MatrixXd> rhs(Eigen::VectorXd &storage) const
            {
                return Eigen::Map<Eigen::MatrixXd>(storage.data() + rhsOffset, dim, 1 + keyDim);
            }

            Eigen::Map<Eigen::MatrixXd> denseHnn(Eigen::VectorXd &storage) const
            {
                return Eigen::Map<Eigen::MatrixXd>(storage.data() + hnnOffset, dim, dim);
            }
        };

    protected:
        struct KeyLink
        {
            size_t varIdx;
            int column;
            int dim;
        };

        struct SchurWorkspace
        {
            Eigen::VectorXd keyRhs;
            Eigen::VectorXd keyValues;
            Eigen::VectorXd solution;
            std::vector<Eigen::Triplet<double>> sparseTriplets;
            size_t products = 0;
            int maxKeys = 0;
        };

        Option option_;

        std::vector<int> varSlots_;
        std::vector<int> normalSlots_;
        std::vector<int> normalVarOffsets_;
        std::vector<int> normalVarLocalOrdinals_;
        std::vector<int> keyOrdinals_;
        int keyCount_ = 0;
        std::unordered_map<uint64_t, int> keyBlockSlots_;
        std::vector<MatrixBlock> keyBlocks_;
        Eigen::VectorXd keyValues_;
        std::vector<NormalSchurData> normalSchur_;
        std::vector<size_t> normalVarInds_;
        std::vector<KeyLink> keyLinks_;
        Eigen::VectorXd normalValues_;
        std::vector<SchurWorkspace> workspaces_;
        std::unordered_map<std::type_index, std::vector<OptFactorAbr *>> factorTypeSlots_;
        Eigen::SparseMatrix<double> A_;
        Eigen::VectorXd b_;
        Eigen::VectorXd detX_;
        std::vector<OptVarAbr *> variables_;
        std::vector<OptFactorAbr *> factors_;
        COMMON_LYJ::ThreadPool threadPool_;
        // Scratch buffers reused across generateAB calls to keep the
        // per-iteration allocation churn (and heap growth) low.
        std::vector<Eigen::Triplet<double>> triplets_;
        std::vector<OptFactorAbr *> factorBatch_;
        std::vector<OptFactorMatrix> factorBatchMats_;
    };
}

#endif // OPTIMIZE_KEY_LYJ_OPTIMIZER_H
