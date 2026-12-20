#include "optimizerKeyDrive.h"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <typeindex>
#include <unordered_map>

namespace OPTIMIZE_KEY_LYJ
{
    namespace
    {
        constexpr int kFactorBatchSize = 32768;
        constexpr int kDenseNormalDimThreshold = 120;
        using Clock = std::chrono::steady_clock;
#if EIGEN_VERSION_AT_LEAST(3, 3, 0)
        using SparseStorageIndex = Eigen::SparseMatrix<double>::StorageIndex;
#else
        using SparseStorageIndex = int;
#endif

        inline double millisecondsSince(const Clock::time_point &start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        template <typename T>
        inline size_t vectorStorageBytes(const std::vector<T> &values)
        {
            return values.capacity() * sizeof(T);
        }

        inline size_t vectorStorageBytes(const Eigen::VectorXd &vector)
        {
            return static_cast<size_t>(vector.size()) * sizeof(double);
        }

        inline size_t sparseStorageBytes(const Eigen::SparseMatrix<double> &matrix)
        {
            return static_cast<size_t>(matrix.nonZeros()) *
                       (sizeof(double) + sizeof(SparseStorageIndex)) +
                   static_cast<size_t>(matrix.outerSize() + 1) *
                       sizeof(SparseStorageIndex);
        }

        inline double bytesToMiB(const size_t bytes)
        {
            return static_cast<double>(bytes) / (1024.0 * 1024.0);
        }

        Eigen::Index layoutBlocks(std::vector<OptimizerKeyDrive::MatrixBlock> &blocks)
        {
            Eigen::Index size = 0;
            for (auto &block : blocks)
            {
                block.valueOffset = size;
                size += static_cast<Eigen::Index>(block.rowDim) * block.colDim;
            }
            return size;
        }

        inline uint64_t makeBlockKey(uint32_t row, uint32_t col)
        {
            if (row > col)
                std::swap(row, col);
            return (static_cast<uint64_t>(row) << 32) | static_cast<uint64_t>(col);
        }

        size_t blockSlotMapStorageBytes(const std::unordered_map<uint64_t, int> &slots)
        {
            return slots.bucket_count() * sizeof(void *) +
                   slots.size() * (sizeof(std::pair<const uint64_t, int>) + sizeof(void *));
        }

        template <typename Derived>
        inline void appendTripletBlock(std::vector<Eigen::Triplet<double>> &triplets,
                                       int row,
                                       int col,
                                       const Eigen::MatrixBase<Derived> &block)
        {
            for (int r = 0; r < block.rows(); ++r)
                for (int c = 0; c < block.cols(); ++c)
                    if (block(r, c) != 0.0)
                        triplets.emplace_back(row + r, col + c, block(r, c));
        }

        inline int findMatrixBlockSlot(const std::unordered_map<uint64_t, int> &slots,
                                       const uint32_t rowIndex,
                                       const uint32_t colIndex)
        {
            const auto it = slots.find(makeBlockKey(rowIndex, colIndex));
            return it == slots.end() ? -1 : it->second;
        }

        int ensureMatrixBlock(std::vector<OptimizerKeyDrive::MatrixBlock> &blocks,
                              std::unordered_map<uint64_t, int> &slots,
                              const uint32_t rowIndex,
                              const uint32_t colIndex,
                              const int rowOffset,
                              const int colOffset,
                              const int rowDim,
                              const int colDim)
        {
            uint32_t storeRowIndex = rowIndex;
            uint32_t storeColIndex = colIndex;
            int storeRowOffset = rowOffset;
            int storeColOffset = colOffset;
            int storeRowDim = rowDim;
            int storeColDim = colDim;
            if (storeRowIndex > storeColIndex)
            {
                std::swap(storeRowIndex, storeColIndex);
                std::swap(storeRowOffset, storeColOffset);
                std::swap(storeRowDim, storeColDim);
            }

            const uint64_t key = makeBlockKey(storeRowIndex, storeColIndex);
            const auto existingSlot = slots.find(key);
            if (existingSlot != slots.end())
                return existingSlot->second;

            OptimizerKeyDrive::MatrixBlock block;
            block.rowOffset = storeRowOffset;
            block.colOffset = storeColOffset;
            block.rowDim = storeRowDim;
            block.colDim = storeColDim;
            const int slot = static_cast<int>(blocks.size());
            blocks.push_back(std::move(block));
            slots.emplace(key, slot);
            return slot;
        }

        class NormalUnionFind
        {
        public:
            explicit NormalUnionFind(size_t size) : parent_(size, -1) {}

            inline void add(size_t varIdx)
            {
                if (parent_[varIdx] < 0)
                    parent_[varIdx] = static_cast<int>(varIdx);
            }

            inline size_t find(size_t varIdx)
            {
                if (parent_[varIdx] < 0)
                    return varIdx;
                if (parent_[varIdx] == static_cast<int>(varIdx))
                    return varIdx;
                parent_[varIdx] = static_cast<int>(find(static_cast<size_t>(parent_[varIdx])));
                return static_cast<size_t>(parent_[varIdx]);
            }

            inline void unite(size_t lhs, size_t rhs)
            {
                add(lhs);
                add(rhs);
                const size_t rootL = find(lhs);
                const size_t rootR = find(rhs);
                if (rootL != rootR)
                    parent_[rootR] = static_cast<int>(rootL);
            }

        private:
            std::vector<int> parent_;
        };

        bool factorNormalSolver(OptimizerKeyDrive::NormalSchurData &normal,
                                Eigen::VectorXd &storage,
                                std::vector<Eigen::Triplet<double>> &triplets,
                                double damping)
        {
            if (!normal.sparse)
            {
                auto hnn = normal.denseHnn(storage);
                hnn.triangularView<Eigen::StrictlyLower>() = hnn.transpose();
                hnn.diagonal().array() += damping * (1.0 + hnn.diagonal().array().abs());
                // Keep L in the group's own storage for back substitution in updateX.
                Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(hnn);
                return llt.info() == Eigen::Success;
            }

            auto &sparse = *normal.sparse;
            triplets.clear();
            for (const auto &block : sparse.blocks)
            {
                const auto values = block.value(storage);
                appendTripletBlock(triplets, block.rowOffset, block.colOffset, values);
                if (block.rowOffset != block.colOffset)
                    appendTripletBlock(triplets, block.colOffset, block.rowOffset, values.transpose());
                else
                    for (int i = 0; i < block.rowDim; ++i)
                    {
                        const int row = block.rowOffset + i;
                        triplets.emplace_back(row, row, damping * (1.0 + std::abs(values(i, i))));
                    }
            }
            Eigen::SparseMatrix<double> hnn(normal.dim, normal.dim);
            hnn.setFromTriplets(triplets.begin(), triplets.end());
            sparse.solver.compute(hnn);
            return sparse.solver.info() == Eigen::Success;
        }

        template <typename Rhs, typename Solution>
        bool solveNormalSystem(const OptimizerKeyDrive::NormalSchurData &normal,
                               Eigen::VectorXd &storage,
                               const Rhs &rhs,
                               Solution &x)
        {
            if (!normal.solverReady)
                return false;
            if (normal.sparse)
            {
                x = normal.sparse->solver.solve(rhs);
                return normal.sparse->solver.info() == Eigen::Success && x.allFinite();
            }

            const auto hnn = normal.denseHnn(storage);
            x = rhs;
            hnn.triangularView<Eigen::Lower>().solveInPlace(x);
            hnn.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
            return x.allFinite();
        }

    }

    OptimizerKeyDrive::OptimizerKeyDrive(Option _option,
                                         std::vector<OptVarAbr *> _variables,
                                         std::vector<OptFactorAbr *> _factors,
                                         std::unique_ptr<SolverAbr> _solver,
                                         std::unique_ptr<ConvergenceAbr> _convergence)
        : OptimizerAbr(
              std::move(_solver),
              _convergence
                  ? std::move(_convergence)
                  : std::make_unique<DefaultConvergence>(_option.convergence)),
          option_(_option),
          variables_(std::move(_variables)),
          factors_(std::move(_factors)),
          threadPool_(0)
    {
    }

    OptimizerKeyDrive::~OptimizerKeyDrive()
    {
    }

    bool OptimizerKeyDrive::init()
    {
        const auto initStart = Clock::now();
        varSlots_.clear();
        normalSlots_.clear();
        normalSchur_.clear();
        factorTypeSlots_.clear();
        varSlots_.assign(variables_.size(), -1);
        normalSlots_.assign(variables_.size(), -1);
        normalVarOffsets_.assign(variables_.size(), -1);
        normalVarLocalOrdinals_.assign(variables_.size(), -1);
        keyOrdinals_.assign(variables_.size(), -1);
        keyCount_ = 0;
        keyBlockSlots_.clear();
        keyBlocks_.clear();

        std::vector<size_t> linkCounts(variables_.size(), 0);
        std::vector<char> observedNormalVars(variables_.size(), 0);
        NormalUnionFind normalGroups(variables_.size());

        const auto scanStart = Clock::now();
        for (OptFactorAbr *factor : factors_)
        {
            if (factor == nullptr)
                return false;
            factorTypeSlots_[std::type_index(*factor->getType())].push_back(factor);

            size_t firstNormalVarIdx = 0;
            bool hasFirstNormal = false;
            size_t activeKeys = 0;
            for (size_t varIdx : factor->orderedVariableInds())
            {
                OptVarAbr *var = variables_[varIdx];
                if (var->fixed_)
                    continue;
                if (var->isKey_)
                {
                    ++activeKeys;
                    continue;
                }
                observedNormalVars[varIdx] = 1;
                normalGroups.add(varIdx);
                if (!hasFirstNormal)
                {
                    firstNormalVarIdx = varIdx;
                    hasFirstNormal = true;
                }
                else
                {
                    normalGroups.unite(firstNormalVarIdx, varIdx);
                }
            }
            // All active normal variables in a factor belong to the same group.
            if (hasFirstNormal)
                linkCounts[firstNormalVarIdx] += activeKeys;
        }
        const double scanMs = millisecondsSince(scanStart);

        const auto partitionStart = Clock::now();
        std::vector<int> groupSlots(variables_.size(), -1);
        int cols = 0;
        for (size_t varIdx = 0; varIdx < variables_.size(); ++varIdx)
        {
            OptVarAbr *var = variables_[varIdx];
            if (!var->isKey_)
            {
                if (var->fixed_ || !observedNormalVars[varIdx])
                    continue;
                const size_t root = normalGroups.find(varIdx);
                int normalSlot = -1;
                if (groupSlots[root] < 0)
                {
                    normalSlot = static_cast<int>(normalSchur_.size());
                    groupSlots[root] = normalSlot;
                    normalSchur_.emplace_back();
                }
                else
                {
                    normalSlot = groupSlots[root];
                }
                normalSlots_[varIdx] = normalSlot;
                NormalSchurData &data = normalSchur_[normalSlot];
                normalVarOffsets_[varIdx] = data.dim;
                normalVarLocalOrdinals_[varIdx] = data.varCount++;
                data.keyCount += static_cast<int>(linkCounts[varIdx]);
                data.dim += var->tangentDim_;
                continue;
            }
            if (var->fixed_)
            {
                varSlots_[varIdx] = -1;
                continue;
            }
            varSlots_[varIdx] = cols;
            keyOrdinals_[varIdx] = keyCount_++;
            cols += var->tangentDim_;
        }
        const double partitionMs = millisecondsSince(partitionStart);

        const auto rowInitStart = Clock::now();
        size_t varCountTotal = 0;
        size_t linkCountTotal = 0;
        for (NormalSchurData &normal : normalSchur_)
        {
            normal.varBegin = varCountTotal;
            varCountTotal += normal.varCount;
            normal.keyBegin = linkCountTotal;
            linkCountTotal += normal.keyCount;
            normal.keyCount = 0;
            if (normal.dim > kDenseNormalDimThreshold)
                normal.sparse = std::make_unique<SparseNormalData>();
        }
        normalVarInds_.resize(varCountTotal);
        for (size_t varIdx = 0; varIdx < variables_.size(); ++varIdx)
        {
            const int group = normalSlots_[varIdx];
            if (group >= 0)
                normalVarInds_[normalSchur_[group].varBegin + normalVarLocalOrdinals_[varIdx]] = varIdx;
        }
        keyLinks_.resize(linkCountTotal);
        const double rowInitMs = millisecondsSince(rowInitStart);

        auto ensureKeyBlock = [&](const size_t rowVarIdx, const size_t colVarIdx)
        {
            const int rowOrdinal = keyOrdinals_[rowVarIdx];
            const int colOrdinal = keyOrdinals_[colVarIdx];
            if (rowOrdinal < 0 || colOrdinal < 0)
                return;
            const int rowSlot = varSlots_[rowVarIdx];
            const int colSlot = varSlots_[colVarIdx];
            ensureMatrixBlock(keyBlocks_, keyBlockSlots_,
                              static_cast<uint32_t>(rowOrdinal), static_cast<uint32_t>(colOrdinal),
                              rowSlot, colSlot,
                              variables_[rowVarIdx]->tangentDim_,
                              variables_[colVarIdx]->tangentDim_);
        };

        auto ensureNormalBlock = [&](const size_t rowVarIdx, const size_t colVarIdx)
        {
            const int normalSlot = normalSlots_[rowVarIdx];
            if (normalSlot < 0 || normalSlot != normalSlots_[colVarIdx])
                return;
            NormalSchurData &normal = normalSchur_[normalSlot];
            if (!normal.sparse)
                return;
            const int rowOrdinal = normalVarLocalOrdinals_[rowVarIdx];
            const int colOrdinal = normalVarLocalOrdinals_[colVarIdx];
            ensureMatrixBlock(normal.sparse->blocks, normal.sparse->slots,
                              static_cast<uint32_t>(rowOrdinal), static_cast<uint32_t>(colOrdinal),
                              normalVarOffsets_[rowVarIdx], normalVarOffsets_[colVarIdx],
                              variables_[rowVarIdx]->tangentDim_,
                              variables_[colVarIdx]->tangentDim_);
        };

        const auto factorStructureStart = Clock::now();
        for (const auto &typeGroup : factorTypeSlots_)
        {
            for (OptFactorAbr *factor : typeGroup.second)
            {
                const auto &indices = factor->orderedVariableInds();
                int group = -1;
                for (size_t r = 0; r < indices.size(); ++r)
                {
                    const size_t row = indices[r];
                    if (normalSlots_[row] >= 0)
                        group = normalSlots_[row];
                    for (size_t c = r; c < indices.size(); ++c)
                    {
                        const size_t col = indices[c];
                        if (keyOrdinals_[row] >= 0 && keyOrdinals_[col] >= 0)
                            ensureKeyBlock(row, col);
                        else if (normalSlots_[row] >= 0 && normalSlots_[col] >= 0)
                            ensureNormalBlock(row, col);
                    }
                }
                if (group < 0)
                    continue;
                NormalSchurData &normal = normalSchur_[group];
                for (size_t idx : indices)
                    if (keyOrdinals_[idx] >= 0)
                        keyLinks_[normal.keyBegin + normal.keyCount++] = {idx, 0, variables_[idx]->tangentDim_};
            }
        }
        const double factorStructureMs = millisecondsSince(factorStructureStart);

        const auto schurKeyStructureStart = Clock::now();
        Eigen::Index normalSize = 0;
        size_t uniqueLinks = 0;
        for (NormalSchurData &normal : normalSchur_)
        {
            // Compact repeated observations in place. Key ordinals follow variable order.
            const auto first = keyLinks_.begin() + normal.keyBegin;
            const auto last = first + normal.keyCount;
            std::sort(first, last, [](const KeyLink &a, const KeyLink &b) { return a.varIdx < b.varIdx; });
            normal.keyBegin = uniqueLinks;
            for (auto it = first; it != last; ++it)
            {
                if (uniqueLinks > normal.keyBegin && keyLinks_[uniqueLinks - 1].varIdx == it->varIdx)
                    continue;
                keyLinks_[uniqueLinks++] = {it->varIdx, 1 + normal.keyDim, it->dim};
                normal.keyDim += it->dim;
            }
            normal.keyCount = static_cast<int>(uniqueLinks - normal.keyBegin);
            for (size_t i = normal.keyBegin; i < uniqueLinks; ++i)
                for (size_t j = i; j < uniqueLinks; ++j)
                    ensureKeyBlock(keyLinks_[i].varIdx, keyLinks_[j].varIdx);

            normal.rhsOffset = normalSize;
            normalSize += static_cast<Eigen::Index>(normal.dim) * (1 + normal.keyDim);
            normal.hnnOffset = normalSize;
            if (normal.sparse)
            {
                normalSize += layoutBlocks(normal.sparse->blocks);
                for (auto &block : normal.sparse->blocks)
                    block.valueOffset += normal.hnnOffset;
            }
            else
                normalSize += static_cast<Eigen::Index>(normal.dim) * normal.dim;
        }
        keyLinks_.resize(uniqueLinks);
        normalValues_.resize(normalSize);
        keyValues_.resize(layoutBlocks(keyBlocks_));
        const size_t threadCount = std::max(1, threadPool_.currentThreadNum());
        workspaces_.resize(std::min(threadCount, normalSchur_.size()));
        for (auto &workspace : workspaces_)
        {
            workspace.keyRhs.resize(cols);
            workspace.keyValues.resize(keyValues_.size());
        }
        const double schurKeyStructureMs = millisecondsSince(schurKeyStructureStart);

        const auto systemResizeStart = Clock::now();
        A_.resize(cols, cols);
        b_.resize(cols);
        detX_.resize(cols);
        const double systemResizeMs = millisecondsSince(systemResizeStart);
        if (option_.verbose)
        {
            int normalVarCount = 0;
            int minNormalDim = std::numeric_limits<int>::max();
            int maxNormalDim = 0;
            size_t normalHnnBlockCount = 0;
            size_t normalMemoryBytes = vectorStorageBytes(normalSchur_) + vectorStorageBytes(normalValues_) +
                                       vectorStorageBytes(keyLinks_) + vectorStorageBytes(normalVarInds_);
            for (const NormalSchurData &normal : normalSchur_)
            {
                normalVarCount += normal.varCount;
                minNormalDim = std::min(minNormalDim, normal.dim);
                maxNormalDim = std::max(maxNormalDim, normal.dim);
                normalHnnBlockCount += normal.sparse ? normal.sparse->blocks.size() : 1;
                if (normal.sparse)
                {
                    normalMemoryBytes += sizeof(SparseNormalData) + vectorStorageBytes(normal.sparse->blocks);
                    normalMemoryBytes += blockSlotMapStorageBytes(normal.sparse->slots);
                }
            }
            size_t workspaceBytes = vectorStorageBytes(workspaces_);
            for (const auto &workspace : workspaces_)
                workspaceBytes += vectorStorageBytes(workspace.keyRhs) + vectorStorageBytes(workspace.keyValues) +
                                  vectorStorageBytes(workspace.solution) + vectorStorageBytes(workspace.sparseTriplets);
            if (normalSchur_.empty())
                minNormalDim = 0;
            size_t factorSlotBytes = 0;
            size_t factorCount = 0;
            for (const auto &typeGroup : factorTypeSlots_)
            {
                factorSlotBytes += sizeof(typeGroup.first) + vectorStorageBytes(typeGroup.second);
                factorCount += typeGroup.second.size();
            }
            const size_t slotBytes = vectorStorageBytes(varSlots_) +
                                     vectorStorageBytes(normalSlots_) +
                                     vectorStorageBytes(normalVarOffsets_) +
                                     vectorStorageBytes(normalVarLocalOrdinals_) +
                                     vectorStorageBytes(keyOrdinals_);
            const size_t keyBlockBytes = vectorStorageBytes(keyBlocks_) + vectorStorageBytes(keyValues_) +
                                         blockSlotMapStorageBytes(keyBlockSlots_);
            const size_t systemBytes = sparseStorageBytes(A_) +
                                       vectorStorageBytes(b_) +
                                       vectorStorageBytes(detX_);
            const size_t pointerBytes = vectorStorageBytes(variables_) +
                                        vectorStorageBytes(factors_);
            const size_t memberBytes = slotBytes + keyBlockBytes + normalMemoryBytes +
                                       factorSlotBytes + systemBytes + pointerBytes + workspaceBytes;
            std::cout << "[init] key_dim=" << cols
                      << ", normal_groups=" << normalSchur_.size()
                      << ", normal_vars=" << normalVarCount
                      << ", normal_dim_min=" << minNormalDim
                      << ", normal_dim_max=" << maxNormalDim
                      << ", factors=" << factorCount
                      << ", factor_types=" << factorTypeSlots_.size()
                      << ", key_blocks=" << keyBlocks_.size()
                      << ", normal_hnn_blocks=" << normalHnnBlockCount
                      << ", normal_hnk_blocks=" << keyLinks_.size()
                      << ", normal_key_links=" << keyLinks_.size()
                      << std::endl;
            std::cout << "[init][time_ms]"
                      << " scan_factors=" << scanMs
                      << ", partition_vars=" << partitionMs
                      << ", init_rows=" << rowInitMs
                      << ", factor_structure=" << factorStructureMs
                      << ", schur_key_structure=" << schurKeyStructureMs
                      << ", system_resize=" << systemResizeMs
                      << ", total=" << millisecondsSince(initStart)
                      << std::endl;
            std::cout << "[init][member_memory_mib]"
                      << " slots=" << bytesToMiB(slotBytes)
                      << ", key_blocks=" << bytesToMiB(keyBlockBytes)
                      << ", normal_schur=" << bytesToMiB(normalMemoryBytes)
                      << ", workspaces=" << bytesToMiB(workspaceBytes)
                      << ", factor_slots=" << bytesToMiB(factorSlotBytes)
                      << ", system=" << bytesToMiB(systemBytes)
                      << ", pointers=" << bytesToMiB(pointerBytes)
                      << ", total=" << bytesToMiB(memberBytes)
                      << std::endl;
        }
        return true;
    }

    bool OptimizerKeyDrive::generateAB(double &_err)
    {
        const auto generateStart = Clock::now();
        _err = 0.0;

        const auto resetStart = Clock::now();
        b_.setZero();
        keyValues_.setZero();
        normalValues_.setZero();
        const double resetMs = millisecondsSince(resetStart);

        auto accumulateKeyJte = [&](const size_t keyVarIdx, OptVarAbr *keyVar, const Eigen::VectorXd &jte)
        {
            const int slot = varSlots_[keyVarIdx];
            if (slot < 0)
                return;
            b_.segment(slot, keyVar->tangentDim_) += jte;
        };

        auto accumulateKeyBlock = [&](const size_t rowVarIdx,
                                      const size_t colVarIdx,
                                      const Eigen::MatrixXd &block)
        {
            int rowOrdinal = keyOrdinals_[rowVarIdx];
            int colOrdinal = keyOrdinals_[colVarIdx];
            if (rowOrdinal < 0 || colOrdinal < 0)
                return;
            if (rowOrdinal > colOrdinal)
                return;
            const int slot = findMatrixBlockSlot(keyBlockSlots_,
                                                 static_cast<uint32_t>(rowOrdinal),
                                                 static_cast<uint32_t>(colOrdinal));
            if (slot < 0)
                return;
            keyBlocks_[slot].value(keyValues_) += block;
        };

        auto accumulateNormalJte = [&](const size_t normalVarIdx, OptVarAbr *normalVar, const Eigen::VectorXd &jte)
        {
            const int slot = normalSlots_[normalVarIdx];
            if (slot < 0)
                return;
            NormalSchurData &normal = normalSchur_[slot];
            const int offset = normalVarOffsets_[normalVarIdx];
            normalValues_.segment(normal.rhsOffset + offset, normalVar->tangentDim_) += jte;
        };

        auto accumulateHnk = [&](const size_t normalVarIdx,
                                 OptVarAbr *normalVar,
                                 const size_t keyVarIdx,
                                 OptVarAbr *keyVar,
                                 const auto &hnk)
        {
            if (keyVar->fixed_)
                return;
            const int slot = normalSlots_[normalVarIdx];
            if (slot < 0)
                return;
            NormalSchurData &normal = normalSchur_[slot];
            const int offset = normalVarOffsets_[normalVarIdx];
            const auto first = keyLinks_.begin() + normal.keyBegin;
            const auto last = first + normal.keyCount;
            const auto link = std::lower_bound(first, last, keyVarIdx,
                                               [](const KeyLink &a, size_t idx) { return a.varIdx < idx; });
            if (link == last || link->varIdx != keyVarIdx)
                return;
            normal.rhs(normalValues_).block(offset, link->column, normalVar->tangentDim_, link->dim) += hnk;
        };

        int validFactorCount = 0;
        int factorBatchCount = 0;
        double factorCallbackMs = 0.0;
        double factorAccumulateMs = 0.0;
        const auto factorStart = Clock::now();
        for (const auto &typeGroup : factorTypeSlots_)
        {
            const std::vector<OptFactorAbr *> &factors = typeGroup.second;

            OptFactorAbr::cb cb = factors.front()->genCB();

            // Balance batches so the last callback releases at most one matrix slot.
            const size_t batches = (factors.size() + kFactorBatchSize - 1) / kFactorBatchSize;
            const size_t batchSize = factors.size() / batches;
            const size_t extra = factors.size() % batches;
            size_t batchBegin = 0;
            for (size_t batch = 0; batch < batches; ++batch)
            {
                const size_t batchEnd = batchBegin + batchSize + (batch < extra ? 1 : 0);
                factorBatch_.assign(factors.begin() + batchBegin, factors.begin() + batchEnd);
                batchBegin = batchEnd;
                std::vector<OptFactorMatrix> &mats = factorBatchMats_;
                const auto callbackStart = Clock::now();
                if (cb(factorBatch_, variables_, mats, &threadPool_) != 0)
                    return false;
                factorCallbackMs += millisecondsSince(callbackStart);
                ++factorBatchCount;

                const auto accumulateStart = Clock::now();
                for (int factorIndex = 0; factorIndex < static_cast<int>(factorBatch_.size()); ++factorIndex)
                {
                    const OptFactorMatrix &mat = mats[factorIndex];

                    const std::vector<size_t> &matVarInds = mat.locs_;
                    const int varCount = static_cast<int>(matVarInds.size());

                    for (int i = 0; i < varCount; ++i)
                    {
                        const size_t varIdx = matVarInds[static_cast<size_t>(i)];
                        OptVarAbr *var = variables_[varIdx];
                        if (var->isKey_)
                            accumulateKeyJte(varIdx, var, mat.jtes_[i]);
                        else
                            accumulateNormalJte(varIdx, var, mat.jtes_[i]);
                    }

                    for (int r = 0; r < varCount; ++r)
                    {
                        const size_t rowVarIdx = matVarInds[static_cast<size_t>(r)];
                        OptVarAbr *rowVar = variables_[rowVarIdx];
                        const int rowDim = rowVar->tangentDim_;
                        for (int c = r; c < varCount; ++c)
                        {
                            const size_t colVarIdx = matVarInds[static_cast<size_t>(c)];
                            OptVarAbr *colVar = variables_[colVarIdx];
                            const int colDim = colVar->tangentDim_;
                            const Eigen::MatrixXd &block = mat.upperBlock(static_cast<size_t>(r),
                                                                          static_cast<size_t>(c));

                            if (rowVar->isKey_ && colVar->isKey_)
                            {
                                accumulateKeyBlock(rowVarIdx, colVarIdx, block);
                            }
                            else if (!rowVar->isKey_ && !colVar->isKey_)
                            {
                                if (rowVar->fixed_ || colVar->fixed_)
                                    continue;
                                const int rowGroup = normalSlots_[rowVarIdx];
                                const int colGroup = normalSlots_[colVarIdx];
                                if (rowGroup < 0 || colGroup < 0 || rowGroup != colGroup)
                                {
                                    std::cerr << "[connect-optimizer] non-key variables with residual are not in the same group"
                                              << std::endl;
                                    return false;
                                }
                                NormalSchurData &normal = normalSchur_[rowGroup];
                                const int rowOffset = normalVarOffsets_[rowVarIdx];
                                const int colOffset = normalVarOffsets_[colVarIdx];
                                const int rowOrdinal = normalVarLocalOrdinals_[rowVarIdx];
                                const int colOrdinal = normalVarLocalOrdinals_[colVarIdx];
                                if (rowOrdinal > colOrdinal)
                                    continue;
                                if (normal.sparse)
                                {
                                    const int slot = findMatrixBlockSlot(normal.sparse->slots, rowOrdinal, colOrdinal);
                                    if (slot < 0)
                                        return false;
                                    normal.sparse->blocks[slot].value(normalValues_) += block;
                                }
                                else
                                    normal.denseHnn(normalValues_).block(rowOffset, colOffset, rowDim, colDim) += block;
                            }
                            else if (!rowVar->isKey_ && colVar->isKey_)
                            {
                                accumulateHnk(rowVarIdx, rowVar, colVarIdx,
                                              colVar, block);
                            }
                            else
                            {
                                accumulateHnk(colVarIdx, colVar, rowVarIdx,
                                              rowVar, block.transpose());
                            }
                        }
                    }

                    ++validFactorCount;
                    _err += mat.error_;
                }
                factorAccumulateMs += millisecondsSince(accumulateStart);
            }
        }

        if (validFactorCount == 0)
            return false;
        _err /= validFactorCount;

        const double factorMs = millisecondsSince(factorStart);
        const auto schurStart = Clock::now();
        size_t schurKeyBlockProducts = 0;
        int maxSchurKeyCount = 0;
        const int threadCount = std::max(1, threadPool_.currentThreadNum());
        for (auto &workspace : workspaces_)
        {
            workspace.keyRhs.setZero();
            workspace.keyValues.setZero();
            workspace.products = 0;
            workspace.maxKeys = 0;
        }
        const double schurPrepMs = millisecondsSince(schurStart);

        const auto schurProcessStart = Clock::now();
        threadPool_.processWithId(
            [&](uint64_t begin, uint64_t end, uint32_t threadId)
            {
                auto &workspace = workspaces_[threadId];
                for (uint64_t normalIndex = begin; normalIndex < end; ++normalIndex)
                {
                    NormalSchurData &normal = normalSchur_[normalIndex];
                    normal.solverReady = factorNormalSolver(normal, normalValues_, workspace.sparseTriplets,
                                                            option_.normalDamping);
                    const auto rhs = normal.rhs(normalValues_);
                    // A worker only needs the current group's solved columns. Reserve a second
                    // column even for isolated groups so updateX can reuse the same buffer.
                    const Eigen::Index needed = std::max<Eigen::Index>(rhs.size(), 2 * normal.dim);
                    if (workspace.solution.size() < needed)
                        workspace.solution.resize(needed);
                    Eigen::Map<Eigen::MatrixXd> solved(workspace.solution.data(), normal.dim, rhs.cols());
                    if (!solveNormalSystem(normal, normalValues_, rhs, solved))
                        continue;

                    const size_t keyEnd = normal.keyBegin + normal.keyCount;
                    workspace.maxKeys = std::max(workspace.maxKeys, normal.keyCount);
                    workspace.products += static_cast<size_t>(normal.keyCount) * (normal.keyCount + 1) / 2;
                    for (size_t i = normal.keyBegin; i < keyEnd; ++i)
                    {
                        const KeyLink &row = keyLinks_[i];
                        const auto left = rhs.middleCols(row.column, row.dim).transpose();
                        workspace.keyRhs.segment(varSlots_[row.varIdx], row.dim).noalias() -= left * solved.col(0);

                        // The sorted keys and block layout use the same upper triangle.
                        for (size_t j = i; j < keyEnd; ++j)
                        {
                            const KeyLink &col = keyLinks_[j];
                            const int slot = findMatrixBlockSlot(keyBlockSlots_, keyOrdinals_[row.varIdx],
                                                                 keyOrdinals_[col.varIdx]);
                            auto target = keyBlocks_[slot].value(workspace.keyValues);
                            if (normal.dim == 3 && row.dim == 6 && col.dim == 6)
                            {
                                // Materialize the strided transpose on the stack. Each 3x6 block
                                // occupies six complete, contiguous columns of the point system.
                                const Eigen::Matrix<double, 6, 3> posePoint = left;
                                const Eigen::Map<const Eigen::Matrix<double, 3, 6>> solvedPointPose(
                                    solved.col(col.column).data());
                                Eigen::Map<Eigen::Matrix<double, 6, 6>> poseBlock(target.data());
                                poseBlock.noalias() -= posePoint * solvedPointPose;
                            }
                            else
                                target.noalias() -= left * solved.middleCols(col.column, col.dim);
                        }
                    }
                }
            },
            0, static_cast<uint64_t>(normalSchur_.size()));
        const double schurProcessMs = millisecondsSince(schurProcessStart);

        const auto schurMergeStart = Clock::now();
        for (const auto &workspace : workspaces_)
        {
            b_ += workspace.keyRhs;
            keyValues_ += workspace.keyValues;
            schurKeyBlockProducts += workspace.products;
            maxSchurKeyCount = std::max(maxSchurKeyCount, workspace.maxKeys);
        }
        const double schurMergeMs = millisecondsSince(schurMergeStart);

        const double schurMs = millisecondsSince(schurStart);
        const auto assembleStart = Clock::now();
        size_t tripletCount = static_cast<size_t>(A_.rows());
        for (const MatrixBlock &block : keyBlocks_)
        {
            const size_t blockEntries = static_cast<size_t>(block.rowDim) *
                                        static_cast<size_t>(block.colDim);
            tripletCount += blockEntries;
            if (block.rowOffset != block.colOffset)
                tripletCount += blockEntries;
        }
        auto &triplets = triplets_;
        triplets.clear();
        triplets.reserve(tripletCount);
        for (int i = 0; i < A_.rows(); ++i)
            triplets.emplace_back(i, i, 0.0);
        for (const MatrixBlock &block : keyBlocks_)
        {
            const auto values = block.value(keyValues_);
            appendTripletBlock(triplets, block.rowOffset, block.colOffset, values);
            if (block.rowOffset != block.colOffset)
                appendTripletBlock(triplets, block.colOffset, block.rowOffset, values.transpose());
        }

        A_.setZero();
        A_.setFromTriplets(triplets.begin(), triplets.end());
        A_.makeCompressed();
        const double assembleMs = millisecondsSince(assembleStart);
        if (option_.verbose)
        {
            std::cout << "[generateAB] factors=" << validFactorCount
                      << ", batches=" << factorBatchCount
                      << ", threads=" << threadCount
                      << ", normal_groups=" << normalSchur_.size()
                      << ", key_blocks=" << keyBlocks_.size()
                      << ", triplets=" << triplets.size()
                      << ", schur_key_block_products=" << schurKeyBlockProducts
                      << ", max_group_key_count=" << maxSchurKeyCount
                      << ", total_ms=" << millisecondsSince(generateStart)
                      << std::endl;
            std::cout << "[generateAB][time_ms]"
                      << " reset=" << resetMs
                      << ", factor_total=" << factorMs
                      << ", factor_callback=" << factorCallbackMs
                      << ", factor_accumulate=" << factorAccumulateMs
                      << ", schur_total=" << schurMs
                      << ", schur_prepare_local=" << schurPrepMs
                      << ", schur_process=" << schurProcessMs
                      << ", schur_merge=" << schurMergeMs
                      << ", assemble=" << assembleMs
                      << ", total=" << millisecondsSince(generateStart)
                      << std::endl;
        }
        return true;
    }

    bool OptimizerKeyDrive::solveDetX()
    {
        const Eigen::VectorXd rhs = -b_;
        return solveLinearSystem(A_, rhs, detX_);
    }

    bool OptimizerKeyDrive::updateX()
    {
        const auto updateStart = Clock::now();
        int updatedKeyCount = 0;
        for (size_t varIdx = 0; varIdx < variables_.size(); ++varIdx)
        {
            OptVarAbr *var = variables_[varIdx];
            if (var->fixed_ || !var->isKey_)
                continue;
            const int slot = varSlots_[varIdx];
            if (slot < 0)
                continue;
            if (!var->update(detX_.data() + slot))
                return false;
            ++updatedKeyCount;
        }
        const double keyUpdateMs = millisecondsSince(updateStart);

        struct UpdateStats
        {
            bool ok = true;
            int groups = 0;
            int vars = 0;
            int maxDim = 0;
            double dxSquaredNorm = 0.0;
            double rhsMs = 0.0;
            double solveMs = 0.0;
            double applyMs = 0.0;
        };
        std::vector<UpdateStats> stats(workspaces_.size());
        threadPool_.processWithId(
            [&](uint64_t begin, uint64_t end, uint32_t threadId)
            {
                UpdateStats local;
                auto &scratch = workspaces_[threadId].solution;
                for (uint64_t normalIndex = begin; normalIndex < end; ++normalIndex)
                {
                    const NormalSchurData &normal = normalSchur_[normalIndex];
                    if (!normal.solverReady)
                        continue;
                    const auto rhsStart = option_.verbose ? Clock::now() : Clock::time_point{};
                    const auto columns = normal.rhs(normalValues_);
                    auto rhs = scratch.head(normal.dim);
                    rhs = columns.col(0);
                    for (size_t i = normal.keyBegin; i < normal.keyBegin + normal.keyCount; ++i)
                    {
                        const auto &link = keyLinks_[i];
                        const auto detKey = detX_.segment(varSlots_[link.varIdx], link.dim);
                        rhs.noalias() += columns.middleCols(link.column, link.dim) * detKey;
                    }
                    if (option_.verbose)
                        local.rhsMs += millisecondsSince(rhsStart);

                    const auto solveStart = option_.verbose ? Clock::now() : Clock::time_point{};
                    auto detNormal = scratch.segment(normal.dim, normal.dim);
                    if (!solveNormalSystem(normal, normalValues_, rhs, detNormal))
                        continue;
                    detNormal = -detNormal;
                    if (option_.verbose)
                    {
                        local.solveMs += millisecondsSince(solveStart);
                        ++local.groups;
                        local.vars += normal.varCount;
                        local.maxDim = std::max(local.maxDim, normal.dim);
                        local.dxSquaredNorm += detNormal.squaredNorm();
                    }

                    const auto applyStart = option_.verbose ? Clock::now() : Clock::time_point{};
                    for (int i = 0; i < normal.varCount; ++i)
                    {
                        const size_t varIdx = normalVarInds_[normal.varBegin + i];
                        OptVarAbr *var = variables_[varIdx];
                        if (!var->fixed_ && !var->update(detNormal.data() + normalVarOffsets_[varIdx]))
                            local.ok = false;
                    }
                    if (option_.verbose)
                        local.applyMs += millisecondsSince(applyStart);
                }
                stats[threadId] = local;
            },
            0, static_cast<uint64_t>(normalSchur_.size()));

        UpdateStats total;
        for (const auto &local : stats)
        {
            if (!local.ok)
                return false;
            total.groups += local.groups;
            total.vars += local.vars;
            total.maxDim = std::max(total.maxDim, local.maxDim);
            total.dxSquaredNorm += local.dxSquaredNorm;
            total.rhsMs += local.rhsMs;
            total.solveMs += local.solveMs;
            total.applyMs += local.applyMs;
        }
        if (option_.verbose)
        {
            std::cout << "[updateX] phase=key_then_normal_groups"
                      << ", updated_keys=" << updatedKeyCount
                      << ", normal_groups=" << total.groups
                      << ", normal_vars=" << total.vars
                      << ", max_normal_group_dim=" << total.maxDim
                      << ", key_dx_norm=" << detX_.norm()
                      << ", normal_dx_norm=" << std::sqrt(total.dxSquaredNorm)
                      << ", key_update_ms=" << keyUpdateMs
                      << ", normal_rhs_ms=" << total.rhsMs
                      << ", normal_solve_ms=" << total.solveMs
                      << ", normal_apply_ms=" << total.applyMs
                      << ", total_ms=" << millisecondsSince(updateStart)
                      << std::endl;
        }
        return true;
    }

}
