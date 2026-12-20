#ifndef OPTIMIZE_KEY_OPTIMIZERABR_H
#define OPTIMIZE_KEY_OPTIMIZERABR_H

#ifndef OPTIMIZE_KEY_LYJ_API
#define OPTIMIZE_KEY_LYJ_API
#endif

#include "defaultConvergence.h"
#include "solverAbr.h"
#include "keydrive/Factor/FactorAbr.h"

#include <chrono>
#include <iostream>
#include <memory>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace OPTIMIZE_KEY_LYJ
{
    inline double processPrivateMemoryMiB()
    {
#if defined(_WIN32)
        PROCESS_MEMORY_COUNTERS_EX counters{};
        counters.cb = sizeof(counters);
        if (GetProcessMemoryInfo(GetCurrentProcess(),
                                 reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                                 sizeof(counters)))
            return static_cast<double>(counters.PrivateUsage) / (1024.0 * 1024.0);
#endif
        return -1.0;
    }

    class OPTIMIZE_KEY_LYJ_API OptimizerAbr
    {
    public:
        explicit OptimizerAbr(std::unique_ptr<SolverAbr> _solver,
                              std::unique_ptr<ConvergenceAbr> _convergence = nullptr)
            : solver_(std::move(_solver)), convergence_(std::move(_convergence))
        {
            if (!convergence_)
                convergence_ = std::make_unique<DefaultConvergence>();
        }
        OptimizerAbr(const OptimizerAbr &) = delete;
        OptimizerAbr &operator=(const OptimizerAbr &) = delete;
        OptimizerAbr(OptimizerAbr &&) = delete;
        OptimizerAbr &operator=(OptimizerAbr &&) = delete;
        virtual ~OptimizerAbr() = default;

        virtual bool isVerbose() const { return true; }

        virtual bool run()
        {
            m_curIter = 0;
            convergence_->reset();

            auto ni = std::chrono::high_resolution_clock::now();
            if (!init())
                return false;
            auto ni2 = std::chrono::high_resolution_clock::now();
            double tinit = std::chrono::duration_cast<std::chrono::milliseconds>(ni2 - ni).count();
            // if (isVerbose())
            std::cout << "init: " << tinit << std::endl;

            for (m_curIter = 0; m_curIter < convergence_->maxIter(); ++m_curIter)
            {
                gCurrentOptimizationIteration = m_curIter;
                auto n = std::chrono::high_resolution_clock::now();
                double err = -1.0;
                if (!generateAB(err))
                    return false;
                auto n2 = std::chrono::high_resolution_clock::now();
                if (!solveDetX())
                    return false;
                auto n3 = std::chrono::high_resolution_clock::now();
                if (convergence_->isFinish(m_curIter, err))
                    break;
                auto n4 = std::chrono::high_resolution_clock::now();
                if (!updateX())
                    return false;
                auto n5 = std::chrono::high_resolution_clock::now();

                double tGen = std::chrono::duration_cast<std::chrono::milliseconds>(n2 - n).count();
                double tSlv = std::chrono::duration_cast<std::chrono::milliseconds>(n3 - n2).count();
                double tfin = std::chrono::duration_cast<std::chrono::milliseconds>(n4 - n3).count();
                double tupd = std::chrono::duration_cast<std::chrono::milliseconds>(n5 - n4).count();
                // if (isVerbose())
                std::cout << "generate: " << tGen << ",\tsolve: " << tSlv
                          << ",\tfinish: " << tfin << ",\tupdate: " << tupd << std::endl;
            }
            return true;
        }
        virtual bool init() = 0;
        virtual bool generateAB(double &_err) = 0;
        virtual bool solveDetX() = 0;
        virtual bool updateX() = 0;
    protected:
        bool solveLinearSystem(const Eigen::SparseMatrix<double> &_A,
                               const Eigen::VectorXd &_rhs,
                               Eigen::VectorXd &_detX)
        {
            return solver_ && solver_->solve(_A, _rhs, _detX);
        }

        int m_curIter = 0;
        std::unique_ptr<SolverAbr> solver_;
        std::unique_ptr<ConvergenceAbr> convergence_;
    };
}

#endif // OPTIMIZE_KEY_OPTIMIZERABR_H
