#ifndef OPTIMIZE_KEY_SOLVERABR_H
#define OPTIMIZE_KEY_SOLVERABR_H

#ifndef OPTIMIZE_KEY_LYJ_API
#define OPTIMIZE_KEY_LYJ_API
#endif

#include <Eigen/Core>
#include <Eigen/Sparse>

namespace OPTIMIZE_KEY_LYJ
{
    class OPTIMIZE_KEY_LYJ_API SolverAbr
    {
    public:
        SolverAbr() = default;
        SolverAbr(const SolverAbr &) = delete;
        SolverAbr &operator=(const SolverAbr &) = delete;
        SolverAbr(SolverAbr &&) = delete;
        SolverAbr &operator=(SolverAbr &&) = delete;
        virtual ~SolverAbr() = default;

        virtual bool solve(const Eigen::SparseMatrix<double> &_A,
                           const Eigen::VectorXd &_rhs,
                           Eigen::VectorXd &_detX) = 0;
    };
}

#endif // OPTIMIZE_KEY_SOLVERABR_H
