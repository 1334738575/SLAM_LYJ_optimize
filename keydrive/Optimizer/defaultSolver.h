#ifndef OPTIMIZE_KEY_DEFAULTSOLVER_H
#define OPTIMIZE_KEY_DEFAULTSOLVER_H

#include "solverAbr.h"

#include <Eigen/SparseCholesky>

namespace OPTIMIZE_KEY_LYJ
{
    class OPTIMIZE_KEY_LYJ_API DefaultSolver : public SolverAbr
    {
    public:
        struct Option
        {
            double damping = 1e-3;
            bool verbose = false;
        };

        DefaultSolver() = default;
        explicit DefaultSolver(Option _option) : option_(_option) {}

        bool solve(const Eigen::SparseMatrix<double> &_A,
                   const Eigen::VectorXd &_rhs,
                   Eigen::VectorXd &_detX) override;

    private:
        Option option_;
        // Persistent factorization so repeated solves reuse the internal
        // buffers instead of re-allocating them on every call.
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt_;
    };
}

#endif // OPTIMIZE_KEY_DEFAULTSOLVER_H
