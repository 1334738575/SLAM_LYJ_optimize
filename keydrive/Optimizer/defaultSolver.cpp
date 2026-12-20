#include "defaultSolver.h"

#include <Eigen/SparseCholesky>
#if defined(SLAM_LYJ_USE_MKL_PARDISO) && SLAM_LYJ_USE_MKL_PARDISO
#include <Eigen/PardisoSupport>
#elif defined(SLAM_LYJ_USE_CHOLMOD)
#include <Eigen/CholmodSupport>
#endif

#include <cmath>
#include <iostream>

namespace OPTIMIZE_KEY_LYJ
{
    bool DefaultSolver::solve(const Eigen::SparseMatrix<double> &_A,
                              const Eigen::VectorXd &_rhs,
                              Eigen::VectorXd &_detX)
    {
        Eigen::SparseMatrix<double> dampedA = _A;
        dampedA.makeCompressed();
        for (int i = 0; i < dampedA.rows(); ++i)
        {
            const double diagonal = dampedA.coeff(i, i);
            dampedA.coeffRef(i, i) += option_.damping * (1.0 + std::abs(diagonal));
        }
        dampedA.makeCompressed();

        bool finiteSystem = _rhs.allFinite();
        for (int i = 0; i < dampedA.nonZeros() && finiteSystem; ++i)
            finiteSystem = std::isfinite(dampedA.valuePtr()[i]);
        if (!finiteSystem)
        {
            std::cerr << "[default-solver] non-finite linear system" << std::endl;
            return false;
        }

        auto solveWith = [&](auto &_solver) -> bool
        {
            _solver.compute(dampedA);
            if (_solver.info() != Eigen::Success)
            {
                std::cerr << "[default-solver] sparse factorization failed, info="
                          << static_cast<int>(_solver.info()) << std::endl;
                return false;
            }
            _detX = _solver.solve(_rhs);
            if (_solver.info() != Eigen::Success || !_detX.allFinite())
            {
                std::cerr << "[default-solver] sparse solve failed, info="
                          << static_cast<int>(_solver.info()) << std::endl;
                return false;
            }
            return true;
        };

        bool solved = false;
#if defined(SLAM_LYJ_USE_MKL_PARDISO) && SLAM_LYJ_USE_MKL_PARDISO
        if (dampedA.rows() >= 2048)
        {
            Eigen::PardisoLDLT<Eigen::SparseMatrix<double>> solver;
            solved = solveWith(solver);
        }
        else
        {
            solved = solveWith(ldlt_);
        }
#elif defined(SLAM_LYJ_USE_CHOLMOD)
        Eigen::CholmodSimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solved = solveWith(solver);
#else
        solved = solveWith(ldlt_);
#endif

        if (solved && option_.verbose)
        {
            std::cout << "[default-solver] dx_norm=" << _detX.norm()
                      << ", rhs_norm=" << _rhs.norm() << std::endl;
        }
        return solved;
    }
}
