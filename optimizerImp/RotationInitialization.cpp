#include "RotationInitialization.h"
#include "optimizerImp/PoseVariableUtils.h"

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>

namespace SLAM_LYJ_Tex::optimizer_imp
{
    void initializeSpectralRotations(const std::vector<RelativePoseEdge>& edges,
                                     const std::vector<int>& component,
                                     const std::vector<int>& roots,
                                     std::vector<Eigen::Matrix3d>& rotations)
    {
        // Block inverse iteration for the three lowest modes of the rotation
        // graph Laplacian. Start from the BFS rotations, including on trees.
        const int count = static_cast<int>(rotations.size());
        const int dimension = 3 * count;
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(18 * edges.size() + dimension);
        std::vector<int> degree(count, 0);
        std::vector<std::vector<int>> groups(roots.size());
        for (const auto& edge : edges)
        {
            const int i = edge.view_a, j = edge.view_b;
            if (i < 0 || j < 0 || i >= count || j >= count || i == j ||
                component[i] < 0 || component[i] != component[j] || !edge.Tba.getR().allFinite())
                continue;
            const Eigen::Matrix3d rotation = projectToSO3(edge.Tba.getR());
            ++degree[i];
            ++degree[j];
            for (int row = 0; row < 3; ++row)
            {
                for (int col = 0; col < 3; ++col)
                {
                    entries.emplace_back(3 * j + row, 3 * i + col, -rotation(row, col));
                    entries.emplace_back(3 * i + col, 3 * j + row, -rotation(row, col));
                }
            }
        }
        Eigen::MatrixXd basis(dimension, 3);
        for (int i = 0; i < count; ++i)
        {
            if (component[i] >= 0)
                groups[component[i]].push_back(i);
            basis.middleRows<3>(3 * i) = rotations[i];
            // A small shift keeps exact, noiseless rotation graphs invertible.
            for (int k = 0; k < 3; ++k)
                entries.emplace_back(3 * i + k, 3 * i + k, degree[i] + 1e-4);
        }
        Eigen::SparseMatrix<double> laplacian(dimension, dimension);
        laplacian.setFromTriplets(entries.begin(), entries.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(laplacian);
        if (solver.info() != Eigen::Success)
            return;

        for (int step = 0; step < 5; ++step)
        {
            Eigen::MatrixXd next = solver.solve(basis);
            if (solver.info() != Eigen::Success || !next.allFinite())
                return;
            // Orthogonalize independently so disconnected components cannot
            // crowd each other out of the three-dimensional eigenspace.
            for (const auto& group : groups)
            {
                Eigen::Matrix3d gram = Eigen::Matrix3d::Zero();
                for (int i : group)
                {
                    const auto block = next.middleRows<3>(3 * i);
                    gram.noalias() += block.transpose() * block;
                }
                Eigen::LLT<Eigen::Matrix3d> decomposition(gram);
                if (decomposition.info() != Eigen::Success)
                    return;
                const Eigen::Matrix3d inverse = decomposition.matrixU().solve(Eigen::Matrix3d::Identity());
                for (int i : group)
                    next.middleRows<3>(3 * i) *= inverse;
            }
            basis.swap(next);
        }
        for (int root : roots)
        {
            const auto& group = groups[component[root]];
            const Eigen::Matrix3d anchor = basis.middleRows<3>(3 * root).transpose();
            for (int i : group)
                rotations[i] = projectToSO3(basis.middleRows<3>(3 * i) * anchor);
            rotations[root].setIdentity();
        }
    }
}
