#include "optimizerImp/Factor/EpipolarRayFactor.h"
#include "keydrive/Factor/generated/OptFactorEpipolarFunc.h"

#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <random>

namespace
{
    using namespace OPTIMIZE_KEY_LYJ;
    using Factor = OptFactorSymEpipolarRay;
    using Vector12 = Eigen::Matrix<double, 12, 1>;
    using Matrix12 = Eigen::Matrix<double, 12, 12>;

    bool compare(const std::vector<Factor::RayPair>& pairs, bool reverse, double length,
                 double weight, double threshold, bool irls)
    {
        OptVarSymPoseEuler6 poses[2];
        Eigen::Matrix<double, 3, 4> pose;
        const Eigen::Vector3d axis = Eigen::Vector3d(1, -3, 4).normalized();
        pose.leftCols<3>() = Eigen::AngleAxisd(0.45, axis).toRotationMatrix();
        pose.col(3) << -0.42, 1.5, 2.3;
        poses[0].setData(pose.data());
        pose.leftCols<3>() = Eigen::AngleAxisd(-0.31, Eigen::Vector3d::UnitY()).toRotationMatrix();
        pose.col(3) += length * axis;
        poses[1].setData(pose.data());
        if (reverse)
            poses[1].setRotationCenter(Eigen::Vector3d(0.5, -0.2, 0.3));
        std::vector<OptVarAbr*> variables = {&poses[0], &poses[1]};
        const int i = reverse ? 1 : 0;
        const int j = 1 - i;
        Factor factor(i, j, weight, threshold);
        factor.setMatches({pairs.front()});
        factor.setMatches(pairs, irls);
        if (irls)
            factor.updateIrlsWeights(variables, threshold);

        OptFactorMatrix actual;
        if (factor.cal_hessian(variables, actual) != 0 || !std::isfinite(actual.error_))
            return false;
        if (length == 0.0)
            return actual.error_ == 0.0 && actual.jteRef(0).isZero() && actual.jteRef(1).isZero();

        // The generated translation derivative subtracts sqrt(2)*Cj and
        // sqrt(2)*Ci separately. Rebase tiny baselines before evaluating the
        // reference, translating the rotation centers by the same amount.
        if (length < 1e-6)
        {
            const Eigen::Vector3d origin = poses[0].getEigen().col(3);
            for (auto& variable : poses)
            {
                auto shifted = variable.getEigen();
                shifted.col(3) -= origin;
                variable.setData(shifted.data());
                variable.setRotationCenter(variable.rotationCenter() - origin);
            }
        }
        Matrix12 hessian = Matrix12::Zero();
        Vector12 gradient = Vector12::Zero();
        double total = 0.0, cost = 0.0;
        int active = 0;
        for (const auto& pair : pairs)
        {
            double residual;
            Eigen::Matrix<double, 1, 6> a, b;
            OptFactorEpipolarFunc::calErrAndJac(poses[i].getData(), poses[j].getData(),
                pair.first.data(), pair.second.data(), &residual, a.data(), b.data());
            if (irls && std::abs(residual) > threshold)
                continue;
            Vector12 jacobian;
            jacobian.segment<6>(6 * i) = poses[i].centeredIncrementMap().transpose() * a.transpose();
            jacobian.segment<6>(6 * j) = poses[j].centeredIncrementMap().transpose() * b.transpose();
            const double alpha = irls ? 1.0 / (std::abs(residual) + 1e-4)
                : threshold / std::max(threshold, std::abs(weight * residual));
            ++active;
            total += alpha;
            cost += alpha * residual * residual;
            gradient += alpha * residual * jacobian;
            hessian.noalias() += alpha * jacobian * jacobian.transpose();
        }
        const double scale = weight * weight * (irls ? active / total : 1.0);
        hessian *= scale;
        gradient *= scale;
        cost *= scale / active;
        const double tolerance = 1e-10;
        const bool ok = active == factor.activeCount() && std::abs(actual.error_ - cost) < tolerance &&
            actual.jteRef(0).isApprox(gradient.head<6>(), tolerance) &&
            actual.jteRef(1).isApprox(gradient.tail<6>(), tolerance) &&
            actual.upperBlock(0, 0).isApprox(hessian.topLeftCorner<6, 6>(), tolerance) &&
            actual.upperBlock(0, 1).isApprox(hessian.topRightCorner<6, 6>(), tolerance) &&
            actual.upperBlock(1, 1).isApprox(hessian.bottomRightCorner<6, 6>(), tolerance);
        if (!ok)
        {
            std::cerr << "length=" << length << " reverse=" << reverse << " irls=" << irls
                      << " weight=" << weight << " active=" << factor.activeCount() << '/' << active
                      << " cost=" << actual.error_ << '/' << cost
                      << " H relative error=" << (actual.upperBlock(0, 0) - hessian.topLeftCorner<6, 6>()).norm()
                         / hessian.topLeftCorner<6, 6>().norm()
                      << " g relative error=" << (actual.jteRef(0) - gradient.head<6>()).norm()
                         / gradient.head<6>().norm() << '\n';
        }
        return ok;
    }
}

int main()
{
    std::mt19937 generator(724);
    std::normal_distribution<double> sample;
    auto ray = [&]() {
        Eigen::Vector3d direction(sample(generator), sample(generator), sample(generator));
        return direction.normalized();
    };
    std::vector<Factor::RayPair> pairs;
    for (int i = 0; i < 1024; ++i)
        pairs.emplace_back(ray(), ray());
    bool ok = true;
    for (bool reverse : {false, true})
    {
        for (double length : {0.0, 1e-9, 1.0, 42.0})
        {
            ok &= compare(pairs, reverse, length, 0.8, 1.0, false);
            ok &= compare(pairs, reverse, length, 2.0, 0.1, false);
            ok &= compare(pairs, reverse, length, 1.2, 0.1, true);
        }
    }
    return ok ? 0 : 1;
}
