#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "opt_ts.hpp"

int main() {
    const double tol = 1e-4;

    // 1. Convex 3D quadratic bowl: f(x, y, z) = (x - 2)^2 + 3(y + 1)^2 + 0.5(z - 4)^2
    // Unique global minimum at (2.0, -1.0, 4.0)
    auto quadratic = [](const std::vector<double>& v) -> double {
        const double dx = v[0] - 2.0;
        const double dy = v[1] + 1.0;
        const double dz = v[2] - 4.0;
        return dx * dx + 3.0 * dy * dy + 0.5 * dz * dz;
    };

    const std::vector<double> sol_quad = btml::gr_d_batch_var_step(quadratic, {-5.0, 8.0, -3.0}, 1e-7);
    assert(std::abs(sol_quad[0] - 2.0) < tol);
    assert(std::abs(sol_quad[1] - (-1.0)) < tol);
    assert(std::abs(sol_quad[2] - 4.0) < tol);

    // 2. Non-convex Rosenbrock banana valley: f(x, y) = (1 - x)^2 + 100(y - x^2)^2
    // Global minimum at (1.0, 1.0); stresses Armijo line search across steep curvature
    auto rosenbrock = [](const std::vector<double>& v) -> double {
        const double t1 = 1.0 - v[0];
        const double t2 = v[1] - v[0] * v[0];
        return t1 * t1 + 100.0 * t2 * t2;
    };

    const std::vector<double> sol_rosen = btml::gr_d_batch_var_step(rosenbrock, {-1.2, 1.0}, 1e-6);
    assert(std::abs(sol_rosen[0] - 1.0) < 1e-3);
    assert(std::abs(sol_rosen[1] - 1.0) < 1e-3);

    // 3. Starting directly at the stationary point must not drift
    const std::vector<double> sol_exact = btml::gr_d_batch_var_step(quadratic, {2.0, -1.0, 4.0}, 1e-7);
    assert(std::abs(sol_exact[0] - 2.0) < 1e-12);
    assert(std::abs(sol_exact[1] - (-1.0)) < 1e-12);
    assert(std::abs(sol_exact[2] - 4.0) < 1e-12);

    std::cout << "[PASS] test_opt\n";
    return 0;
}
