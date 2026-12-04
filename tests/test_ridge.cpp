#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "linreg.hpp"
#include "norm_ts.hpp"
#include "ridge.hpp"

template <typename ExceptionType, typename Func>
void assert_throws(Func fn) {
    bool caught = false;
    try {
        fn();
    } catch (ExceptionType&) {
        caught = true;
    }
    assert(caught);
}

int main() {
    const double tol = 1e-4;

    // 1. Zero regularization (lambda = 0.0) matches OLS LinearReg
    {
        std::vector<std::vector<double>> X = {
            {1.0, 2.0},
            {2.0, 1.0},
            {3.0, 4.0},
            {4.0, 3.0}
        };
        std::vector<double> y = {4.0, 9.0, 6.0, 11.0};

        btml::LinearReg ols(1e-8);
        btml::RidgeReg ridge(0.0, 1e-8);

        ols.fit(X, y);
        ridge.fit(X, y);

        assert(std::abs(ridge.weights()[0] - ols.weights()[0]) < tol);
        assert(std::abs(ridge.weights()[1] - ols.weights()[1]) < tol);
        assert(std::abs(ridge.bias() - ols.bias()) < tol);
    }

    // 2. Exact closed-form 1D verification
    // For centered X = {-2, -1, 1, 2} (m = 4, sum(x^2) = 10) and y = 4*x + 3:
    // J(w, b) = (1 / 2m) * sum((w*x_i + b - y_i)^2) + (lambda / 2) * w^2
    // Analytical optimum: w* = sum(x_i * y_i) / (sum(x_i^2) + m * lambda), b* = mean(y)
    {
        std::vector<std::vector<double>> X = {{-2.0}, {-1.0}, {1.0}, {2.0}};
        std::vector<double> y = {-5.0, -1.0, 7.0, 11.0}; // 4*x + 3
        const double lambda = 1.5;

        btml::RidgeReg model(lambda, 1e-8);
        model.fit(X, y);

        // sum(x*y) = (-2)(-5) + (-1)(-1) + (1)(7) + (2)(11) = 40
        // denom = 10 + 4 * 1.5 = 16 -> w* = 40 / 16 = 2.5, b* = 3.0
        const double expected_w = 2.5;
        const double expected_b = 3.0;

        assert(std::abs(model.weights()[0] - expected_w) < tol);
        assert(std::abs(model.bias() - expected_b) < tol);
    }

    // 3. Monotonic L2 weight shrinkage & exact unpenalized bias optimality
    {
        std::vector<std::vector<double>> X = {
            {1.0, -1.0},
            {2.0,  0.5},
            {3.0, -2.0},
            {4.0,  1.5}
        };
        std::vector<double> y = {12.0, 14.5, 19.0, 18.5};

        btml::RidgeReg r_small(0.01, 1e-7);
        btml::RidgeReg r_med(1.0, 1e-7);
        btml::RidgeReg r_large(10.0, 1e-7);

        r_small.fit(X, y);
        r_med.fit(X, y);
        r_large.fit(X, y);

        std::vector<double> w_small = r_small.weights();
        std::vector<double> w_med = r_med.weights();
        std::vector<double> w_large = r_large.weights();

        assert(btml::norm2(w_large) < btml::norm2(w_med));
        assert(btml::norm2(w_med) < btml::norm2(w_small));

        // First-order optimality condition for unpenalized bias: mean(X * w + b) == mean(y)
        const double mean_x0 = (1.0 + 2.0 + 3.0 + 4.0) / 4.0;   // 2.5
        const double mean_x1 = (-1.0 + 0.5 - 2.0 + 1.5) / 4.0;  // -0.25
        const double implied_y_mean = r_large.bias()
                                    + mean_x0 * r_large.weights()[0]
                                    + mean_x1 * r_large.weights()[1];
        assert(std::abs(implied_y_mean - 16.0) < tol);
    }

    // 4. Collinear features stability (x_2 = x_1)
    // True relationship: y = 4.0 * x_1 + 1.0 (equivalently 2*x_1 + 2*x_2 + 1)
    // L2 penalty splits weight symmetrically across identical features: w_0 == w_1 == 2.0 (for small lambda)
    {
        std::vector<std::vector<double>> X = {
            {-2.0, -2.0},
            {-1.0, -1.0},
            { 1.0,  1.0},
            { 2.0,  2.0}
        };
        std::vector<double> y = {-7.0, -3.0, 5.0, 9.0};

        btml::RidgeReg model(1e-4, 1e-8);
        model.fit(X, y);

        assert(std::abs(model.weights()[0] - model.weights()[1]) < tol);
        assert(std::abs(model.weights()[0] - 2.0) < 1e-3);
        assert(std::abs(model.bias() - 1.0) < tol);
    }

    // 5. Exception contracts & state checks
    {
        // Negative lambda throws std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            btml::RidgeReg bad_model(-0.5);
        });

        btml::RidgeReg model(1.0);

        // Predicting before fit throws std::logic_error
        assert_throws<std::logic_error>([&]() {
            std::vector<double> x = {1.0, 2.0};
            model.predict(x);
        });

        // Empty dataset throws std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> empty_X = {};
            std::vector<double> empty_y = {};
            model.fit(empty_X, empty_y);
        });

        // Jagged rows throw std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> jagged_X = {{1.0, 2.0}, {3.0}};
            std::vector<double> y_ok = {1.0, 2.0};
            model.fit(jagged_X, y_ok);
        });

        // Feature dimension mismatch in predict throws std::invalid_argument
        std::vector<std::vector<double>> valid_X = {{1.0, 2.0}, {3.0, 4.0}};
        std::vector<double> valid_y = {3.0, 7.0};
        model.fit(valid_X, valid_y);

        assert_throws<std::invalid_argument>([&]() {
            std::vector<double> wrong_x = {1.0};
            model.predict(wrong_x);
        });
    }

    std::cout << "[PASS] test_ridge\n";
    return 0;
}
