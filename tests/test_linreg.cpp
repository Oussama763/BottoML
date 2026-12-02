#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "linreg.hpp"
#include "norm_ts.hpp"

// Helper to verify that an expression throws a specific exception type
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
    double tol = 1e-4;

    // 1. Multivariable recovery: y = 3.0 * x_1 - 2.0 * x_2 + 5.0
    {
        std::vector<std::vector<double>> X = {
            {1.0, 2.0},
            {2.0, 1.0},
            {3.0, 4.0},
            {4.0, 3.0}
        };
        std::vector<double> y = {4.0, 9.0, 6.0, 11.0};

        btml::LinearReg model(1e-10);
        model.fit(X, y);

        assert(model.weights().size() == 2);
	std::cout << "w=" << model.weights()[0] << " b=" << model.bias() << "\n";
        assert(std::abs(model.weights()[0] - 3.0) < tol);
        assert(std::abs(model.weights()[1] - (-2.0)) < tol);
        assert(std::abs(model.bias() - 5.0) < tol);

        std::vector<double> preds = model.predict(X);
        assert(btml::mse(y, preds) < 1e-8);

        // Generalization check on unseen test points
        std::vector<std::vector<double>> X_test = {{0.0, 0.0}, {5.0, 2.0}};
        std::vector<double> y_test_pred = model.predict(X_test);
        assert(std::abs(y_test_pred[0] - 5.0) < tol);
        assert(std::abs(y_test_pred[1] - 16.0) < tol);
    }

    // 2. Single-feature (1D) recovery: y = -4.5 * x + 1.25
    {
        std::vector<std::vector<double>> X = {{-2.0}, {0.0}, {2.0}, {4.0}};
        std::vector<double> y = {10.25, 1.25, -7.75, -16.75};

        btml::LinearReg model(1e-7);
        model.fit(X, y);

        assert(model.weights().size() == 1);
        assert(std::abs(model.weights()[0] - (-4.5)) < tol);
        assert(std::abs(model.bias() - 1.25) < tol);
    }

    // 3. Origin-passing line (zero bias): y = 2.0 * x_1 + 7.0 * x_2
    {
        std::vector<std::vector<double>> X = {
            {1.0, 0.0},
            {0.0, 1.0},
            {2.0, 3.0},
            {-1.0, 2.0}
        };
        std::vector<double> y = {2.0, 7.0, 25.0, 12.0};

        btml::LinearReg model(1e-7);
        model.fit(X, y);

        assert(std::abs(model.weights()[0] - 2.0) < tol);
        assert(std::abs(model.weights()[1] - 7.0) < tol);
        assert(std::abs(model.bias()) < tol);
    }

    // 4. Refitting resets state cleanly across different feature dimensions
    {
        btml::LinearReg model(1e-7);
        std::vector<std::vector<double>> X1 = {{1.0, 2.0}, {3.0, 4.0}};
        std::vector<double> y1 = {5.0, 11.0};
        model.fit(X1, y1);
        assert(model.weights().size() == 2);

        // Refit on 1D problem: y = 10.0 * x - 3.0
        std::vector<std::vector<double>> X2 = {{1.0}, {2.0}, {3.0}};
        std::vector<double> y2 = {7.0, 17.0, 27.0};
        model.fit(X2, y2);
        assert(model.weights().size() == 1);
        assert(std::abs(model.weights()[0] - 10.0) < tol);
        assert(std::abs(model.bias() - (-3.0)) < tol);
    }

    // 5. Edge cases & exception contracts
    {
        btml::LinearReg model;

        // Empty dataset throws std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> empty_X = {};
            std::vector<double> empty_y = {};
            model.fit(empty_X, empty_y);
        });

        // Mismatched X rows and y length throws std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> bad_X = {{1.0}, {2.0}};
            std::vector<double> bad_y = {1.0};
            model.fit(bad_X, bad_y);
        });

        // Jagged rows in X throw std::invalid_argument
        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> jagged_X = {{1.0, 2.0}, {3.0}};
            std::vector<double> y_ok = {1.0, 2.0};
            model.fit(jagged_X, y_ok);
        });

        // Wrong feature dimension in predict throws std::invalid_argument
        std::vector<std::vector<double>> valid_X = {{1.0, 2.0}, {2.0, 3.0}};
        std::vector<double> valid_y = {3.0, 5.0};
        model.fit(valid_X, valid_y);

        assert_throws<std::invalid_argument>([&]() {
            std::vector<std::vector<double>> wrong_dim_X = {{1.0, 2.0, 3.0}};
            model.predict(wrong_dim_X);
        });
    }

    std::cout << "[PASS] test_linreg\n";
    return 0;
}
