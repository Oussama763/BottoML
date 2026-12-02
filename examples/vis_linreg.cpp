#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "linreg.hpp"
#include "norm_ts.hpp"

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 1.2);

    const int n = 80;
    std::vector<std::vector<double>> X(n, std::vector<double>(1));
    std::vector<double> y(n);

    for (int i = 0; i < n; ++i) {
        double x_val = -5.0 + 10.0 * static_cast<double>(i) / (n - 1);
        X[i][0] = x_val;
        y[i] = 2.5 * x_val - 1.5 + noise(rng);
    }

    btml::LinearReg model(1e-7);
    model.fit(X, y);
    std::vector<double> y_pred = model.predict(X);

    // 1. Write whitespace-delimited data for gnuplot
    std::ofstream out("linreg.dat");
    for (int i = 0; i < n; ++i) {
        out << X[i][0] << " " << y[i] << " " << y_pred[i] << " " << (y[i] - y_pred[i]) << "\n";
    }
    out.close();

    // 2. Render directly to PNG via gnuplot pipe
    FILE* gp = popen("gnuplot", "w");
    if (!gp) {
        std::cerr << "Failed to open gnuplot\n";
        return 1;
    }

    fprintf(gp, "set terminal pngcairo size 1000,700 enhanced font 'Sans,12'\n");
    fprintf(gp, "set output 'assets/linreg_fit.png'\n");
    fprintf(gp, "set multiplot layout 2,1 title 'BottoML — Ordinary Least Squares (Armijo GD)' font ',14'\n");

    // Top plot: scatter + fitted line
    fprintf(gp, "set size 1.0, 0.72\n");
    fprintf(gp, "set origin 0.0, 0.28\n");
    fprintf(gp, "set grid lw 0.5 lc rgb '#dddddd'\n");
    fprintf(gp, "set ylabel 'y'\n");
    fprintf(gp, "plot 'linreg.dat' using 1:2 with points pt 7 ps 1.1 lc rgb '#0f52ba' title 'Noisy Samples', \\\n");
    fprintf(gp, "     'linreg.dat' using 1:3 with lines lw 2.5 lc rgb '#d9534f' title 'Fit: y = %.3fx + %.3f (MSE=%.3f)'\n",
            model.weights()[0], model.bias(), btml::mse(y, y_pred));

    // Bottom plot: residuals
    fprintf(gp, "set size 1.0, 0.28\n");
    fprintf(gp, "set origin 0.0, 0.0\n");
    fprintf(gp, "set xlabel 'x'\n");
    fprintf(gp, "set ylabel 'Residual'\n");
    fprintf(gp, "unset key\n");
    fprintf(gp, "plot 'linreg.dat' using 1:4 with impulses lw 1.2 lc rgb '#0f52ba', \\\n");
    fprintf(gp, "     0 with lines dt 2 lw 1 lc rgb '#444444'\n");

    fprintf(gp, "unset multiplot\n");
    pclose(gp);

    std::cout << "Generated assets/linreg_fit.png\n";
    return 0;
}
