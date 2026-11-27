#pragma once

#include <iostream>
#include <cmath>
#include <vector>

template <typename RealFunc>
double deriv(RealFunc f, double x, double h = 1e-6)
{
	return (f(x + h) - f(x - h))/(2.0*h);
}


template <typename RealFunc>
double sec_deriv(RealFunc f, double x, double h = 1e-4)
{
	return (f(x + h) + f(x - h) - 2*f(x))/(h*h);
}

/*
 * @brief Finds an approximate value for the minimum of a function (if exists) with real values. we use Newton-Raphson algorithm.
 * 
 * @tparam RealFunc callable matching the signature `double(double)`
 * @param f the real function for which we want to find the min
 * @param x_0 the starting point of the algorithm
 * @return an estimated value for the point where f reachs the minimum
 */
template <typename RealFunc>
double func_min(RealFunc f, double x_0, double epsilon = 1e-8)
{
	double x_k = x_0;
	double delta_k = deriv(f, x_k)/sec_deriv(f, x_k);
	double x_k1 = x_k - delta_k;
	while(std::abs(delta_k) > epsilon)
	{
		x_k = x_k1;
		delta_k = deriv(f, x_k)/sec_deriv(f, x_k);
		x_k1 = x_k - delta_k;
	}

	return x_k1;
}


/*
 * @brief Finds an approximate value for the minimum of a function (if exists) with vectorial values.
 * 
 * @tparam InputFunc callable matching the signature `double(double)`
 * @param f the real function for which we want to find the min
 * @param x_0 the starting point of the algorithm
 * @return an estimated value for the point where f reachs the minimum
 */
template <typename InputFunc>
std::vector<double> grad_descent(InputFunc f, std::vector<double>& X_0, double epsilon = 1e-4);	
