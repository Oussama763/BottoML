#pragma once

#include <cstddef>
//#include <iostream>
//#include <cmath>
#include <vector>

namespace btml {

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


template <typename InputFunc>
std::vector<double> gradient(InputFunc f, std::vector<double>& X, double h = 1e-6)
{
	std::size_t n = X.size();
	std::vector<double> grad(n);

	for(std::size_t i = 0; i < n; ++i)
	{
		double Xi_original = X[i];

		auto fi = [&](double t)      // defining a lambda that has only one variable component.
		{                            // fi : t |-----> f(x1,...,x(i-1), t, x(i+1),..., xn)

			X[i] = t;
			return f(X);
		};
		
		grad[i] = deriv(fi, Xi_original, h);
		X[i] = Xi_original;
	}

	return grad;
}

}
