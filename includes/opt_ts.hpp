#pragma once

#include <cstddef>
#include <cmath>
#include <vector>
#include "calc_ts.hpp"
#include "norm_ts.hpp"
//#include "linealg_ts.hpp"

namespace btml {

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
 * @brief Finds an approximate value for the minimum of a function (if exists) with vectorial values using the batch gradient descent algorithm.
 * 
 * @tparam InputFunc callable matching the signature `double(std::vector<double>)`
 * @param f the real function for which we want to find the min
 * @param x_0 the starting point of the algorithm
 * @param alpha the fixed step of the algorithm
 * @return an estimated value for the point where f reachs the minimum
 */
template <typename InputFunc>
std::vector<double> gr_d_batch(InputFunc f, std::vector<double> X_0, double alpha, double epsilon = 1e-6)
{
	std::size_t n = X_0.size();
	std::vector<double> appr_min(n);
	std::vector<double> grad = gradient(f, X_0);

	while(norminf(grad) > epsilon)
	{
		for(std::size_t i = 0; i < n; i++)
		{
			appr_min[i] -= alpha*grad[i];
		}
		
		grad = gradient(f, appr_min);
	}

	return appr_min;
}	



/*
 * @brief Finds an approximate value for the minimum of a function (if exists) with vectorial values using the batch gradient descent with variable step alpha.
 * 
 * @tparam InputFunc callable matching the signature `double(std::vector<double>)`
 * @param f the real function for which we want to find the min
 * @param x_0 the starting point of the algorithm
 * @return an estimated value for the point where f reachs the minimum
 */
template <typename InputFunc>
std::vector<double> gr_d_batch_var_step(InputFunc f, std::vector<double> X_0, double epsilon = 1e-6)
{
	int max_itr = 20000;
	int itr = 0;
	std::size_t n = X_0.size();
	std::vector<double> appr_min = X_0;
	std::vector<double> grad = gradient(f, X_0);
	double c = 1e-4;
	double r = 0.5;

	while(btml::norminf(grad) > epsilon && itr < max_itr)
	{
		double alpha = 1.0;
		int enter = 0;
		std::vector<double> X_trial = appr_min;
		while(alpha > 1e-16 && (enter == 0 || (f(X_trial) > f(appr_min) - c*alpha*btml::norm2(grad)*btml::norm2(grad))))
		{
			if(enter == 1)
			{
				alpha *= r;
			}

			for(std::size_t i = 0; i < n; i++)                          // in this loop we are using Armijo algorithm because it's
			{                                                           // safer and keeps the function from going up in the 
				X_trial[i] = appr_min[i] - alpha*grad[i];           // grad direction.
			}	
			
			enter = 1;
		}

		if(alpha <= 1e-16)
		{
			break;
		}

		appr_min.swap(X_trial);
		grad = gradient(f, appr_min);

		itr++;
	}

	return appr_min;
}

} // namespace btml


