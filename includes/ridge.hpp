#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector> 
#include "opt_ts.hpp"

namespace btml {

class RidgeReg
{
private:
	std::vector<double> w_;
	double b_;
	double lambda_;
	double epsilon_;
	bool is_fitted = false;

public:
	explicit RidgeReg(double lambda = 1.0, double epsilon = 1e-6)
		: lambda_(lambda), epsilon_(epsilon) 
	{
		if(lambda_ < 0.0)
		{
			throw std::invalid_argument("Lambda must be positive");
		}
	}

	void fit(std::vector<std::vector<double>>& X, std::vector<double>& y)
	{
		if(X.empty() || X.size() != y.size())
		{
			throw std::invalid_argument("Invalid dataset dimensions.");
		}

		std::size_t m = X.size();
		std::size_t d = X[0].size();
		std::vector<double> theta_0(d + 1, 0.0);
		double lam = lambda_;       // because the lambda can't capture variables outside the function it is being defined inside

		if (d == 0)
		{
		    throw std::invalid_argument("Features cannot be empty.");
		}
		for (std::size_t i = 0; i < m; i++)
		{
		    if (X[i].size() != d)
		    {
			throw std::invalid_argument("Inconsistent feature dimensions across rows.");
		    }
		}

		auto cost = [&X, &y, m, d, lam](std::vector<double> theta)
		{
			double total_error = 0.0;
			double correction = 0.0;

			for(std::size_t i = 0; i < m; i++)
			{

				double pred = theta[d];           // this is the value of b, we initiatlize the predicted value with the value of b
				double error = 0;
				for(std::size_t j = 0; j < d; j++)
				{
					pred += (X[i][j]*theta[j]);	
				}

				error = pred - y[i];
				total_error += error*error;
			}

			for(std::size_t i = 0; i < d; i++)
			{
				correction += theta[i]*theta[i];
			}

			correction = (correction*lam)/2.0;
			total_error = total_error/(2.0*static_cast<double>(m));

			return total_error + correction;
		};
		
		std::vector<double> opt_theta = gr_d_batch_var_step(cost, theta_0, epsilon_);

		w_.resize(d);

		for(std::size_t i = 0; i < d; i++)
		{
			w_[i] = opt_theta[i];
		}

		b_ = opt_theta[d];
		is_fitted = true;
	}


	double predict(std::vector<double>& X)
	{
		if(!is_fitted)
		{
			throw std::logic_error("The linear regression model is not fitted, you should fit it before calling predict() method");
		}

		if(X.size() != w_.size())
		{
			throw std::invalid_argument("feature dimension mismatch.");
		}

		std::size_t d = w_.size();
		double pred = b_;

		for(std::size_t i = 0; i < d; i++)
		{
			pred += w_[i]*X[i];
		}

		return pred;
	}


	std::vector<double> predict(std::vector<std::vector<double>>& X)
	{
		std::size_t n = X.size();
		std::vector<double> preds(n);
		for(std::size_t i = 0; i < n; i++)
		{
			preds[i] = predict(X[i]);
		}

		return preds;
	}

	std::vector<double> weights()
	{
		return w_;
	}

	double bias()
	{
		return b_;
	}


};


} // namespace btml

