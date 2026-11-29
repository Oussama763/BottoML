#include <iostream>
#include <vector>
#include "opt_ts.hpp"


auto f = [](std::vector<double> X)
{
	return (X[0] - 1)*(X[0] - 1) + (X[1] - 1)*(X[1] - 1);
};

int main()
{
	std::vector<double> X_0 = {2.0, 2.0};
	std::vector<double> grad = btml::gr_d_batch_var_step(f, X_0);
	std::cout << grad[0] << "          " << grad[1];
	return 0;
}
