#include <cstddef>
#include <vector>


namespace btml {

std::vector<double> scalar_multip(double alpha, std::vector<double>& X)
{
	std::size_t n = X.size();
	std::vector<double> alphaX(n);

	for(std::size_t i = 0; i < n; i++)
	{
		alphaX[i] = alpha*X[i];
	}

	return alphaX;
}



std::vector<double> vector_add(std::vector<double>& X, std::vector<double>& Y)
{
	std::size_t n = X.size();
	std::vector<double> vector_sum(n);

	for(std::size_t i = 0; i < n; i++)
	{
		vector_sum[i] = X[i] + Y[i];
	}

	return vector_sum;
}

}
