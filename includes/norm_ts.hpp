#include <cmath>
#include <cstddef>
#include <vector>


namespace btml {

double norm1(std::vector<double>& X)
{
	std::size_t n = X.size();
	double val = 0.0;
	for(std::size_t i = 0; i < n; i++)
	{
		val += std::abs(X[i]);
	}

	return val;
}


double norm2(std::vector<double>& X)
{
	std::size_t n = X.size();
	double val = 0.0;
	for(std::size_t i = 0; i < n; i++)
	{
		val += X[i]*X[i];
		val = std::sqrt(val);
	}

	return val;
}


double norminf(std::vector<double>& X)
{
	std::size_t n = X.size();
	double val = std::abs(X[0]);
	for(std::size_t i = 1; i < n; i++)
	{
		if(std::abs(X[i]) > val)
		{
			val = std::abs(X[i]);
		}
	}

	return val;
}

}
