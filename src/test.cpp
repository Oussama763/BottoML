#include <iostream>
#include "../includes/math_funcs.hpp"


auto f = [](double x)
{
	return (x-1)*(x-1);
};

int main()
{
	std::cout << func_min(f, 2.0);
	return 0;
}
