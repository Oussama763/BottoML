cmake_minimum_required(VERSION 3.20)
project(num_opt LANGUAGES CXX)

# Use C++20 and export compile_commands.json for clangd LSP
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Define the executable
add_executable(app src/test.cpp)

# Point the compiler to your headers folder
target_include_directories(app PRIVATE includes)

# Enable strict compiler warnings to catch numerical/scope bugs early
target_compile_options(app PRIVATE -Wall -Wextra -Wpedantic)
