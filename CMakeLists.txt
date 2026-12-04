cmake_minimum_required(VERSION 3.16)
project(BottoML LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Header-only library target
add_library(bottoml INTERFACE)
target_include_directories(bottoml INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/includes)

# Enable CTest
enable_testing()

# Helper macro to register each test file
function(add_btml_test test_name test_src)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE bottoml)
    target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

add_btml_test(test_opt tests/test_opt.cpp)
add_btml_test(test_linreg tests/test_linreg.cpp)

add_executable(vis_linreg examples/vis_linreg.cpp)
target_include_directories(vis_linreg PRIVATE includes)

add_btml_test(test_ridge tests/test_ridge.cpp)
