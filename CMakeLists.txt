cmake_minimum_required(VERSION 3.16)
project(doa_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(doa_estimator src/doa_estimator.cpp)

if(MSVC)
    target_compile_options(doa_estimator PRIVATE /O2)
else()
    target_compile_options(doa_estimator PRIVATE -O2)
endif()
