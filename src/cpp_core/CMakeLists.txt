cmake_minimum_required(VERSION 3.15)
project(gpucoord_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -Wall -Wextra")

# Threads (std::thread in the connection handshake).
find_package(Threads REQUIRED)

# pybind11: prefer the pip-installed copy so `pip install pybind11` is enough.
execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(PYBIND11_CMAKE_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 CONFIG REQUIRED)

# The native extension module.
pybind11_add_module(gpucoord_core
    src/ring_allreduce.cpp
    src/socket_util.cpp
    src/bindings.cpp)

target_include_directories(gpucoord_core PRIVATE include)
target_link_libraries(gpucoord_core PRIVATE Threads::Threads)
