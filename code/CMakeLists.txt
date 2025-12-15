cmake_minimum_required(VERSION 3.18)
set(PROJECT_NAME cuda-lab)
project(${PROJECT_NAME} LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include $ENV{CUDA_PATH}/include)

set(SOURCES src/vector_add.cu
            src/matrix_mul.cu
            src/benchmark.cpp
            src/common.cpp)
set(SOURCE_MAIN src/main.cpp)

add_executable(${PROJECT_NAME} ${SOURCES} ${SOURCE_MAIN})
target_link_libraries(${PROJECT_NAME} cudart)
