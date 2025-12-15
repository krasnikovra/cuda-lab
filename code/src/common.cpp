#include "common.h"
#include "vector_add.cuh"
#include "matrix_mul.cuh"

std::vector<std::unique_ptr<Benchmark>> getVectorBenchs()
{
    std::vector<std::unique_ptr<Benchmark>> benchs;
    benchs.push_back(std::make_unique<VectorAddCpuBenchmark >());
    benchs.push_back(std::make_unique<VectorAddCudaBenchmarkKernel>());
    benchs.push_back(std::make_unique<VectorAddCudaBenchmarkTotal>());

    return benchs;
}

std::vector<std::unique_ptr<Benchmark>> getMatrixBenchs()
{
    std::vector<std::unique_ptr<Benchmark>> benchs;
    benchs.push_back(std::make_unique<MatrixMulCpuBenchmark>());
    benchs.push_back(std::make_unique<MatrixMulCudaBenchmarkKernel>());
    benchs.push_back(std::make_unique<MatrixMulCudaBenchmarkTotal>());
    benchs.push_back(std::make_unique<MatrixMulCudaSharedMemBenchmarkKernel>());
    benchs.push_back(std::make_unique<MatrixMulCudaSharedMemBenchmarkTotal>());

    return benchs;
}

std::vector<std::unique_ptr<Benchmark>> getMatrixCudaOnlyBenchs()
{
    std::vector<std::unique_ptr<Benchmark>> benchs;
    benchs.push_back(std::make_unique<MatrixMulCudaBenchmarkKernel>());
    benchs.push_back(std::make_unique<MatrixMulCudaBenchmarkTotal>());
    benchs.push_back(std::make_unique<MatrixMulCudaSharedMemBenchmarkKernel>());
    benchs.push_back(std::make_unique<MatrixMulCudaSharedMemBenchmarkTotal>());

    return benchs;
}
