#include <iostream>
#include <vector>

#include "vector_add.cuh"
#include "matrix_mul.cuh"
#include "common.h"

constexpr int gRepeats = 10;

constexpr int gVecStartDim = 100'000;
constexpr int gVecEndDim   = 5'000'000;
constexpr int gVecDimStep  = 100'000;

constexpr int gMatStartDim    = 100;
constexpr int gMatEndDim      = 1'500;
constexpr int gMatDimStep     = 100;

constexpr int gMatCudaOnlyDimStep  = 500;
constexpr int gMatCudaOnlyStartDim = gMatEndDim + gMatCudaOnlyDimStep;
constexpr int gMatCudaOnlyEndDim   = 8'000;

int main(void)
{
    int error = Benchmark::writeCsv("vector.csv", gVecStartDim, gVecDimStep, gVecEndDim, gRepeats, getVectorBenchs());
    if (error)
        return error;

    error = Benchmark::writeCsv("matrix.csv", gMatStartDim, gMatDimStep, gMatEndDim, gRepeats, getMatrixBenchs());
    if (error)
        return error;
    
    return Benchmark::writeCsv("matrix-cuda-only.csv", gMatCudaOnlyStartDim, gMatCudaOnlyDimStep, gMatCudaOnlyEndDim, 
        gRepeats, getMatrixCudaOnlyBenchs());
}
