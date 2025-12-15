#ifndef MATRIX_MUL_CUH
#define MATRIX_MUL_CUH

#include <cuda_runtime.h>
#include <string>

#include "benchmark.h"

__global__ void matrixMulCuda(const float *A, const float *B, float *C, int n);
__global__ void matrixMulCudaSharedMem(const float *A, const float *B, float *C, int n, int tileSize);
void matrixMulCpu(const float *A, const float *B, float *C, int n);

class MatrixMulCpuBenchmark : public Benchmark
{
public:
    explicit MatrixMulCpuBenchmark();
    virtual ~MatrixMulCpuBenchmark();

    virtual std::string getName() const override;

    virtual Error routine() override;
    virtual Error verifyRoutineResult() const override;
protected:
    virtual void _allocateMemory() override;
    virtual void _freeMemory() override;

    float *_pMatA      = nullptr;
    float *_pMatB      = nullptr;
    float *_pMatResult = nullptr;
};

class MatrixMulCudaBenchmark : public Benchmark
{
public:
    explicit MatrixMulCudaBenchmark(int threadsPerBlock);
    virtual ~MatrixMulCudaBenchmark();

    virtual std::string getName() const override = 0;

    virtual Error routine() override = 0;
    virtual Error verifyRoutineResult() const override;
protected:
    virtual void _allocateMemory() override;
    virtual void _freeMemory() override;

    float *_pHostMatA      = nullptr;
    float *_pHostMatB      = nullptr;
    float *_pHostMatResult = nullptr;

    float *_pDeviceMatA      = nullptr;
    float *_pDeviceMatB      = nullptr;
    float *_pDeviceMatResult = nullptr;

    int _threadsPerBlock;
};

class MatrixMulCudaBenchmarkKernel : public MatrixMulCudaBenchmark
{
public:
    explicit MatrixMulCudaBenchmarkKernel(int threadsPerBlock = 16);
    virtual ~MatrixMulCudaBenchmarkKernel() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

class MatrixMulCudaBenchmarkTotal : public MatrixMulCudaBenchmark
{
public:
    explicit MatrixMulCudaBenchmarkTotal(int threadsPerBlock = 16);
    virtual ~MatrixMulCudaBenchmarkTotal() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

class MatrixMulCudaSharedMemBenchmarkKernel : public MatrixMulCudaBenchmark
{
public:
    explicit MatrixMulCudaSharedMemBenchmarkKernel(int threadsPerBlock = 16);
    virtual ~MatrixMulCudaSharedMemBenchmarkKernel() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

class MatrixMulCudaSharedMemBenchmarkTotal : public MatrixMulCudaBenchmark
{
public:
    explicit MatrixMulCudaSharedMemBenchmarkTotal(int threadsPerBlock = 16);
    virtual ~MatrixMulCudaSharedMemBenchmarkTotal() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

#endif
