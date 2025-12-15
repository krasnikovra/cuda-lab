#ifndef VECTOR_ADD_CUH
#define VECTOR_ADD_CUH

#include <cuda_runtime.h>
#include "benchmark.h"

__global__ void vectorAddCuda(const float *a, const float *b, float *c, int n);
void vectorAddCpu(const float *a, const float *b, float *c, int n);

class VectorAddCpuBenchmark : public Benchmark
{
public:
    explicit VectorAddCpuBenchmark();
    virtual ~VectorAddCpuBenchmark();

    virtual std::string getName() const override;

    virtual Error routine() override;
    virtual Error verifyRoutineResult() const override;
protected:
    virtual void _allocateMemory() override;
    virtual void _freeMemory() override;

    float *_pVecA      = nullptr;
    float *_pVecB      = nullptr;
    float *_pVecResult = nullptr;
};

class VectorAddCudaBenchmark : public Benchmark
{
public:
    explicit VectorAddCudaBenchmark(int threadsPerBlock = 128);
    virtual ~VectorAddCudaBenchmark();

    virtual std::string getName() const override = 0;

    virtual Error routine() override = 0;
    virtual Error verifyRoutineResult() const override;
protected:
    virtual void _allocateMemory() override;
    virtual void _freeMemory() override;

    float *_pHostVecA      = nullptr;
    float *_pHostVecB      = nullptr;
    float *_pHostVecResult = nullptr;

    float *_pDeviceVecA      = nullptr;
    float *_pDeviceVecB      = nullptr;
    float *_pDeviceVecResult = nullptr;

    const float _threadsPerBlock;
};

class VectorAddCudaBenchmarkKernel : public VectorAddCudaBenchmark
{
public:
    explicit VectorAddCudaBenchmarkKernel(int threadsPerBlock = 128);
    virtual ~VectorAddCudaBenchmarkKernel() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

class VectorAddCudaBenchmarkTotal : public VectorAddCudaBenchmark
{
public:
    explicit VectorAddCudaBenchmarkTotal(int threadsPerBlock = 128);
    virtual ~VectorAddCudaBenchmarkTotal() = default;

    virtual std::string getName() const override;

    virtual Error routine() override;
};

#endif
