#include <random>

#include "common.h"
#include "vector_add.cuh"

__global__ void vectorAddCuda(const float *a, const float *b, float *c, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

void vectorAddCpu(const float *a, const float *b, float *c, int n)
{
    for (int i = 0; i < n; ++i)
        c[i] = a[i] + b[i];
}

VectorAddCpuBenchmark::VectorAddCpuBenchmark(): Benchmark()
{}

VectorAddCpuBenchmark::~VectorAddCpuBenchmark()
{
    _freeMemory();
}

std::string VectorAddCpuBenchmark::getName() const
{
    return "Vector Add (CPU)";
}

Error VectorAddCpuBenchmark::routine()
{
    vectorAddCpu(_pVecA, _pVecB, _pVecResult, _dim);
    return OK;
}

Error VectorAddCpuBenchmark::verifyRoutineResult() const
{
    for (int i = 0; i < _dim; ++i)
    {
        auto expected = _pVecA[i] + _pVecB[i];
        auto result = _pVecResult[i];
        if (fabs(result - expected) > 1e-5)
            return VERIFICATION_FAIL;
    }
    return OK;
}

void VectorAddCpuBenchmark::_allocateMemory()
{
    _pVecA      = new float[_dim];
    _pVecB      = new float[_dim];
    _pVecResult = new float[_dim];

    for (int i = 0; i < _dim; ++i)
    {
        _pVecA[i] = static_cast<float>(rand()) / RAND_MAX;
        _pVecB[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

void VectorAddCpuBenchmark::_freeMemory()
{
    if (_pVecA)
    {
        delete[] _pVecA;
        _pVecA = nullptr;
    }
    if (_pVecB)
    {
        delete[] _pVecB;
        _pVecB = nullptr;
    }
    if (_pVecResult)
    {
        delete[] _pVecResult;
        _pVecResult = nullptr;
    }
}

VectorAddCudaBenchmark::VectorAddCudaBenchmark(int threadsPerBlock): Benchmark(), _threadsPerBlock(threadsPerBlock)
{}

VectorAddCudaBenchmark::~VectorAddCudaBenchmark()
{
    _freeMemory();
}

Error VectorAddCudaBenchmark::verifyRoutineResult() const
{
    cudaMemcpy(_pHostVecResult, _pDeviceVecResult, _dim * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < _dim; ++i)
    {
        auto expected = _pHostVecA[i] + _pHostVecB[i];
        auto result = _pHostVecResult[i];
        if (fabs(result - expected) > 1e-5)
            return VERIFICATION_FAIL;
    }

    return OK;
}

void VectorAddCudaBenchmark::_allocateMemory()
{
    auto numBytes = _dim * sizeof(float);
    cudaMallocHost(&_pHostVecA, numBytes);
    cudaMallocHost(&_pHostVecB, numBytes);
    cudaMallocHost(&_pHostVecResult, numBytes);
    cudaMalloc(&_pDeviceVecA, numBytes);
    cudaMalloc(&_pDeviceVecB, numBytes);
    cudaMalloc(&_pDeviceVecResult, numBytes);

    for (int i = 0; i < _dim; ++i)
    {
        _pHostVecA[i] = static_cast<float>(rand()) / RAND_MAX;
        _pHostVecB[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    cudaMemcpy(_pDeviceVecA, _pHostVecA, numBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(_pDeviceVecB, _pHostVecB, numBytes, cudaMemcpyHostToDevice);
}

void VectorAddCudaBenchmark::_freeMemory()
{
    if (_pHostVecA) {
        cudaFreeHost(_pHostVecA);
        _pHostVecA = nullptr;
    }
    if (_pHostVecB) {
        cudaFreeHost(_pHostVecB);
        _pHostVecB = nullptr;
    }
    if (_pHostVecResult) {
        cudaFreeHost(_pHostVecResult);
        _pHostVecResult = nullptr;
    }

    if (_pDeviceVecA) {
        cudaFree(_pDeviceVecA);
        _pDeviceVecA = nullptr;
    }
    if (_pDeviceVecB) {
        cudaFree(_pDeviceVecB);
        _pDeviceVecB = nullptr;
    }
    if (_pDeviceVecResult) {
        cudaFree(_pDeviceVecResult);
        _pDeviceVecResult = nullptr;
    }
}

VectorAddCudaBenchmarkKernel::VectorAddCudaBenchmarkKernel(int threadsPerBlock): VectorAddCudaBenchmark(threadsPerBlock)
{}

std::string VectorAddCudaBenchmarkKernel::getName() const
{
    return "Vector Add (CUDA, Kernel only)";
}

Error VectorAddCudaBenchmarkKernel::routine()
{
    int blocksPerGrid = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    vectorAddCuda<<<blocksPerGrid, _threadsPerBlock>>>(_pDeviceVecA, _pDeviceVecB, _pDeviceVecResult, _dim);
    cudaDeviceSynchronize();
    return OK;
}

VectorAddCudaBenchmarkTotal::VectorAddCudaBenchmarkTotal(int threadsPerBlock): VectorAddCudaBenchmark(threadsPerBlock)
{}

std::string VectorAddCudaBenchmarkTotal::getName() const
{
    return "Vector Add (CUDA, Kernel + cudaMemcpy)";
}

Error VectorAddCudaBenchmarkTotal::routine()
{
    auto numBytes = _dim * sizeof(float);
    cudaMemcpy(_pDeviceVecA, _pHostVecA, numBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(_pDeviceVecB, _pHostVecB, numBytes, cudaMemcpyHostToDevice);

    int blocksPerGrid = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    vectorAddCuda<<<blocksPerGrid, _threadsPerBlock>>>(_pDeviceVecA, _pDeviceVecB, _pDeviceVecResult, _dim);
    cudaDeviceSynchronize();

    cudaMemcpy(_pHostVecResult, _pDeviceVecResult, _dim * sizeof(float), cudaMemcpyDeviceToHost);
    return OK;
}
