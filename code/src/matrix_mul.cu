#include "matrix_mul.cuh"

__global__ void matrixMulCuda(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n && col < n) 
    {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k)
            sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

__global__ void matrixMulCudaSharedMem(const float *A, const float *B, float *C, int n, int tileSize) {
    extern __shared__ float sharedMem[];
    
    float* sharedA = sharedMem;
    float* sharedB = &sharedA[tileSize * tileSize];
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    float sum = 0.0f;

    int totalTiles = (n + tileSize - 1) / tileSize;
    for (int tile = 0; tile < totalTiles; ++tile) {
        if (row < n && (tile * tileSize + tx) < n) {
            sharedA[ty * tileSize + tx] = A[row * n + (tile * tileSize + tx)];
        } else {
            sharedA[ty * tileSize + tx] = 0.0f;
        }
        
        if (col < n && (tile * tileSize + ty) < n) {
            sharedB[ty * tileSize + tx] = B[(tile * tileSize + ty) * n + col];
        } else {
            sharedB[ty * tileSize + tx] = 0.0f;
        }
        
        __syncthreads();
        
        for (int k = 0; k < tileSize; ++k) {
            sum += sharedA[ty * tileSize + k] * sharedB[k * tileSize + tx];
        }
        
        __syncthreads();
    }
    
    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

void matrixMulCpu(const float *A, const float *B, float *C, int n)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k)
                sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

MatrixMulCpuBenchmark::MatrixMulCpuBenchmark(): Benchmark()
{}

MatrixMulCpuBenchmark::~MatrixMulCpuBenchmark()
{
    _freeMemory();
}

std::string MatrixMulCpuBenchmark::getName() const
{
    return "Matrix Multiplication (CPU)";
}

Error MatrixMulCpuBenchmark::routine()
{
    matrixMulCpu(_pMatA, _pMatB, _pMatResult, _dim);
    return OK;
}

Error MatrixMulCpuBenchmark::verifyRoutineResult() const
{
    for (int i = 0; i < _dim; ++i)
        for (int j = 0; j < _dim; ++j)
        {
            float expectedSum = 0.0f;
            for (int k = 0; k < _dim; ++k)
                expectedSum += _pMatA[i * _dim + k] * _pMatB[k * _dim + j];
            auto result = _pMatResult[i * _dim + j];
            if (fabs(result - expectedSum) > 1e-5)
                return VERIFICATION_FAIL;
        }
    return OK;
}

void MatrixMulCpuBenchmark::_allocateMemory()
{
    auto numElems = _dim * _dim;
    _pMatA      = new float[numElems];
    _pMatB      = new float[numElems];
    _pMatResult = new float[numElems];

    for (int i = 0; i < numElems; ++i)
    {
        _pMatA[i] = static_cast<float>(rand()) / RAND_MAX;
        _pMatB[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

void MatrixMulCpuBenchmark::_freeMemory()
{
    if (_pMatA)
    {
        delete[] _pMatA;
        _pMatA = nullptr;
    }
    if (_pMatB)
    {
        delete[] _pMatB;
        _pMatB = nullptr;
    }
    if (_pMatResult)
    {
        delete[] _pMatResult;
        _pMatResult = nullptr;
    }
}

MatrixMulCudaBenchmark::MatrixMulCudaBenchmark(int threadsPerBlock): Benchmark(), _threadsPerBlock(threadsPerBlock)
{}

MatrixMulCudaBenchmark::~MatrixMulCudaBenchmark()
{
    _freeMemory();
}

Error MatrixMulCudaBenchmark::verifyRoutineResult() const
{
    cudaMemcpy(_pHostMatResult, _pDeviceMatResult, _dim * _dim  * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < _dim; ++i)
        for (int j = 0; j < _dim; ++j)
        {
            float expectedSum = 0.0f;
            for (int k = 0; k < _dim; ++k)
                expectedSum += _pHostMatA[i * _dim + k] * _pHostMatB[k * _dim + j];
            auto result = _pHostMatResult[i * _dim + j];
            if (fabs(result - expectedSum) > 1e-3)
                return VERIFICATION_FAIL;
        }

    return OK;
}

void MatrixMulCudaBenchmark::_allocateMemory()
{
    auto numElems = _dim * _dim;
    auto numBytes = numElems * sizeof(float);
    cudaMallocHost(&_pHostMatA, numBytes);
    cudaMallocHost(&_pHostMatB, numBytes);
    cudaMallocHost(&_pHostMatResult, numBytes);
    cudaMalloc(&_pDeviceMatA, numBytes);
    cudaMalloc(&_pDeviceMatB, numBytes);
    cudaMalloc(&_pDeviceMatResult, numBytes);

    for (int i = 0; i < numElems; ++i)
    {
        _pHostMatA[i] = static_cast<float>(rand()) / RAND_MAX;
        _pHostMatB[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    cudaMemcpy(_pDeviceMatA, _pHostMatA, numBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(_pDeviceMatB, _pHostMatB, numBytes, cudaMemcpyHostToDevice);
}

void MatrixMulCudaBenchmark::_freeMemory()
{
    if (_pHostMatA) {
        cudaFreeHost(_pHostMatA);
        _pHostMatA = nullptr;
    }
    if (_pHostMatB) {
        cudaFreeHost(_pHostMatB);
        _pHostMatB = nullptr;
    }
    if (_pHostMatResult) {
        cudaFreeHost(_pHostMatResult);
        _pHostMatResult = nullptr;
    }

    if (_pDeviceMatA) {
        cudaFree(_pDeviceMatA);
        _pDeviceMatA = nullptr;
    }
    if (_pDeviceMatB) {
        cudaFree(_pDeviceMatB);
        _pDeviceMatB = nullptr;
    }
    if (_pDeviceMatResult) {
        cudaFree(_pDeviceMatResult);
        _pDeviceMatResult = nullptr;
    }
}

MatrixMulCudaBenchmarkKernel::MatrixMulCudaBenchmarkKernel(int threadsPerBlock): MatrixMulCudaBenchmark(threadsPerBlock)
{}

std::string MatrixMulCudaBenchmarkKernel::getName() const
{
    return "Matrix Multiplication (CUDA, Kernel only)";
}

Error MatrixMulCudaBenchmarkKernel::routine()
{
    int blocksPerGrid1d = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    dim3 threadsPerBlock(_threadsPerBlock, _threadsPerBlock);
    dim3 blocksPerGrid(blocksPerGrid1d, blocksPerGrid1d);

    matrixMulCuda<<<blocksPerGrid, threadsPerBlock>>>(_pDeviceMatA, _pDeviceMatB, _pDeviceMatResult, _dim);
    cudaDeviceSynchronize();

    return OK;
}

MatrixMulCudaBenchmarkTotal::MatrixMulCudaBenchmarkTotal(int threadsPerBlock): MatrixMulCudaBenchmark(threadsPerBlock)
{}

std::string MatrixMulCudaBenchmarkTotal::getName() const
{
    return "Matrix Multiplication (CUDA, Kernel + cudaMemcpy)";
}

Error MatrixMulCudaBenchmarkTotal::routine()
{
    int numBytes = _dim * _dim * sizeof(float);
    cudaMemcpy(_pDeviceMatA, _pHostMatA, numBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(_pDeviceMatB, _pHostMatB, numBytes, cudaMemcpyHostToDevice);

    int blocksPerGrid1d = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    dim3 threadsPerBlock(_threadsPerBlock, _threadsPerBlock);
    dim3 blocksPerGrid(blocksPerGrid1d, blocksPerGrid1d);

    matrixMulCuda<<<blocksPerGrid, threadsPerBlock>>>(_pDeviceMatA, _pDeviceMatB, _pDeviceMatResult, _dim);
    cudaDeviceSynchronize();

    cudaMemcpy(_pHostMatResult, _pDeviceMatResult, numBytes, cudaMemcpyDeviceToHost);

    return OK;
}

MatrixMulCudaSharedMemBenchmarkKernel::MatrixMulCudaSharedMemBenchmarkKernel(int threadsPerBlock): MatrixMulCudaBenchmark(threadsPerBlock)
{}

std::string MatrixMulCudaSharedMemBenchmarkKernel::getName() const
{
    return "Matrix Multiplication (CUDA with shared memory, Kernel only)";
}

Error MatrixMulCudaSharedMemBenchmarkKernel::routine()
{
    int blocksPerGrid1d = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    dim3 threadsPerBlock(_threadsPerBlock, _threadsPerBlock);
    dim3 blocksPerGrid(blocksPerGrid1d, blocksPerGrid1d);
    auto sharedMemSize = 2 * _threadsPerBlock * _threadsPerBlock * sizeof(float);

    matrixMulCudaSharedMem<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(_pDeviceMatA, _pDeviceMatB, _pDeviceMatResult, _dim, _threadsPerBlock);
    cudaDeviceSynchronize();

    return OK;
}

MatrixMulCudaSharedMemBenchmarkTotal::MatrixMulCudaSharedMemBenchmarkTotal(int threadsPerBlock): MatrixMulCudaBenchmark(threadsPerBlock)
{}

std::string MatrixMulCudaSharedMemBenchmarkTotal::getName() const
{
    return "Matrix Multiplication (CUDA with shared memory, Kernel + cudaMemCpy)";
}

Error MatrixMulCudaSharedMemBenchmarkTotal::routine()
{
    int numBytes = _dim * _dim * sizeof(float);
    cudaMemcpy(_pDeviceMatA, _pHostMatA, numBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(_pDeviceMatB, _pHostMatB, numBytes, cudaMemcpyHostToDevice);

    int blocksPerGrid1d = (_dim + _threadsPerBlock - 1) / _threadsPerBlock;
    dim3 threadsPerBlock(_threadsPerBlock, _threadsPerBlock);
    dim3 blocksPerGrid(blocksPerGrid1d, blocksPerGrid1d);
    auto sharedMemSize = 2 * _threadsPerBlock * _threadsPerBlock * sizeof(float);

    matrixMulCudaSharedMem<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(_pDeviceMatA, _pDeviceMatB, _pDeviceMatResult, _dim, _threadsPerBlock);
    cudaDeviceSynchronize();

    cudaMemcpy(_pHostMatResult, _pDeviceMatResult, numBytes, cudaMemcpyDeviceToHost);
    
    return OK;
}
