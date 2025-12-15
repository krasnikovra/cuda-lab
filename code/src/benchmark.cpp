#include <chrono>
#include <iostream>
#include <fstream>

#include "benchmark.h"
#include "common.h"

constexpr double gMicroToMilli = 1e+3;

Error Benchmark::writeCsv(const std::string& filename, int startDim, int dimStep, int endDim, int repeats,
    const std::vector<std::unique_ptr<Benchmark>> &benchmarks)
{
    std::ofstream file(filename);
    if (!file.is_open())
        return FAILED_TO_OPEN_FILE;

    file << "dim\\time-ms";
    for (auto&& pBench : benchmarks)
    {
        file << ";" << pBench->getName();
    }
    file << std::endl;

    int dim = startDim;
    while (dim <= endDim)
    {
        std::cout << "Dim = " << dim << std::endl;
        file << dim;

        for (auto&& pBench : benchmarks)
        {
            pBench->setDim(dim);
            auto error = pBench->profile(repeats);
            if (error)
            {
                file.close();
                return error;
            }
            
            auto timeMs = pBench->getProfileTimeMs();
            auto name = pBench->getName();

            std::cout << name << ": " << timeMs << " ms." << std::endl;
            file << ";"  << timeMs;
        }

        file << std::endl;

        dim += dimStep;
    }

    return OK;
}

void Benchmark::setDim(int dim)
{
    _freeMemory();
    _dim = dim;
    _allocateMemory();
}

Error Benchmark::profile(int repeats)
{
#ifndef NDEBUG
    auto error = routine();
    if (error)
    {
        std::cerr << "[Benchmark]: Routine failed" << std::endl;
        return error;
    }

    error = verifyRoutineResult();
    if (error)
    {
        std::cerr << "[Benchmark]: Verification failed" << std::endl;
        return error;
    }
#else
    auto error = OK;
#endif

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < repeats; ++i) 
    {
        error = routine();
        if (error)
        {
            std::cerr << "[Benchmark]: Routine failed" << std::endl;
            return error;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto durationMicro = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    _timeMs = durationMicro.count() / gMicroToMilli / repeats;

    return OK;
}

double Benchmark::getProfileTimeMs() const
{
    return _timeMs;
}
