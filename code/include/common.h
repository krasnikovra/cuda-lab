#ifndef COMMON_H
#define COMMON_H

#include <vector>
#include <memory>

enum Error
{
    OK = 0,
    VERIFICATION_FAIL,
    FAILED_TO_OPEN_FILE
};

class Benchmark;

std::vector<std::unique_ptr<Benchmark>> getVectorBenchs();
std::vector<std::unique_ptr<Benchmark>> getMatrixBenchs();
std::vector<std::unique_ptr<Benchmark>> getMatrixCudaOnlyBenchs();

#endif
