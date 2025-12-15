#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <string>
#include <vector>
#include <memory>
#include "common.h"

class Benchmark
{
public:
    static Error writeCsv(const std::string& filename, int startDim, int dimStep, int endDim, int repeats,
        const std::vector<std::unique_ptr<Benchmark>> &benchmarks);

    explicit Benchmark() = default;
    virtual ~Benchmark() = default;

    virtual std::string getName() const = 0;

    virtual Error routine() = 0;
    virtual Error verifyRoutineResult() const = 0;

    void setDim(int dim);

    Error profile(int repeats = 10);
    double getProfileTimeMs() const;
protected:
    virtual void _allocateMemory() = 0;
    virtual void _freeMemory() = 0;

    int _dim = 0;
private:
    double _timeMs = -1.0;
};

#endif
