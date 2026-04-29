#pragma once

#include <string>
#include <vector>

struct Dataset {
    std::vector<std::string> symbols;
    std::vector<std::string> dates;
    std::vector<std::vector<double>> returnsMatrix;
};

struct FitnessContext {
    std::vector<double> meanReturns;
    std::vector<std::vector<double>> covariance;
    double riskFreeDaily = 0.0;
};

struct Individual {
    std::vector<double> weights;
    double fitness = -1e18;
};

enum class TopologyType {
    Ring,
    Star
};

struct RunResult {
    TopologyType topology = TopologyType::Ring;
    int threads = 1;
    int trial = 0;
    double bestSharpe = -1e18;
    double runtimeSeconds = 0.0;
    std::vector<double> bestByGeneration;
};
