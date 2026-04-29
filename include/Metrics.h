#pragma once

#include <string>
#include <vector>

double computeSpeedup(double t1, double tp);
double computeEfficiency(double speedup, int threads);
void writePerformanceCsv(
    const std::string& path,
    const std::vector<std::string>& lines
);
