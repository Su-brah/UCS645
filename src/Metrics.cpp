#include "Metrics.h"

#include <fstream>

double computeSpeedup(double t1, double tp) {
    if (tp <= 1e-12) {
        return 0.0;
    }
    return t1 / tp;
}

double computeEfficiency(double speedup, int threads) {
    if (threads <= 0) {
        return 0.0;
    }
    return speedup / static_cast<double>(threads);
}

void writePerformanceCsv(
    const std::string& path,
    const std::vector<std::string>& lines
) {
    std::ofstream fout(path);
    if (!fout.is_open()) {
        return;
    }
    for (const auto& line : lines) {
        fout << line << "\n";
    }
}
