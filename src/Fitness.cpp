#include "Fitness.h"

#include <cmath>
#include <stdexcept>

FitnessContext buildFitnessContext(const Dataset& dataset, double riskFreeAnnual) {
    if (dataset.returnsMatrix.empty()) {
        throw std::runtime_error("Empty returns matrix.");
    }
    const int t = static_cast<int>(dataset.returnsMatrix.size());
    const int n = static_cast<int>(dataset.returnsMatrix[0].size());
    if (t < 2 || n < 2) {
        throw std::runtime_error("Need at least 2 assets and 2 observations.");
    }

    FitnessContext ctx;
    ctx.meanReturns.assign(n, 0.0);
    ctx.covariance.assign(n, std::vector<double>(n, 0.0));
    ctx.riskFreeDaily = std::pow(1.0 + riskFreeAnnual, 1.0 / 252.0) - 1.0;

    for (int i = 0; i < t; ++i) {
        for (int j = 0; j < n; ++j) {
            ctx.meanReturns[j] += dataset.returnsMatrix[i][j];
        }
    }
    for (int j = 0; j < n; ++j) {
        ctx.meanReturns[j] /= static_cast<double>(t);
    }

    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < t; ++k) {
                const double di = dataset.returnsMatrix[k][i] - ctx.meanReturns[i];
                const double dj = dataset.returnsMatrix[k][j] - ctx.meanReturns[j];
                sum += di * dj;
            }
            const double cov = sum / static_cast<double>(t - 1);
            ctx.covariance[i][j] = cov;
            ctx.covariance[j][i] = cov;
        }
    }

    return ctx;
}

double evaluateSharpe(const std::vector<double>& weights, const FitnessContext& ctx) {
    const int n = static_cast<int>(weights.size());
    if (n == 0 || n != static_cast<int>(ctx.meanReturns.size())) {
        return -1e18;
    }

    double rp = 0.0;
    for (int i = 0; i < n; ++i) {
        rp += weights[i] * ctx.meanReturns[i];
    }

    double variance = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            variance += weights[i] * ctx.covariance[i][j] * weights[j];
        }
    }
    if (variance <= 1e-14) {
        return -1e18;
    }

    const double sigma = std::sqrt(variance);
    return (rp - ctx.riskFreeDaily) / sigma;
}
