#pragma once

#include "Types.h"

FitnessContext buildFitnessContext(const Dataset& dataset, double riskFreeAnnual);
double evaluateSharpe(const std::vector<double>& weights, const FitnessContext& ctx);
