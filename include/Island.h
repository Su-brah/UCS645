#pragma once

#include "Types.h"

#include <random>
#include <vector>

class Island {
public:
    Island(
        int populationSize,
        int numAssets,
        double mutationRate,
        double mutationStdDev,
        int elitismCount,
        unsigned int seed
    );

    void initialize();
    void evolveOneGeneration(const FitnessContext& ctx, int fitnessThreads);
    void evaluateOnly(const FitnessContext& ctx, int fitnessThreads);
    std::vector<Individual> getElites(int count) const;
    void replaceWorst(const std::vector<Individual>& migrants);
    const Individual& bestIndividual() const;

private:
    int populationSize_;
    int numAssets_;
    double mutationRate_;
    double mutationStdDev_;
    int elitismCount_;
    std::mt19937 rng_;
    std::vector<Individual> population_;

    Individual randomIndividual();
    void normalize(std::vector<double>& weights);
    void evaluatePopulation(const FitnessContext& ctx, int fitnessThreads);
    int tournamentSelect();
    Individual crossover(const Individual& a, const Individual& b);
    void mutate(Individual& ind);
};
