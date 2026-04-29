#include "Island.h"

#include "Fitness.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <omp.h>

Island::Island(
    int populationSize,
    int numAssets,
    double mutationRate,
    double mutationStdDev,
    int elitismCount,
    unsigned int seed
)
    : populationSize_(populationSize),
      numAssets_(numAssets),
      mutationRate_(mutationRate),
      mutationStdDev_(mutationStdDev),
      elitismCount_(elitismCount),
      rng_(seed) {}

void Island::initialize() {
    population_.clear();
    population_.reserve(populationSize_);
    for (int i = 0; i < populationSize_; ++i) {
        population_.push_back(randomIndividual());
    }
}

Individual Island::randomIndividual() {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    Individual ind;
    ind.weights.resize(numAssets_);
    for (int i = 0; i < numAssets_; ++i) {
        ind.weights[i] = dist(rng_);
    }
    normalize(ind.weights);
    ind.fitness = -1e18;
    return ind;
}

void Island::normalize(std::vector<double>& weights) {
    for (double& w : weights) {
        if (w < 0.0) {
            w = 0.0;
        }
    }
    const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    if (sum <= 1e-14) {
        const double v = 1.0 / static_cast<double>(weights.size());
        for (double& w : weights) {
            w = v;
        }
        return;
    }
    for (double& w : weights) {
        w /= sum;
    }
}

void Island::evaluatePopulation(const FitnessContext& ctx, int fitnessThreads) {
    #pragma omp parallel for num_threads(fitnessThreads) schedule(static)
    for (int i = 0; i < static_cast<int>(population_.size()); ++i) {
        population_[i].fitness = evaluateSharpe(population_[i].weights, ctx);
    }
}

int Island::tournamentSelect() {
    std::uniform_int_distribution<int> idxDist(0, populationSize_ - 1);
    const int a = idxDist(rng_);
    const int b = idxDist(rng_);
    return (population_[a].fitness > population_[b].fitness) ? a : b;
}

Individual Island::crossover(const Individual& a, const Individual& b) {
    std::uniform_real_distribution<double> alphaDist(0.0, 1.0);
    const double alpha = alphaDist(rng_);

    Individual child;
    child.weights.resize(numAssets_);
    for (int i = 0; i < numAssets_; ++i) {
        child.weights[i] = alpha * a.weights[i] + (1.0 - alpha) * b.weights[i];
    }
    normalize(child.weights);
    child.fitness = -1e18;
    return child;
}

void Island::mutate(Individual& ind) {
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, mutationStdDev_);
    for (double& w : ind.weights) {
        if (coin(rng_) < mutationRate_) {
            w += noise(rng_);
        }
    }
    normalize(ind.weights);
}

void Island::evolveOneGeneration(const FitnessContext& ctx, int fitnessThreads) {
    evaluatePopulation(ctx, fitnessThreads);
    std::sort(population_.begin(), population_.end(), [](const auto& x, const auto& y) {
        return x.fitness > y.fitness;
    });

    std::vector<Individual> next;
    next.reserve(populationSize_);

    const int keep = std::min(elitismCount_, populationSize_);
    for (int i = 0; i < keep; ++i) {
        next.push_back(population_[i]);
    }

    while (static_cast<int>(next.size()) < populationSize_) {
        const int p1 = tournamentSelect();
        const int p2 = tournamentSelect();
        Individual child = crossover(population_[p1], population_[p2]);
        mutate(child);
        next.push_back(std::move(child));
    }

    population_ = std::move(next);
}

void Island::evaluateOnly(const FitnessContext& ctx, int fitnessThreads) {
    evaluatePopulation(ctx, fitnessThreads);
}

std::vector<Individual> Island::getElites(int count) const {
    std::vector<Individual> temp = population_;
    std::sort(temp.begin(), temp.end(), [](const auto& x, const auto& y) {
        return x.fitness > y.fitness;
    });
    if (count < static_cast<int>(temp.size())) {
        temp.resize(count);
    }
    return temp;
}

void Island::replaceWorst(const std::vector<Individual>& migrants) {
    if (migrants.empty()) {
        return;
    }
    std::sort(population_.begin(), population_.end(), [](const auto& x, const auto& y) {
        return x.fitness > y.fitness;
    });
    int idx = static_cast<int>(population_.size()) - 1;
    for (const auto& m : migrants) {
        if (idx < 0) {
            break;
        }
        population_[idx] = m;
        --idx;
    }
}

const Individual& Island::bestIndividual() const {
    return *std::max_element(population_.begin(), population_.end(), [](const auto& x, const auto& y) {
        return x.fitness < y.fitness;
    });
}
