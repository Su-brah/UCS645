#include "DataLoader.h"
#include "Fitness.h"
#include "Island.h"
#include "Metrics.h"
#include "Topology.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

struct Config {
    std::string dataFolder = "archive_";
    std::string resultsFolder = "results";
    int maxSymbols = 20;
    int islands = 4;
    int population = 80;
    int generations = 200;
    int migrationInterval = 20;
    int migrants = 2;
    double mutationRate = 0.10;
    double mutationStdDev = 0.05;
    int elitism = 2;
    double riskFreeAnnual = 0.06;
    int trials = 5;
    std::vector<int> threadList = {1, 2, 4, 8};
};

std::vector<int> parseIntList(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            out.push_back(std::max(1, std::stoi(tok)));
        }
    }
    return out;
}

Config parseArgs(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dataFolder" && i + 1 < argc) c.dataFolder = argv[++i];
        else if (a == "--resultsFolder" && i + 1 < argc) c.resultsFolder = argv[++i];
        else if (a == "--maxSymbols" && i + 1 < argc) c.maxSymbols = std::stoi(argv[++i]);
        else if (a == "--islands" && i + 1 < argc) c.islands = std::stoi(argv[++i]);
        else if (a == "--population" && i + 1 < argc) c.population = std::stoi(argv[++i]);
        else if (a == "--generations" && i + 1 < argc) c.generations = std::stoi(argv[++i]);
        else if (a == "--migrationInterval" && i + 1 < argc) c.migrationInterval = std::stoi(argv[++i]);
        else if (a == "--migrants" && i + 1 < argc) c.migrants = std::stoi(argv[++i]);
        else if (a == "--mutationRate" && i + 1 < argc) c.mutationRate = std::stod(argv[++i]);
        else if (a == "--mutationStdDev" && i + 1 < argc) c.mutationStdDev = std::stod(argv[++i]);
        else if (a == "--elitism" && i + 1 < argc) c.elitism = std::stoi(argv[++i]);
        else if (a == "--riskFreeAnnual" && i + 1 < argc) c.riskFreeAnnual = std::stod(argv[++i]);
        else if (a == "--trials" && i + 1 < argc) c.trials = std::max(1, std::stoi(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) c.threadList = parseIntList(argv[++i]);
    }
    return c;
}

std::string topologyToString(TopologyType t) {
    return (t == TopologyType::Ring) ? "ring" : "star";
}

RunResult runSingleExperiment(
    const Config& cfg,
    const FitnessContext& ctx,
    TopologyType topology,
    int totalThreads,
    int trialIndex
) {
    std::vector<Island> islands;
    islands.reserve(cfg.islands);
    for (int i = 0; i < cfg.islands; ++i) {
        Island isl(
            cfg.population,
            static_cast<int>(ctx.meanReturns.size()),
            cfg.mutationRate,
            cfg.mutationStdDev,
            cfg.elitism,
            static_cast<unsigned int>(1337 + i * 17 + totalThreads * 31 + trialIndex * 97)
        );
        isl.initialize();
        islands.push_back(std::move(isl));
    }

    const int islandThreads = std::min(std::max(1, cfg.islands), totalThreads);
    const int fitnessThreads = std::max(1, totalThreads / islandThreads);

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<double> convergence;
    convergence.reserve(cfg.generations);
    for (int g = 1; g <= cfg.generations; ++g) {
        #pragma omp parallel for num_threads(islandThreads) schedule(static)
        for (int i = 0; i < cfg.islands; ++i) {
            islands[i].evolveOneGeneration(ctx, fitnessThreads);
        }
        if (cfg.migrationInterval > 0 && g % cfg.migrationInterval == 0) {
            migrateIslands(islands, topology, cfg.migrants);
        }

        #pragma omp parallel for num_threads(islandThreads) schedule(static)
        for (int i = 0; i < cfg.islands; ++i) {
            islands[i].evaluateOnly(ctx, fitnessThreads);
        }

        double best = -1e18;
        for (const auto& isl : islands) {
            best = std::max(best, isl.bestIndividual().fitness);
        }
        convergence.push_back(best);
    }

    const double best = convergence.empty() ? -1e18 : convergence.back();
    auto t1 = std::chrono::high_resolution_clock::now();

    RunResult rr;
    rr.topology = topology;
    rr.threads = totalThreads;
    rr.trial = trialIndex;
    rr.bestSharpe = best;
    rr.runtimeSeconds = std::chrono::duration<double>(t1 - t0).count();
    rr.bestByGeneration = std::move(convergence);
    return rr;
}

double mean(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    return sum / static_cast<double>(values.size());
}

double sampleStdDev(const std::vector<double>& values) {
    if (values.size() < 2) {
        return 0.0;
    }
    const double mu = mean(values);
    double acc = 0.0;
    for (double v : values) {
        const double d = v - mu;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(values.size() - 1));
}

int main(int argc, char** argv) {
    try {
        omp_set_dynamic(0);

        const Config cfg = parseArgs(argc, argv);
        std::filesystem::create_directories(cfg.resultsFolder);

        const std::string profilePath = cfg.resultsFolder + "/dataset_profile.csv";
        Dataset ds = loadDatasetFromFolder(cfg.dataFolder, cfg.maxSymbols, profilePath);
        FitnessContext ctx = buildFitnessContext(ds, cfg.riskFreeAnnual);

        std::cout << "Loaded dataset with " << ds.symbols.size()
                  << " symbols and " << ds.returnsMatrix.size() << " aligned dates.\n";
        std::cout << "Running Ring and Star comparison with " << cfg.trials << " trials...\n";

        std::vector<RunResult> trialResults;
        for (int threads : cfg.threadList) {
            for (int trial = 1; trial <= cfg.trials; ++trial) {
                trialResults.push_back(runSingleExperiment(cfg, ctx, TopologyType::Ring, threads, trial));
                trialResults.push_back(runSingleExperiment(cfg, ctx, TopologyType::Star, threads, trial));
            }
        }

        std::vector<std::string> csvLines;
        csvLines.push_back(
            "topology,threads,trials,mean_best_sharpe,std_best_sharpe,mean_runtime_seconds,std_runtime_seconds,speedup,efficiency"
        );

        std::vector<std::string> convergenceLines;
        convergenceLines.push_back("topology,threads,generation,mean_best_sharpe,std_best_sharpe");

        std::unordered_map<std::string, double> baselineRuntimeByTopology;
        for (int threads : cfg.threadList) {
            for (TopologyType topology : {TopologyType::Ring, TopologyType::Star}) {
                std::vector<double> bests;
                std::vector<double> runtimes;
                std::vector<std::vector<double>> allConvergence;
                for (const auto& r : trialResults) {
                    if (r.threads == threads && r.topology == topology) {
                        bests.push_back(r.bestSharpe);
                        runtimes.push_back(r.runtimeSeconds);
                        allConvergence.push_back(r.bestByGeneration);
                    }
                }
                if (bests.empty()) {
                    continue;
                }

                const double meanBest = mean(bests);
                const double stdBest = sampleStdDev(bests);
                const double meanRuntime = mean(runtimes);
                const double stdRuntime = sampleStdDev(runtimes);
                const std::string topoStr = topologyToString(topology);

                if (baselineRuntimeByTopology.find(topoStr) == baselineRuntimeByTopology.end()) {
                    baselineRuntimeByTopology[topoStr] = meanRuntime;
                }
                const double base = baselineRuntimeByTopology[topoStr];
                const double sp = computeSpeedup(base, meanRuntime);
                const double ef = computeEfficiency(sp, threads);

                std::ostringstream row;
                row << topoStr << ","
                    << threads << ","
                    << static_cast<int>(bests.size()) << ","
                    << std::fixed << std::setprecision(6) << meanBest << ","
                    << std::fixed << std::setprecision(6) << stdBest << ","
                    << std::fixed << std::setprecision(6) << meanRuntime << ","
                    << std::fixed << std::setprecision(6) << stdRuntime << ","
                    << std::fixed << std::setprecision(6) << sp << ","
                    << std::fixed << std::setprecision(6) << ef;
                csvLines.push_back(row.str());

                const int gens = static_cast<int>(allConvergence.front().size());
                for (int g = 0; g < gens; ++g) {
                    std::vector<double> vals;
                    vals.reserve(allConvergence.size());
                    for (const auto& curve : allConvergence) {
                        vals.push_back(curve[g]);
                    }
                    std::ostringstream crow;
                    crow << topoStr << ","
                         << threads << ","
                         << (g + 1) << ","
                         << std::fixed << std::setprecision(6) << mean(vals) << ","
                         << std::fixed << std::setprecision(6) << sampleStdDev(vals);
                    convergenceLines.push_back(crow.str());
                }
            }
        }
        writePerformanceCsv(cfg.resultsFolder + "/performance.csv", csvLines);
        writePerformanceCsv(cfg.resultsFolder + "/convergence.csv", convergenceLines);

        std::cout << "Done. Wrote:\n";
        std::cout << "  - " << cfg.resultsFolder << "/dataset_profile.csv\n";
        std::cout << "  - " << cfg.resultsFolder << "/performance.csv\n";
        std::cout << "  - " << cfg.resultsFolder << "/convergence.csv\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
