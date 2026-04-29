#include "Topology.h"

#include <algorithm>

void migrateIslands(
    std::vector<Island>& islands,
    TopologyType topology,
    int migrantsPerIsland
) {
    if (islands.size() < 2 || migrantsPerIsland <= 0) {
        return;
    }

    const int n = static_cast<int>(islands.size());
    std::vector<std::vector<Individual>> outgoing(n);
    for (int i = 0; i < n; ++i) {
        outgoing[i] = islands[i].getElites(migrantsPerIsland);
    }

    if (topology == TopologyType::Ring) {
        for (int i = 0; i < n; ++i) {
            const int target = (i + 1) % n;
            islands[target].replaceWorst(outgoing[i]);
        }
        return;
    }

    // Star topology: satellites send to hub (0), hub redistributes best migrants.
    std::vector<Individual> hubPool = outgoing[0];
    for (int i = 1; i < n; ++i) {
        hubPool.insert(hubPool.end(), outgoing[i].begin(), outgoing[i].end());
    }
    std::sort(hubPool.begin(), hubPool.end(), [](const auto& a, const auto& b) {
        return a.fitness > b.fitness;
    });
    if (static_cast<int>(hubPool.size()) > migrantsPerIsland) {
        hubPool.resize(migrantsPerIsland);
    }

    for (int i = 1; i < n; ++i) {
        islands[i].replaceWorst(hubPool);
    }
    islands[0].replaceWorst(hubPool);
}
