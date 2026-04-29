#pragma once

#include "Island.h"
#include "Types.h"

#include <vector>

void migrateIslands(
    std::vector<Island>& islands,
    TopologyType topology,
    int migrantsPerIsland
);
