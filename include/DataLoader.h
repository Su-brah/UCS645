#pragma once

#include "Types.h"

#include <string>

Dataset loadDatasetFromFolder(
    const std::string& folderPath,
    int maxSymbols,
    const std::string& datasetProfileOutCsv
);
