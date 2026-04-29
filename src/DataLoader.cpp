#include "DataLoader.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {
std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string token;
    while (std::getline(ss, token, ',')) {
        out.push_back(token);
    }
    return out;
}

bool shouldSkipFile(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    return name == "NIFTY50_all.csv" || name == "stock_metadata.csv";
}

std::vector<std::pair<std::string, double>> readDateCloseSeries(const std::string& filePath) {
    std::ifstream fin(filePath);
    if (!fin.is_open()) {
        throw std::runtime_error("Could not open CSV: " + filePath);
    }

    std::string headerLine;
    if (!std::getline(fin, headerLine)) {
        return {};
    }
    auto headers = splitCsvLine(headerLine);
    int dateIdx = -1;
    int closeIdx = -1;
    for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
        if (headers[i] == "Date") {
            dateIdx = i;
        }
        if (headers[i] == "Close") {
            closeIdx = i;
        }
    }
    if (dateIdx < 0 || closeIdx < 0) {
        return {};
    }

    std::vector<std::pair<std::string, double>> series;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) {
            continue;
        }
        auto cols = splitCsvLine(line);
        if (dateIdx >= static_cast<int>(cols.size()) || closeIdx >= static_cast<int>(cols.size())) {
            continue;
        }
        try {
            const double close = std::stod(cols[closeIdx]);
            if (close > 0.0) {
                series.emplace_back(cols[dateIdx], close);
            }
        } catch (...) {
            continue;
        }
    }

    std::sort(series.begin(), series.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    return series;
}
} // namespace

Dataset loadDatasetFromFolder(
    const std::string& folderPath,
    int maxSymbols,
    const std::string& datasetProfileOutCsv
) {
    namespace fs = std::filesystem;
    if (!fs::exists(folderPath)) {
        throw std::runtime_error("Dataset folder not found: " + folderPath);
    }

    std::vector<fs::path> csvFiles;
    for (const auto& entry : fs::directory_iterator(folderPath)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto path = entry.path();
        if (path.extension() == ".csv" && !shouldSkipFile(path)) {
            csvFiles.push_back(path);
        }
    }
    std::sort(csvFiles.begin(), csvFiles.end());
    if (maxSymbols > 0 && static_cast<int>(csvFiles.size()) > maxSymbols) {
        csvFiles.resize(maxSymbols);
    }
    if (csvFiles.empty()) {
        throw std::runtime_error("No symbol CSV files found in: " + folderPath);
    }

    std::vector<std::string> symbols;
    std::vector<std::vector<std::pair<std::string, double>>> returnSeriesBySymbol;
    for (const auto& file : csvFiles) {
        auto closeSeries = readDateCloseSeries(file.string());
        if (closeSeries.size() < 2) {
            continue;
        }
        std::vector<std::pair<std::string, double>> returns;
        returns.reserve(closeSeries.size() - 1);
        for (size_t i = 1; i < closeSeries.size(); ++i) {
            const double prev = closeSeries[i - 1].second;
            const double curr = closeSeries[i].second;
            if (prev <= 0.0) {
                continue;
            }
            const double r = (curr - prev) / prev;
            returns.emplace_back(closeSeries[i].first, r);
        }
        if (returns.size() < 100) {
            continue;
        }
        symbols.push_back(file.stem().string());
        returnSeriesBySymbol.push_back(std::move(returns));
    }

    if (symbols.size() < 2) {
        throw std::runtime_error("Need at least 2 usable symbol files with returns.");
    }

    std::set<std::string> commonDates;
    for (const auto& [date, _] : returnSeriesBySymbol[0]) {
        commonDates.insert(date);
    }
    for (size_t s = 1; s < returnSeriesBySymbol.size(); ++s) {
        std::set<std::string> nextSet;
        for (const auto& [date, _] : returnSeriesBySymbol[s]) {
            if (commonDates.find(date) != commonDates.end()) {
                nextSet.insert(date);
            }
        }
        commonDates = std::move(nextSet);
    }
    if (commonDates.size() < 50) {
        throw std::runtime_error("Too few common trading dates across selected symbols.");
    }

    std::vector<std::unordered_map<std::string, double>> lookup(returnSeriesBySymbol.size());
    for (size_t s = 0; s < returnSeriesBySymbol.size(); ++s) {
        lookup[s].reserve(returnSeriesBySymbol[s].size());
        for (const auto& [date, value] : returnSeriesBySymbol[s]) {
            lookup[s][date] = value;
        }
    }

    Dataset ds;
    ds.symbols = symbols;
    ds.dates.assign(commonDates.begin(), commonDates.end());
    ds.returnsMatrix.reserve(ds.dates.size());
    for (const auto& date : ds.dates) {
        std::vector<double> row(ds.symbols.size(), 0.0);
        bool ok = true;
        for (size_t s = 0; s < lookup.size(); ++s) {
            auto it = lookup[s].find(date);
            if (it == lookup[s].end()) {
                ok = false;
                break;
            }
            row[s] = it->second;
        }
        if (ok) {
            ds.returnsMatrix.push_back(std::move(row));
        }
    }

    if (ds.returnsMatrix.size() < 50) {
        throw std::runtime_error("Final aligned return matrix is too small.");
    }

    if (!datasetProfileOutCsv.empty()) {
        std::filesystem::create_directories(std::filesystem::path(datasetProfileOutCsv).parent_path());
        std::ofstream fout(datasetProfileOutCsv);
        if (fout.is_open()) {
            fout << "metric,value\n";
            fout << "symbols_used," << ds.symbols.size() << "\n";
            fout << "rows_common_dates," << ds.returnsMatrix.size() << "\n";
            fout << "start_date," << ds.dates.front() << "\n";
            fout << "end_date," << ds.dates.back() << "\n";
            fout << "symbol_list,\"";
            for (size_t i = 0; i < ds.symbols.size(); ++i) {
                if (i > 0) {
                    fout << ";";
                }
                fout << ds.symbols[i];
            }
            fout << "\"\n";
        }
    }

    return ds;
}
