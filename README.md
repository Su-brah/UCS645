# Parallel Evolutionary Portfolio Optimizer (OpenMP)

This project implements an Island Model Genetic Algorithm (IMGA) in C++ with OpenMP:
- Task parallelism: independent islands evolve concurrently.
- Data parallelism: fitness evaluation across individuals is parallelized.
- Topology comparison: Ring vs Star migration.

## Project Structure

- `include/Island.h`, `src/Island.cpp`: GA logic per island.
- `include/Topology.h`, `src/Topology.cpp`: Ring/Star migration rules.
- `src/Main.cpp`: OpenMP harness, experiments, CSV outputs.
- `src/DataLoader.cpp`: loads per-symbol CSV files from `archive_`.
- `src/Fitness.cpp`: Sharpe fitness and covariance/mean computation.
- `src/Metrics.cpp`: speedup and efficiency helpers.

## Data Assumptions

The loader expects stock CSV files with at least:
- `Date`
- `Close`

It skips:
- `NIFTY50_all.csv`
- `stock_metadata.csv`

Daily return formula:
- `r_t = (Close_t - Close_(t-1)) / Close_(t-1)`

Sharpe objective:
- `SR = (Rp - Rf_daily) / sigmaP`
- `Rf_daily = (1 + Rf_annual)^(1/252) - 1`

## Build

```bash
cmake -S . -B build
cmake --build build --config Release
```

## Run

```bash
./build/imga --dataFolder archive_ --resultsFolder results --threads 1,2,4,8 --riskFreeAnnual 0.06
```

On Windows with MSVC generator:

```bash
.\build\Release\imga.exe --dataFolder archive_ --resultsFolder results --threads 1,2,4,8 --riskFreeAnnual 0.06
```

Useful options:
- `--maxSymbols 20`
- `--islands 4`
- `--population 80`
- `--generations 200`
- `--migrationInterval 20`
- `--migrants 2`
- `--trials 5`

## Outputs

- `results/dataset_profile.csv`: symbols used, date range, aligned rows.
- `results/performance.csv`: mean/std of Sharpe and runtime, plus speedup and efficiency.
- `results/convergence.csv`: generation-wise mean/std best Sharpe for plotting convergence.
