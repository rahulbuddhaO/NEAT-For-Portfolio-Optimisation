# NEAT for portfolio optimisation: replication code

Code for the working paper *Neuroevolution for Portfolio Allocation: Do Correlation and Sentiment Inputs Add Value after Transaction Costs?* (Oblesh, Abedin and Shabi).

The study compares NeuroEvolution of Augmenting Topologies (NEAT) with nine evolutionary and swarm optimisers (PSO, sep-CMA-ES, differential evolution, a genetic algorithm, artificial bee colony, grey wolf, firefly, NSGA-II and a tree-based genetic-programming allocator), plus equal-weight and Markowitz benchmarks. Every method uses the same inputs, the same Sharpe-ratio objective and a 5 bp transaction cost. There are five random universes of 15 U.S. stocks, eight input configurations, eleven expanding walk-forward windows (2010 to 2023) and five seeds, about 22,000 out-of-sample runs in total.

## Data

* Stock prices and news sentiment come from the public FNSPID dataset (Dong, Fan and Peng, 2024, KDD '24). It is not redistributed here.
* `master_dataset_32_clean.csv.gz` is the cleaned master file used in the paper (32 large U.S. stocks, daily returns, prices and sentiment). `build_master_numeric.py`, `make_news_subset.py` and `count_news.py` show how it was built from FNSPID.
* The Fama-French five factors and the one-month Treasury-bill rate come from Kenneth French's data library (daily file `F-F_Research_Data_5_Factors_2x3_daily.CSV`), which you must download yourself.

## Files and run order

| Step | File | What it does |
|---|---|---|
| 1 | `neat_sharpe_parallel_aws_32.py` | Shared core: feature builder, simulation and cost rule, Sharpe fitness, NEAT training, benchmarks. Imported by the other scripts. |
| 2 | `neat_sweep.py` | Runs NEAT over the universes, input configurations, windows and seeds. |
| 3 | `algos_sweep.py` | Runs the nine comparison methods under the identical set-up. Writes `algos_runs.csv`. |
| 4 | `run_v4_pc.ps1`, `run_algos_only_v4.ps1` | Windows PowerShell wrappers that set the environment and run steps 2 and 3. |
| 5 | `export_daily.py` | Rebuilds the daily net returns of every strategy from the saved weights (same cost rule for all). |
| 6 | `mcs_spa.py` | Model confidence set, superior predictive ability and stepwise tests. |
| 7 | `ff5.py` | Fama-French five-factor alphas (Newey-West, Benjamini-Hochberg and Holm corrections). |
| 8 | `gross_vs_net.py` | Gross versus net Sharpe ratios (Supplementary Table S6). |

`NEAT_Final.py` is the earlier single-file version of the NEAT code and is kept for reference.

Paths are set through environment variables, for example `NEAT_MASTER` (path to the master file), `NEAT_N`, `NEAT_SWEEP_DIR`, `RUNS_ROOT`, `FF5_CSV`, `DAILY_RETURNS` and `OUT_CSV`; see the header of each script and of the two `.ps1` wrappers for the full list and defaults. Edit the Windows paths in the wrappers to match your machine.

## Requirements

Python 3 with `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `neat-python` and `cma` (`graphviz` is used only for network diagrams). Exact library versions were not pinned for the paper runs; please report any version-related differences as an issue.

## Reproducing the results

1. Place `master_dataset_32_clean.csv.gz` (or an uncompressed copy) where `NEAT_MASTER` points.
2. Run the NEAT and comparison sweeps (steps 2 to 4). All stochastic runs use the fixed seeds listed in the scripts, so results should match up to differences in library versions and floating-point behaviour. The full sweep is computationally heavy.
3. Run steps 5 to 8 on the saved outputs to reproduce the tables of the paper and the supplementary material.

## Citation

If you use this code, please cite the paper and the archived release (see `CITATION.cff` and the Zenodo DOI once available).

## Licence

MIT, see `LICENSE`. The FNSPID and Fama-French data are subject to their own terms.
