"""
gross_vs_net.py -- gross (before-cost) versus net (after 5 bp) Sharpe ratios; builds Supplementary Table S6.

Inputs
  --runs   algos_runs.csv written by algos_sweep.py (one row per draw x algorithm x config x window x seed)
  --master master_dataset_32_clean.csv.gz (default: the file in this repository)
Method
  * Nine comparison methods: gross Sharpe of each run = net Sharpe + 252 * 0.0005 * mean daily turnover / annualised volatility,
    then averaged exactly as in Table 4. (Net Sharpe uses drifted-weight turnover and the turnover column uses target-weight turnover;
    the two give the same net Sharpe to within 0.0001 on average, so the add-back is unaffected.)
  * Equal-weight and Markowitz: rebuilt from the data with the same walk-forward windows and cost rule (exact).
  * NEAT: its run-level turnover file is not saved, so its gross Sharpe is ESTIMATED from the mean daily turnover of Table 5 and the
    volatility of its stitched out-of-sample returns (NEAT_NET, NEAT_TURNOVER, NEAT_VOL below, from Tables 4 and 5 and sweep_by_draw.csv).
Usage:  python gross_vs_net.py --runs path/to/algos_runs.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

COST = 0.0005
CFGS = ["PRICE_ONLY", "CORR_ALONE", "SENT_ONLY", "CORR_ONLY", "PRICE_SENT", "CORR_SENT", "PRICE_CORR_SENT", "FULL"]
LABELS = ["Price only", "Corr. only", "Sent. only", "Price+corr", "Price+sent", "Corr.+sent", "P+C+S", "All inputs"]
NAMES = {"NEAT": "NEAT", "NSGA2": "NSGA-II", "CMAES": "CMA-ES", "GA": "GA", "FIREFLY": "Firefly", "DE": "DE",
         "ABC": "ABC", "PSO": "PSO", "GWO": "GWO", "GPTREE": "GP-tree"}
# NEAT: net Sharpe (Table 4) and mean daily turnover (Table 5), in the order of CFGS; vol = mean stitched AnnVol over the five universes
NEAT_NET = [0.87, 0.65, 0.41, 0.64, 0.49, 0.52, 0.58, 0.41]
NEAT_TURNOVER = [0.11, 0.15, 0.62, 0.15, 0.61, 0.31, 0.29, 0.75]
NEAT_VOL = [0.215, 0.276, 0.275, 0.276, 0.274, 0.290, 0.294, 0.318]
UNIVERSES = {
    1: "WFC CMCSA QCOM FDX V ORCL NKE NEE EBAY CAT BX MMM CRM AMT BIIB",
    2: "GILD NVDA WFC KO COP PEP FDX COST NKE BX TJX HAL BIIB NEM CI",
    3: "GILD NVDA KO FDX ORCL NEE EBAY SLB BX MMM CRM TJX HAL ADBE NEM",
    4: "WFC MRK CMCSA COP V COST OXY NEE SLB BX MMM CRM TJX NEM CI",
    5: "MRK KO CMCSA COP PEP FDX V ORCL NKE CAT SLB DUK MMM BIIB ADBE"}


def drift_turnover(W, R):
    n = W.shape[1]
    pre = np.empty_like(W)
    pre[0] = 1.0 / n
    g = W[:-1] * (1.0 + R[:-1])
    pre[1:] = g / g.sum(axis=1, keepdims=True)
    return np.abs(W - pre).sum(axis=1)


def sharpe(x):
    x = x[np.isfinite(x)]
    return np.sqrt(252) * x.mean() / x.std()


def max_sharpe_weights(train):
    mu, cov, n = train.mean().values, train.cov().values, train.shape[1]
    res = minimize(lambda w: -(w @ mu) / np.sqrt(w @ cov @ w), np.full(n, 1.0 / n), bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], method="SLSQP")
    return res.x if res.success else np.full(n, 1.0 / n)


def benchmarks(master_path):
    m = pd.read_csv(master_path, low_memory=False)
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.set_index("Date").loc["2009-01-01":"2023-12-31"]
    blocks = np.array_split(np.arange(len(m)), 12)
    rows = []
    for d, tk in UNIVERSES.items():
        tk = tk.split()
        R = m[[f"{t}_Return" for t in tk]]
        for w in range(1, 12):
            train, test = R.iloc[np.concatenate(blocks[:w])], R.iloc[blocks[w]]
            for name, wt in (("Equal-weight", np.full(15, 1 / 15)), ("Markowitz", max_sharpe_weights(train))):
                W = np.tile(wt, (len(test), 1))
                to = drift_turnover(W, test.values)
                gross = (W * test.values).sum(axis=1)
                rows.append((name, sharpe(gross - COST * to), sharpe(gross), to.mean()))
    return pd.DataFrame(rows, columns=["Method", "Net", "Gross", "Turnover"]).groupby("Method").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--master", default="master_dataset_32_clean.csv.gz")
    ap.add_argument("--out", default="table_S6_gross_vs_net.csv")
    a = ap.parse_args()
    r = pd.read_csv(a.runs)
    r["Gross"] = r.Sharpe + 252 * COST * r.Turnover / r.AnnVol
    g = r.groupby(["Algo", "Config"])[["Sharpe", "Gross"]].mean().unstack("Config")
    net, gross = g["Sharpe"][CFGS], g["Gross"][CFGS]
    vol = np.array(NEAT_VOL)
    net.loc["NEAT"] = NEAT_NET
    gross.loc["NEAT"] = np.array(NEAT_NET) + 252 * COST * np.array(NEAT_TURNOVER) / vol
    order = list(NAMES)
    net, gross = net.loc[order].rename(index=NAMES), gross.loc[order].rename(index=NAMES)
    net.columns = gross.columns = LABELS
    out = pd.concat({"Net Sharpe": net, "Gross Sharpe": gross, "Cost drag": gross - net})
    print(out.round(2).to_string())
    print("\nMean of 10 methods, net  :", net.mean().round(2).values)
    print("Mean of 10 methods, gross:", gross.mean().round(2).values)
    print("\nBenchmarks (all configs):\n", benchmarks(a.master).round(3))
    out.round(4).to_csv(a.out)
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
