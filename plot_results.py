#!/usr/bin/env python3
"""
Auto-generate charts from CSV results.

Reads all CSVs in the results/ folder and produces:
  - comparison_*.csv  → bar charts: energy, latency, temp, SLA violations per policy
  - loadtest_*.csv    → time-series: throughput, latency, energy over test duration
  - node_failure_*.csv → success/failure timeline with phase annotations

Saves all charts to results/plots/.

Run from repo root:
    python3 plot_results.py
"""

import os, sys, glob, csv
from collections import defaultdict

ROOT        = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

VENV = os.path.join(ROOT, ".venv")
PY   = os.path.join(VENV, "bin", "python3")

# Install matplotlib inside venv if needed, then re-run inside venv
if sys.executable != PY and os.path.exists(PY):
    import subprocess
    subprocess.run([os.path.join(VENV,"bin","pip"), "install", "-q", "matplotlib"], check=True)
    os.execv(PY, [PY] + sys.argv)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def savefig(fig, name):
    out = os.path.join(PLOTS_DIR, name)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → results/plots/{name}")

# ── Comparison CSVs ───────────────────────────────────────────────────────────

comp_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "comparison_*.csv")))
if comp_files:
    print(f"\nFound {len(comp_files)} comparison file(s) — using latest")
    rows = read_csv(comp_files[-1])

    # Aggregate per policy
    policies  = []
    avg_E, avg_L, avg_T, sla_v = [], [], [], []
    by_policy = defaultdict(list)
    for r in rows:
        if r.get("ok","True") == "True":
            by_policy[r["policy"]].append(r)

    for p, rs in by_policy.items():
        policies.append(p)
        avg_E.append(round(sum(float(r["E_hat"]) for r in rs) / len(rs), 3))
        avg_L.append(round(sum(float(r["L_hat"]) for r in rs) / len(rs), 1))
        avg_T.append(round(sum(float(r["T"])     for r in rs) / len(rs), 1))
        sla_v.append(sum(1 for r in rs if float(r["L_hat"]) > 250))

    colors = ["#2196F3","#FF9800","#4CAF50","#9C27B0"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Policy Comparison", fontsize=14, fontweight="bold")

    for ax, vals, title, ylabel, fmt in zip(
        axes.flat,
        [avg_E, avg_L, avg_T, sla_v],
        ["Avg Predicted Energy", "Avg Predicted Latency",
         "Avg Temperature", "SLA Violations (L̂ > 250ms)"],
        ["Joules", "ms", "°C", "count"],
        [".3f", ".1f", ".1f", "d"]
    ):
        bars = ax.bar(policies, vals, color=colors[:len(policies)], alpha=0.85, edgecolor="white")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.25 if vals else 1)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                    f"{v:{fmt}}", ha="center", va="bottom", fontsize=9)
        best = min(range(len(vals)), key=lambda i: vals[i])
        bars[best].set_edgecolor("#333"); bars[best].set_linewidth(2)

    plt.tight_layout()
    savefig(fig, "comparison_policies.png")

# ── Load test CSVs ────────────────────────────────────────────────────────────

lt_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "loadtest_*.csv")))
if lt_files:
    print(f"\nFound {len(lt_files)} load test file(s) — using latest")
    rows = [r for r in read_csv(lt_files[-1]) if r.get("ok","") == "True"]

    if rows:
        # Bin into 5s windows
        bins   = defaultdict(list)
        for r in rows:
            b = int(float(r["t"]) // 5) * 5
            bins[b].append(r)

        ts      = sorted(bins)
        tput    = [len(bins[b]) / 5 for b in ts]
        e_vals  = [sum(float(r["E_hat"])  for r in bins[b]) / len(bins[b]) for b in ts]
        l_vals  = [sum(float(r["L_hat"])  for r in bins[b]) / len(bins[b]) for b in ts]
        t_vals  = [sum(float(r["T"])      for r in bins[b]) / len(bins[b]) for b in ts]

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        fig.suptitle("Load Test — Time Series", fontsize=14, fontweight="bold")

        for ax, vals, label, color in zip(
            axes,
            [tput, e_vals, l_vals, t_vals],
            ["Throughput (req/s)", "Avg Ê (J)", "Avg L̂ (ms)", "Avg Temp (°C)"],
            ["#2196F3", "#FF9800", "#4CAF50", "#F44336"]
        ):
            ax.plot(ts, vals, color=color, linewidth=2)
            ax.fill_between(ts, vals, alpha=0.15, color=color)
            ax.set_ylabel(label, fontsize=9)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()
        savefig(fig, "loadtest_timeseries.png")

# ── Node failure CSVs ─────────────────────────────────────────────────────────

nf_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "node_failure_*.csv")))
if nf_files:
    print(f"\nFound {len(nf_files)} node-failure file(s) — using latest")
    rows = read_csv(nf_files[-1])

    ts_all  = [float(r["t"]) for r in rows]
    ok_ts   = [float(r["t"]) for r in rows if r.get("ok") == "True"]
    fail_ts = [float(r["t"]) for r in rows if r.get("ok") == "False"]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.scatter(ok_ts,   [1]*len(ok_ts),   color="#4CAF50", s=40, label="Success", zorder=3)
    ax.scatter(fail_ts, [0]*len(fail_ts), color="#F44336", s=40, label="Failure", marker="x", zorder=3)

    ax.axvspan(30, 60, alpha=0.12, color="red",    label="Node DOWN (30–60s)")
    ax.axvspan(60, 90, alpha=0.08, color="green",  label="Recovery (60–90s)")
    ax.axvline(30, color="red",   linestyle="--", linewidth=1.5)
    ax.axvline(60, color="green", linestyle="--", linewidth=1.5)

    ax.text(15, 1.1,  "Normal",        ha="center", fontsize=9, color="#333")
    ax.text(45, 1.1,  "Node DOWN",     ha="center", fontsize=9, color="#c62828")
    ax.text(75, 1.1,  "Recovery",      ha="center", fontsize=9, color="#2e7d32")

    ax.set_yticks([0, 1]); ax.set_yticklabels(["Failure", "Success"])
    ax.set_xlabel("Time (s)")
    ax.set_title("Node Failure Simulation — Request Timeline", fontsize=12)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlim(0, max(ts_all) + 2)

    plt.tight_layout()
    savefig(fig, "node_failure_timeline.png")

if not comp_files and not lt_files and not nf_files:
    print("\n  No result CSVs found in results/ — run the simulations first.")
else:
    print(f"\n  All charts saved to results/plots/")
