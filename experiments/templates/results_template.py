import pandas as pd
import matplotlib.pyplot as plt

def pareto_plot(df, title):
    plt.figure(figsize=(8, 6))
    plt.scatter(df["p95_latency"], df["energy_per_inference"], c=df["policy"].astype("category").cat.codes)
    for i, row in df.iterrows():
        plt.text(row["p95_latency"], row["energy_per_inference"], row["policy"])
    plt.xlabel("p95 Latency (ms)")
    plt.ylabel("Energy per inference (J)")
    plt.title(title)
    plt.grid(True)
    plt.show()

def summary_table(df):
    return df.groupby("policy").agg({
        "energy_per_inference": ["mean", "std"],
        "p95_latency": ["mean", "std"],
        "sla_violations": "sum"
    })

if __name__ == "__main__":
    df = pd.read_csv("experiments/results.csv")
    print(summary_table(df))
    pareto_plot(df, "Energy vs Latency Pareto")
