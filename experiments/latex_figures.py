import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

df = pd.read_csv("experiments/results.csv")

with PdfPages("experiments/figures.pdf") as pdf:
    plt.figure(figsize=(8, 6))
    for policy, g in df.groupby("policy"):
        plt.scatter(g["p95_latency"], g["energy_per_inference"], label=policy)
    plt.xlabel("p95 Latency (ms)")
    plt.ylabel("Energy per inference (J)")
    plt.title("Energy vs Latency Pareto")
    plt.legend()
    plt.grid(True)
    pdf.savefig()
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.bar(df["policy"], df["temperature_max"])
    plt.xlabel("Policy")
    plt.ylabel("Max Temperature (°C)")
    plt.title("Max Temperature by Policy")
    plt.grid(True)
    pdf.savefig()
    plt.close()

print("PDF saved: experiments/figures.pdf")
