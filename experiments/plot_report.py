import pandas as pd
import matplotlib.pyplot as plt

def plot_metric(csv, title, ylabel):
    df = pd.read_csv(csv)
    for node, g in df.groupby("node"):
        plt.plot(g["time"], g["value"], label=node)
    plt.title(title)
    plt.xlabel("Time (epoch)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    plot_metric("temperature.csv", "Temperature Over Time", "°C")
    plot_metric("latency.csv", "Latency Over Time", "ms")
