import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "grid.color": "#d9d6d0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load_summary(name):
    with open(DATA / name, "r", encoding="utf-8") as f:
        return json.load(f)


summaries = [
    ("Radar-as-camera", load_summary("summary_radar_as_camera.json")),
    ("Full injection", load_summary("summary_full_fixed.json")),
    ("Selective injection", load_summary("summary_selective_fixed.json")),
]

colors = ["#8A9199", "#7F8F84", "#B88C8C"]


def savefig(name):
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=240)
    plt.close()


def plot_overall_success():
    labels = [x[0] for x in summaries]
    rates = [x[1]["success_rate"] * 100 for x in summaries]
    counts = [f"{x[1]['total_success']}/{x[1]['total_episodes']}" for x in summaries]

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.bar(labels, rates, color=colors, width=0.58)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.set_title("NLOS grasping success on validation split", pad=10)
    for bar, rate, count in zip(bars, rates, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 2.2,
            f"{rate:.1f}%\n({count})",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#333333",
        )
    ax.tick_params(axis="x", labelrotation=0)
    savefig("fig_overall_success")


def short_task_name(task):
    parts = task.split("_")
    color = "green" if "green" in parts else "white"
    obj = "baseball" if "baseball" in parts else "gelatin"
    return f"{color}\n{obj}"


def plot_per_task_success():
    tasks = list(summaries[0][1]["per_task"].keys())
    x = np.arange(len(tasks))
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (label, summary) in enumerate(summaries):
        rates = [summary["per_task"][t]["success_rate"] * 100 for t in tasks]
        ax.bar(x + (i - 1) * width, rates, width, label=label, color=colors[i])

    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([short_task_name(t) for t in tasks])
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.set_title("Per-task success rates", pad=26)
    savefig("fig_per_task_success")


def plot_cross_attention_similarity():
    layers = []
    sims = []
    with open(DATA / "smolvla_layer_analysis.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["layer_type"] == "cross_attn":
                layers.append(int(row["layer_idx"]))
                sims.append(float(row["cosine_sim_mean"]))

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(layers, sims, marker="o", color="#7F8F84", linewidth=2.0)
    for layer in [9, 11, 13]:
        if layer in layers:
            idx = layers.index(layer)
            ax.scatter([layer], [sims[idx]], s=70, color="#B88C8C", zorder=3)
    ax.set_xlabel("Cross-attention layer")
    ax.set_ylabel("Mean cosine similarity")
    ax.set_ylim(min(sims) - 0.004, max(sims) + 0.004)
    ax.set_xticks(layers)
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.set_title("Layer representation redundancy analysis")
    ax.text(
        0.98,
        0.08,
        "Highlighted: selective [9, 11, 13]",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#555555",
    )
    savefig("fig_cross_attention_similarity")


if __name__ == "__main__":
    plot_overall_success()
    plot_per_task_success()
    plot_cross_attention_similarity()
