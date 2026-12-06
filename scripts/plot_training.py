"""Training curves of the teacher (PPO) and the student (DAgger) from their train_log.csv files.

  python scripts/plot_training.py --out results/plots
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def outcome_panel(ax, x, d, xlabel):
    for k, c in [("success", "#2ca02c"), ("collision", "#d62728"), ("missed", "#ff7f0e"), ("flip", "#9467bd"),
                 ("timeout", "#7f7f7f")]:
        ax.plot(x, d[k], label=k, color=c)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("fraction of finished episodes")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher/train_log.csv")
    ap.add_argument("--student", default="checkpoints/student/train_log.csv")
    ap.add_argument("--out", default="results/plots")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.teacher).exists():
        d = read(args.teacher)
        x = d["env_steps"] / 1e6
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        outcome_panel(ax[0], x, d, "environment steps [M]")
        ax[0].set_title("teacher (PPO, stochastic policy during training)")
        ax[1].plot(x, d["reward"], color="#1f77b4")
        ax[1].set_title("mean reward per step")
        ax[1].set_xlabel("environment steps [M]")
        ax[1].grid(alpha=0.3)
        ax[2].plot(x, d["gates_per_ep"], color="#1f77b4", label="gates passed per episode")
        ax[2].plot(x, d["action_std"], color="#ff7f0e", label="action std")
        ax[2].set_xlabel("environment steps [M]")
        ax[2].grid(alpha=0.3)
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "teacher_training.png", dpi=110)
    if Path(args.student).exists():
        d = read(args.student)
        x = d["iter"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        outcome_panel(ax[0], x, d, "DAgger iteration")
        ax[0].set_title("student rollouts (executed: teacher w.p. beta, else student)")
        ax[1].semilogy(x, d["loss"], label="regression loss (buffer)")
        ax[1].semilogy(x, d["action_err"], label="|a_student - a_teacher|^2 on visited states")
        ax[1].set_xlabel("DAgger iteration")
        ax[1].grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        ax[2].plot(x, d["beta"], label="beta (teacher share)")
        ax[2].plot(x, d["gates_per_ep"] / 3, label="gates per episode / 3")
        ax[2].set_xlabel("DAgger iteration")
        ax[2].grid(alpha=0.3)
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "student_training.png", dpi=110)


if __name__ == "__main__":
    main()
