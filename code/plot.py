import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ALGO_ORDER = ["UCT", "Q4UCT", "MENTS", "ERMENTS"]
DEFAULT_COLORS = {
    "UCT": "#356b87",
    "Q4UCT": "#1c1919",
    "MENTS": "#c0e580",
    "ERMENTS": "#7918c8",
}


def parse_row(line):
    parts = next(csv.reader([line]))
    if len(parts) < 6:
        raise ValueError(f"Malformed row: {line!r}")

    if len(parts) == 6:
        env, algorithm, run, trial, mc_mean, mc_stddev = parts
        config = ""
    elif len(parts) == 7:
        env, algorithm, config, run, trial, mc_mean, mc_stddev = parts
    else:
        env = parts[0]
        algorithm = parts[1]
        config = ",".join(parts[2:-4])
        run, trial, mc_mean, mc_stddev = parts[-4:]

    return {
        "env": env,
        "algorithm": algorithm,
        "config": config,
        "run": int(run),
        "trial": int(trial),
        "mc_mean": float(mc_mean),
        "mc_stddev": float(mc_stddev),
    }


def load_rows(path):
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        header = next(handle).strip().split(",")
        required = {"env", "algorithm", "run", "trial", "mc_mean", "mc_stddev"}
        missing = required - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns: {sorted(missing)}")

        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(parse_row(line))
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["algorithm"], row["trial"])].append(row["mc_mean"])

    summary = defaultdict(list)
    for (algorithm, trial), values in grouped.items():
        count = len(values)
        mean = sum(values) / count
        if count >= 2:
            std = math.sqrt(sum((value - mean) ** 2 for value in values) / (count - 1))
            ci95 = 1.96 * std / math.sqrt(count)
        else:
            std = 0.0
            ci95 = 0.0

        summary[algorithm].append(
            {
                "trial": trial,
                "n": count,
                "mean": mean,
                "std": std,
                "ci95": ci95,
            }
        )

    for algorithm in summary:
        summary[algorithm].sort(key=lambda item: item["trial"])

    return summary


def ordered_algorithms(summary):
    present = list(summary.keys())
    ordered = [algo for algo in DEFAULT_ALGO_ORDER if algo in present]
    ordered.extend(sorted(algo for algo in present if algo not in DEFAULT_ALGO_ORDER))
    return ordered


def infer_title(rows, title_override=None):
    if title_override:
        return title_override
    envs = sorted({row["env"] for row in rows})
    return envs[0] if envs else "plot"


def make_plot(summary, output_path, title):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for algorithm in ordered_algorithms(summary):
        items = summary[algorithm]
        xs = [item["trial"] / 1000.0 for item in items]
        ys = [item["mean"] for item in items]
        errs = [item["ci95"] for item in items]
        color = DEFAULT_COLORS.get(algorithm)

        ax.plot(xs, ys, linewidth=2.2, label=algorithm, color=color)
        ax.fill_between(
            xs,
            [y - e for y, e in zip(ys, errs)],
            [y + e for y, e in zip(ys, errs)],
            alpha=0.18,
            color=color,
        )

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Number of trials (x1000)")
    ax.set_ylabel("Mean MC return across runs")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def print_final_summary(summary):
    rows = []
    for algorithm, items in summary.items():
        if not items:
            continue
        last = items[-1]
        rows.append((algorithm, last["mean"], last["ci95"], last["trial"], last["n"]))

    rows.sort(key=lambda item: item[1], reverse=True)
    print("Final checkpoint summary:")
    for algorithm, mean, ci95, trial, count in rows:
        print(
            f"  {algorithm:8s} trial={trial:5d}  "
            f"mean={mean:8.3f}  ci95={ci95:6.3f}  runs={count}"
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Plot Taxi 4-algorithm MC mean curves with 95%% confidence intervals."
    )
    parser.add_argument(
        "--input",
        default="results_taxi_4alg.csv",
        help="Path to the experiment CSV.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("plots", "taxi_mc_mean_ci95.pdf"),
        help="Output figure path.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional plot title override.",
    )
    return parser


def main():
    args = build_parser().parse_args()

    rows = load_rows(args.input)
    if not rows:
        raise ValueError(f"{args.input}: no data rows found")

    summary = summarize(rows)
    title = infer_title(rows, args.title)
    make_plot(summary, args.output, title)
    print(f"Wrote plot to {args.output}")
    print_final_summary(summary)


if __name__ == "__main__":
    main()
