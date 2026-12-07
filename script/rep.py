import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configurazione
CSV_FILE = "../results/raw_timings.csv"
SCHEDULES = [
    "static",
    "dynamic_1",
    "dynamic_2",
    "dynamic_8",
    "dynamic_64",
    "guided"
]
ALGORITHMS = {
    "Merge": "par_merge",
    "Binary": "par_bin"
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--csv", default=CSV_FILE)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Nome del grafo
    df["graph"] = df["dataset"].apply(
        lambda x: Path(str(x)).stem
    )

    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    df["threads"] = pd.to_numeric(df["threads"], errors="coerce")
    df = df.dropna(subset=["time_s", "threads"])
    df = df[df["time_s"] > 0]

    # Filtra il numero di thread scelto
    data = df[
        (df["threads"] == args.threads)
        & (df["algorithm"].isin(ALGORITHMS.values()))
        & (df["schedule"].isin(SCHEDULES))
    ].copy()

    if data.empty:
        print("Nessun dato trovato per", args.threads, "thread.")
        return

    # Mediana separata per grafo, algoritmo e scheduling
    stats = (
        data.groupby(["graph", "algorithm", "schedule"])["time_s"]
        .median()
        .reset_index()
    )

    graphs = sorted(stats["graph"].unique())

    # Grafici: un pannello Merge e uno Binary
    fig, axes = plt.subplots(
        1, 2,
        figsize=(max(12, len(graphs) * 2), 5),
        sharey=True
    )

    colors = {
    "static": "#4E79A7",      # blu
    "dynamic_1": "#F28E2B",   # arancione
    "dynamic_2": "#E15759",   # rosso
    "dynamic_8": "#76B7B2",   # turchese
    "dynamic_64": "#59A14F",  # verde
    "guided": "#B07AA1"       # viola
} 
    x = np.arange(len(graphs))
    width = 0.12

    for ax, (name, algorithm) in zip(axes, ALGORITHMS.items()):
        subset = stats[stats["algorithm"] == algorithm]

        for i, schedule in enumerate(SCHEDULES):
            values = []

            for graph in graphs:
                row = subset[
                    (subset["graph"] == graph)
                    & (subset["schedule"] == schedule)
                ]

                values.append(
                    row["time_s"].iloc[0] if not row.empty else np.nan
                )

            ax.bar(
                x + (i - (len(SCHEDULES) - 1) / 2) * width,
                values,
                width,
                label=schedule,
                color=colors[schedule]
            )

        ax.set_title(name)
        ax.set_ylabel("Tempo mediano (s)")
        ax.set_xticks(x)
        ax.set_xticklabels(graphs, rotation=35, ha="right")
        ax.set_yscale("log")
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               ncol=4, bbox_to_anchor=(0.5, 1.05))

    fig.suptitle(
        f"Scheduling comparison - {args.threads} threads",
        y=1.13
    )

    fig.tight_layout()
    output = f"results_analysis/scheduling_comparison_{args.threads}_threads.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"\nMigliore scheduling con {args.threads} thread:")
    print("(valore più basso della mediana)\n")

    for name, algorithm in ALGORITHMS.items():
        subset = stats[stats["algorithm"] == algorithm]

        for graph in graphs:
            rows = subset[subset["graph"] == graph]

            if rows.empty:
                continue

            best = rows.loc[rows["time_s"].idxmin()]

            print(
                f"{graph:30} | {name:7} | "
                f"{best['schedule']:10} | "
                f"{best['time_s']:.6f} s"
            )

    print(f"\nGrafico salvato in: {output}")


if __name__ == "__main__":
    main()

