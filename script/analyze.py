#!/usr/bin/env python3
"""
Analisi benchmark counting triangles.

Uso:
    python analyze.py /percorso/al/file.csv

Oppure modifica INPUT_FILE qui sotto e lancia:
    python analyze.py

Il CSV deve contenere:
dataset,threads,schedule,algorithm,run,time_s

Scheduling attesi: static, dynamic_2, dynamic_64, guided
Algoritmi attesi: seq_merge, seq_bin, par_merge, par_bin
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# CONFIGURAZIONE
# ---------------------------------------------------------------------

# Se non passi il CSV da riga di comando, viene usato questo percorso.
INPUT_FILE = "../results/raw_timings.csv"

OUTPUT_DIR = "results_analysis"

THREADS = [1, 2, 4, 8, 16, 32, 64]

SCHEDULES = ["static", "dynamic_2", "dynamic_64", "guided"]
STRONG_SCALING_SCHEDULE = "dynamic_64"

SEQUENTIAL_ALGORITHMS = {
    "Merge": "seq_merge",
    "Binary": "seq_bin",
}

PARALLEL_ALGORITHMS = {
    "Merge": "par_merge",
    "Binary": "par_bin",
}

DPI = 300

plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


# ---------------------------------------------------------------------
# LETTURA E VALIDAZIONE CSV
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "dataset", "threads", "schedule", "algorithm", "run", "time_s"
]


def load_data(filename: Path) -> pd.DataFrame:
    """Legge il CSV e gestisce anche una barra rovesciata finale per riga."""

    if not filename.is_file():
        raise FileNotFoundError(
            f"File CSV non trovato: {filename}\n"
            "Controlla il percorso oppure passalo come argomento."
        )

    # Rimuove eventuali '\' finali presenti dopo ogni riga (se il file
    # è stato esportato/copiatocon questo carattere), poi legge il CSV.
    cleaned_lines = []
    with filename.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.endswith("\\"):
                line = line[:-1]
            cleaned_lines.append(line)

    from io import StringIO
    content = "\n".join(cleaned_lines)

    try:
        df = pd.read_csv(StringIO(content), sep=",", skipinitialspace=True)
    except Exception as exc:
        raise ValueError(
            f"Impossibile leggere il CSV '{filename}'. "
            "Verifica che ogni riga abbia 6 colonne e che i campi "
            "non contengano virgole non racchiuse tra virgolette."
        ) from exc

    df.columns = [str(c).strip().lstrip("\\").strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonne mancanti nel CSV: {missing}\n"
            f"Colonne trovate: {list(df.columns)}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    for col in ["threads", "run", "time_s"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["dataset"] = df["dataset"].astype(str).str.strip()
    df["schedule"] = df["schedule"].astype(str).str.strip()
    df["algorithm"] = df["algorithm"].astype(str).str.strip()

    # Elimina righe vuote/non valide, ma segnala quante ne sono state scartate.
    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    dropped = before - len(df)
    if dropped:
        print(f"[ATTENZIONE] Scartate {dropped} righe vuote o non numeriche.")

    df["threads"] = df["threads"].astype(int)
    df["run"] = df["run"].astype(int)
    df["time_s"] = df["time_s"].astype(float)

    # Nome del grafo ricavato dal nome file del dataset.
    df["graph"] = df["dataset"].apply(
        lambda value: Path(value).stem
    )

    if df.empty:
        raise ValueError("Il CSV non contiene misurazioni valide.")

    if (df["time_s"] <= 0).any():
        raise ValueError("Trovati tempi nulli o negativi: controlla time_s.")

    return df


# ---------------------------------------------------------------------
# UTILITÀ GRAFICI
# ---------------------------------------------------------------------

def save_plot(fig, output_dir: Path, filename: str) -> None:
    plt.yscale("log")
    fig.tight_layout()
    fig.savefig(output_dir / filename, bbox_inches="tight")
    plt.close(fig)


def median_table(df, group_columns):
    return (
        df.groupby(group_columns, as_index=False)["time_s"]
        .median()
    )


# ---------------------------------------------------------------------
# 1. SEQUENZIALE: MERGE VS BINARY, TUTTI I GRAFI
# ---------------------------------------------------------------------

def plot_sequential(df, output_dir):
    data = df[df["algorithm"].isin(SEQUENTIAL_ALGORITHMS.values())].copy()

    if data.empty:
        print("[ATTENZIONE] Nessun dato sequenziale: salto grafico 1.")
        return

    medians = median_table(data, ["graph", "algorithm"])
    graphs = sorted(data["graph"].unique())

    x = np.arange(len(graphs))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8, len(graphs) * 1.25), 4.8))

    for offset, (label, algorithm), color in zip(
        [-width / 2, width / 2],
        SEQUENTIAL_ALGORITHMS.items(),
        ["#377eb8", "#ff7f00"],
    ):
        values = []
        for graph in graphs:
            row = medians[
                (medians["graph"] == graph)
                & (medians["algorithm"] == algorithm)
            ]
            values.append(row["time_s"].iloc[0] if not row.empty else np.nan)

        ax.bar(x + offset, values, width, label=label, color=color)

    ax.set_title("Sequential algorithms: Merge vs Binary")
    ax.set_xlabel("Graph")
    ax.set_ylabel("Median execution time (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(graphs, rotation=30, ha="right")
    ax.legend(frameon=False)

    save_plot(fig, output_dir, "01_sequential_merge_vs_binary.png")


# ---------------------------------------------------------------------
# 2. STRONG SCALING: DUE IMMAGINI, MERGE E BINARY
# ---------------------------------------------------------------------

def plot_strong_scaling(df, output_dir):
    data = df[
        (df["schedule"] == STRONG_SCALING_SCHEDULE)
        & (df["algorithm"].isin(PARALLEL_ALGORITHMS.values()))
        & (df["threads"].isin(THREADS))
    ].copy()

    if data.empty:
        print(
            f"[ATTENZIONE] Nessun dato per strong scaling con "
            f"schedule='{STRONG_SCALING_SCHEDULE}'."
        )
        return

    medians = median_table(data, ["graph", "algorithm", "threads"])

    for label, algorithm in PARALLEL_ALGORITHMS.items():
        subset = medians[medians["algorithm"] == algorithm]

        if subset.empty:
            print(f"[ATTENZIONE] Nessun dato strong scaling per {label}.")
            continue

        fig, ax = plt.subplots(figsize=(8.5, 5))

        for graph in sorted(subset["graph"].unique()):
            graph_data = subset[subset["graph"] == graph].set_index("threads")

            if 1 not in graph_data.index:
                print(
                    f"[ATTENZIONE] {graph}/{label}: manca il dato a 1 thread; "
                    "curva non disegnata."
                )
                continue

            baseline = graph_data.loc[1, "time_s"]
            speedups = [
                baseline / graph_data.loc[t, "time_s"]
                if t in graph_data.index else np.nan
                for t in THREADS
            ]

            ax.plot(
                THREADS, speedups,
                marker="o", linewidth=1.7, markersize=4,
                label=graph
            )

        ax.plot(
            THREADS, THREADS,
            linestyle="--", color="gray", linewidth=1.2,
            label="Ideal speedup"
        )

        ax.set_xscale("log", base=2)
        ax.set_xticks(THREADS)
        ax.set_xticklabels([str(t) for t in THREADS])
        ax.set_xlabel("Number of threads")
        ax.set_ylabel("Speedup (T1 / Tn)")
        ax.set_title(f"Strong scaling - {label} ({STRONG_SCALING_SCHEDULE})")
        ax.legend(frameon=False, loc="best")

        save_plot(
            fig, output_dir,
            f"02_strong_scaling_{label.lower()}.png"
        )


# ---------------------------------------------------------------------
# 3. SCHEDULING: TUTTI I GRAFI, 64 THREAD, MERGE E BINARY
# ---------------------------------------------------------------------

def plot_scheduling(df, output_dir):
    data = df[
        (df["algorithm"].isin(PARALLEL_ALGORITHMS.values()))
        & (df["schedule"].isin(SCHEDULES))
        & (df["threads"] == 64)
    ].copy()

    if data.empty:
        print(
            "[ATTENZIONE] Nessun dato per confronto scheduling a 64 thread."
        )
        return

    medians = median_table(data, ["graph", "algorithm", "schedule"])
    graphs = sorted(data["graph"].unique())

    fig, axes = plt.subplots(
        1, 2,
        figsize=(max(11, len(graphs) * 2.0), 4.8),
        sharey=True
    )

    colors = ["#377eb8", "#ff7f00", "#4daf4a", "#984ea3"]
    x = np.arange(len(graphs))
    width = 0.19

    for ax, (label, algorithm) in zip(axes, PARALLEL_ALGORITHMS.items()):
        subset = medians[medians["algorithm"] == algorithm]

        for i, schedule in enumerate(SCHEDULES):
            values = []
            for graph in graphs:
                row = subset[
                    (subset["graph"] == graph)
                    & (subset["schedule"] == schedule)
                ]
                values.append(row["time_s"].iloc[0] if not row.empty else np.nan)

            ax.bar(
                x + (i - 1.5) * width,
                values,
                width,
                label=schedule,
                color=colors[i]
            )
        ax.set_yscale("log")
        
        ax.set_title(label)
        ax.set_xlabel("Graph")
        ax.set_ylabel("Median execution time (s)")
        ax.set_xticks(x)
        ax.set_xticklabels(graphs, rotation=35, ha="right")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.04)
    )
    fig.suptitle("Scheduling comparison - 64 threads", y=1.12)

    save_plot(fig, output_dir, "03_scheduling_comparison_64_threads.png")


# ---------------------------------------------------------------------
# 4. STATISTICHE: MEDIA, P90 E RUN SOPRA P90
# ---------------------------------------------------------------------

def calculate_statistics(df, output_dir):
    group_columns = ["graph", "threads", "schedule", "algorithm"]

    stats = (
        df.groupby(group_columns)["time_s"]
        .agg(
            median="median",
            p90=lambda values: values.quantile(0.90),
            std="std",
            min="min",
            max="max",
            count="count",
        )
        .reset_index()
    )

    stats.to_csv(output_dir / "statistics.csv", index=False)

    # Un run è segnalato se il suo tempo è strettamente superiore al P90
    # della propria configurazione.
    with_p90 = df.merge(
        stats[group_columns + ["p90"]],
        on=group_columns,
        how="left"
    )
    outliers = with_p90[with_p90["time_s"] > with_p90["p90"]].copy()
    outliers.to_csv(output_dir / "runs_above_p90.csv", index=False)

    print("\nSTATISTICHE PER CONFIGURAZIONE")
    print(f"Configurazioni analizzate: {len(stats)}")
    print(f"Run totali: {len(df)}")
    print(f"Run sopra il P90: {len(outliers)}")
    print(f"Statistiche: {output_dir / 'statistics.csv'}")
    print(f"Run sopra P90: {output_dir / 'runs_above_p90.csv'}")

    # Tabella riepilogativa leggibile anche da terminale.
    print("\nPrime righe delle statistiche:")
    print(stats.head(20).to_string(index=False))


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera grafici e statistiche dai risultati CSV."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=INPUT_FILE,
        help=f"Percorso CSV (default: {INPUT_FILE})"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser()
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = load_data(csv_path)
    except Exception as exc:
        print(f"\nERRORE: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"CSV letto: {csv_path.resolve()}")
    print(f"Grafi: {df['graph'].nunique()}")
    print(f"Misurazioni valide: {len(df)}")
    print(f"Scheduling trovati: {sorted(df['schedule'].unique())}")
    print(f"Algoritmi trovati: {sorted(df['algorithm'].unique())}")
    print(f"Thread trovati: {sorted(df['threads'].unique())}")

    plot_sequential(df, output_dir)
    plot_strong_scaling(df, output_dir)
    plot_scheduling(df, output_dir)
    calculate_statistics(df, output_dir)

    print(f"\nFATTO. Output salvati in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
