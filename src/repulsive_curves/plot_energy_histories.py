from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_energy_histories_from_npzs(
    paths: list[str | Path],
    *,
    labels: list[str],
    title_iter: str | None = None,
    title_time: str | None = None,
) -> None:
    """
    Plot two figures:
      1. Energy vs iterate
      2. Energy vs cumulative wall-clock time

    All runs are plotted together on each figure.

    If a run converged, mark its final plotted point with a red x.
    """
    if len(labels) != len(paths):
        raise ValueError("labels must have the same length as paths.")

    runs: list[tuple[np.ndarray, np.ndarray, str, bool]] = []

    for path, label in zip(paths, labels):
        path = Path(path)

        with np.load(path, allow_pickle=False) as data:
            energies = np.asarray(data["energies"], dtype=np.float64)
            step_durations = np.asarray(data["step_durations"], dtype=np.float64)
            cumulative_time = np.concatenate(([0.0], np.cumsum(step_durations)))

            if cumulative_time.shape[0] != energies.shape[0]:
                raise ValueError(
                    f"In file {path!r}, cumulative time length "
                    f"({cumulative_time.shape[0]}) does not match energies length "
                    f"({energies.shape[0]})."
                )

            converged = bool(np.asarray(data["converged"]).item())

            runs.append((energies, cumulative_time, label, converged))

    converged_handle = Line2D(
        [],
        [],
        color="red",
        marker="x",
        linestyle="None",
        markersize=8,
        markeredgewidth=2,
        label="converged",
    )

    # ------------------------------------------------------------
    # Energy vs iterate
    # ------------------------------------------------------------
    fig_iter, ax_iter = plt.subplots(figsize=(8, 5))

    any_converged_iter = False

    for energies, _, label, converged in runs:
        x_iter = np.arange(energies.size, dtype=np.int64)

        # No dots on the iteration plot.
        ax_iter.plot(x_iter, energies, label=label)

        if converged:
            any_converged_iter = True
            ax_iter.plot(
                x_iter[-1],
                energies[-1],
                color="red",
                marker="x",
                linestyle="None",
                markersize=8,
                markeredgewidth=2,
            )

    ax_iter.set_xlabel("Iterate")
    ax_iter.set_ylabel("Energy")
    ax_iter.set_title(title_iter or "Energy vs iterate")
    ax_iter.grid(True, linestyle="--", linewidth=0.7)

    run_legend = ax_iter.legend(loc="best")
    if any_converged_iter:
        ax_iter.add_artist(run_legend)
        ax_iter.legend(handles=[converged_handle], loc="upper right")

    fig_iter.tight_layout()

    # ------------------------------------------------------------
    # Energy vs cumulative wall-clock time
    # ------------------------------------------------------------
    fig_time, ax_time = plt.subplots(figsize=(8, 5))

    any_converged_time = False

    for energies, cumulative_time, label, converged in runs:
        ax_time.plot(
            cumulative_time,
            energies,
            marker="o",
            markersize=3,
            label=label,
        )

        if converged:
            any_converged_time = True
            ax_time.plot(
                cumulative_time[-1],
                energies[-1],
                color="red",
                marker="x",
                linestyle="None",
                markersize=8,
                markeredgewidth=2,
            )

    ax_time.set_xlabel("Cumulative wall-clock time (s)")
    ax_time.set_ylabel("Energy")
    ax_time.set_title(title_time or "Energy vs cumulative time")
    ax_time.grid(True, linestyle="--", linewidth=0.7)

    run_legend = ax_time.legend(loc="best")
    if any_converged_time:
        ax_time.add_artist(run_legend)
        ax_time.legend(handles=[converged_handle], loc="upper right")

    fig_time.tight_layout()

    plt.show()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot energies from saved gradient flow .npz files."
    )
    parser.add_argument(
        "npz_paths",
        nargs="+",
        help="One or more saved run .npz files.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Legend labels, one per .npz file, in the same order as npz_paths.",
    )
    parser.add_argument(
        "--title-iter",
        default=None,
        help="Optional title for the energy-vs-iterate plot.",
    )
    parser.add_argument(
        "--title-time",
        default=None,
        help="Optional title for the energy-vs-time plot.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if len(args.labels) != len(args.npz_paths):
        raise ValueError(
            "--labels must contain exactly one label per .npz path."
        )

    plot_energy_histories_from_npzs(
        args.npz_paths,
        labels=args.labels,
        title_iter=args.title_iter,
        title_time=args.title_time,
    )


if __name__ == "__main__":
    main()