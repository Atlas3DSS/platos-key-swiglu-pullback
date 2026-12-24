#!/usr/bin/env python3
"""Pure-CPU 12.5 Hz speech trait meter driven by Experiment 01 CSV traces.

Reads Experiment 01 frame traces from
``experiments/01_speech_switch_pullback/per_frame_17traits_predictions.csv``
and computes unseen-utterance Spearman rank correlations for
``DualWeight_SwiGLU`` versus ``DirectRidge`` and ``TwoLayerNorm``, with
optional 300 DPI PNG rendering free of PNG text metadata chunks.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from atomic_stdlib import (
    rankdata as _rankdata,
    rewrite_clean_png_300dpi_bytes,
    spearman_r,
)

DEFAULT_CSV = (
    REPO_ROOT
    / "experiments"
    / "01_speech_switch_pullback"
    / "per_frame_17traits_predictions.csv"
)
DEFAULT_NEURONS = ("L26#1854", "L26#2805")
EXACT_FRAME_DURATION_S = 1920.0 / 24000.0
EXACT_CODEC_RATE_HZ = 24000.0 / 1920.0
OKABE_ITO = {
    "truth": "#111111",
    "dual": "#0072B2",
    "ridge": "#D55E00",
    "twoln": "#CC79A7",
}


def load_utterance_traces(
    csv_path: pathlib.Path,
    cid: str,
    neurons: Tuple[str, ...] = DEFAULT_NEURONS,
) -> Dict[str, List[Dict[str, str]]]:
    """Load frame-ordered prediction rows for one utterance and neuron set.

    Args:
        csv_path: Path to ``per_frame_17traits_predictions.csv``.
        cid: Utterance clip identifier (for example ``"arctic_a0096"``).
        neurons: Tuple of neuron IDs to extract.

    Returns:
        Mapping from each neuron ID to its list of CSV row dicts sorted by
        ascending ``frame_in_utt``.

    Raises:
        OSError: If ``csv_path`` cannot be opened for reading.
    """
    traces: Dict[str, List[Dict[str, str]]] = {nid: [] for nid in neurons}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["cid"] == cid and row["neuron_id"] in traces:
                traces[row["neuron_id"]].append(row)
    for nid in neurons:
        traces[nid].sort(key=lambda r: int(r["frame_in_utt"]))
    return traces


def summarize_utterance(
    csv_path: pathlib.Path,
    cid: str,
    neurons: Tuple[str, ...] = DEFAULT_NEURONS,
) -> Dict[str, object]:
    """Summarize unseen-utterance frame correlations across decoders.

    Args:
        csv_path: Path to ``per_frame_17traits_predictions.csv``.
        cid: Utterance clip identifier.
        neurons: Tuple of neuron IDs to summarize.

    Returns:
        JSON-serializable summary dictionary containing exact codec clock
        metadata, per-neuron Spearman correlations, and the epistemic flag.

    Raises:
        ValueError: If any requested neuron has zero rows for ``cid``.
    """
    traces = load_utterance_traces(csv_path, cid, neurons)
    per_neuron: Dict[str, Dict[str, object]] = {}
    for nid, rows in traces.items():
        if not rows:
            raise ValueError(
                f"No rows found for cid={cid!r}, neuron_id={nid!r}"
            )
        truth = [float(r["donor_true_fp32"]) for r in rows]
        dual = [float(r["pred_dualweight_swiglu"]) for r in rows]
        ridge = [float(r["pred_direct_ridge"]) for r in rows]
        twoln = [float(r["pred_two_layernorm"]) for r in rows]
        duration_s = int(rows[-1]["frame_in_utt"]) * EXACT_FRAME_DURATION_S
        per_neuron[nid] = {
            "trait": rows[0]["trait"],
            "n_frames": len(rows),
            "duration_s": round(duration_s, 4),
            "spearman_dualweight_swiglu": round(spearman_r(truth, dual), 4),
            "spearman_direct_ridge": round(spearman_r(truth, ridge), 4),
            "spearman_two_layernorm": round(spearman_r(truth, twoln), 4),
        }
    return {
        "cid": cid,
        "codec_clock_exact_hz": EXACT_CODEC_RATE_HZ,
        "codec_clock_ratio": "24000 / 1920",
        "wav_pairing_status": "PENDING_PVFT_TTS_WRITE_DIAG_01_AND_CODEX_AUDIT",
        "neurons": per_neuron,
        "certifies_zero_unknowns": False,
    }


def _rewrite_clean_png_300dpi(png_path: pathlib.Path) -> None:
    """Strip PNG text chunks and inject a 300 DPI ``pHYs`` chunk in place.

    Args:
        png_path: Path to an existing PNG file to rewrite cleanly.

    Raises:
        ValueError: If ``png_path`` does not start with a valid PNG signature.
    """
    clean_bytes, _, _ = rewrite_clean_png_300dpi_bytes(png_path.read_bytes())
    png_path.write_bytes(clean_bytes)


def render_meter_png(
    csv_path: pathlib.Path,
    cid: str,
    out_path: pathlib.Path,
) -> None:
    """Render a clean 300 DPI two-panel 12.5 Hz trait meter PNG.

    Args:
        csv_path: Path to ``per_frame_17traits_predictions.csv``.
        cid: Utterance clip identifier to plot.
        out_path: Destination PNG file path.

    Raises:
        ValueError: If the rendered PNG fails signature validation.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces = load_utterance_traces(csv_path, cid, DEFAULT_NEURONS)
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 5.8), dpi=300, sharex=True)
    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        top=0.88,
        bottom=0.12,
        hspace=0.34,
    )
    for ax, nid in zip(axes, DEFAULT_NEURONS):
        rows = traces[nid]
        t_s = [int(r["frame_in_utt"]) * EXACT_FRAME_DURATION_S for r in rows]
        truth = [float(r["donor_true_fp32"]) for r in rows]
        dual = [float(r["pred_dualweight_swiglu"]) for r in rows]
        ridge = [float(r["pred_direct_ridge"]) for r in rows]
        r_dual = spearman_r(truth, dual)
        r_ridge = spearman_r(truth, ridge)
        ax.plot(
            t_s,
            truth,
            color=OKABE_ITO["truth"],
            linewidth=1.8,
            label="Donor 0.6B Truth (FP32)",
        )
        ax.plot(
            t_s,
            dual,
            color=OKABE_ITO["dual"],
            linewidth=1.6,
            linestyle="--",
            label=f"DualWeight_SwiGLU (r={r_dual:+.3f})",
        )
        ax.plot(
            t_s,
            ridge,
            color=OKABE_ITO["ridge"],
            linewidth=1.3,
            alpha=0.9,
            label=f"DirectRidge (r={r_ridge:+.3f})",
        )
        ax.set_title(
            f"{rows[0]['trait']} ({nid}) - Unseen {cid}",
            loc="left",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_ylabel("Activation")
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, fontsize=8.0)
    axes[-1].set_xlabel(
        "Time (s) at exact 12.5 Hz codec clock "
        "(24,000 / 1,920 = 80 ms/frame)"
    )
    fig.suptitle(
        f"Read-PASS vs Linear-FAIL 12.5 Hz Frame Meter ({cid}) "
        "- WAV Pairing Pending Write-Diag",
        fontsize=10.8,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, format="png", facecolor="white")
    plt.close(fig)
    _rewrite_clean_png_300dpi(out_path)


def main() -> int:
    """Parse CLI arguments, summarize an utterance, and optionally plot PNG.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Pure-CPU 12.5 Hz speech trait meter from Experiment 01 traces."
        )
    )
    parser.add_argument("--csv", type=pathlib.Path, default=DEFAULT_CSV)
    parser.add_argument("--cid", type=str, default="arctic_a0096")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    summary = summarize_utterance(args.csv, args.cid)
    if args.out is not None:
        render_meter_png(args.csv, args.cid, args.out)
        summary["rendered_png"] = str(args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
