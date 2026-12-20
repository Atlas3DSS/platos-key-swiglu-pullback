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
import struct
import zlib
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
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


def _rankdata(values: Sequence[float]) -> np.ndarray:
    """Compute average-tie ranks (1-indexed) using a stable mergesort.

    Args:
        values: Input sequence of numeric observations.

    Returns:
        One-dimensional ``float64`` array of average ranks matching ``values``.
    """
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_r(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length sequences.

    Args:
        x: First numeric sequence.
        y: Second numeric sequence.

    Returns:
        Spearman rank correlation coefficient in ``[-1.0, 1.0]``, or ``0.0``
        when either sequence has zero variance.
    """
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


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
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {png_path}")
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    pos = 8
    phys_written = False
    phys_payload = struct.pack(">IIB", 11811, 11811, 1)
    phys_crc = zlib.crc32(b"pHYs" + phys_payload) & 0xFFFFFFFF
    phys_chunk = (
        struct.pack(">I", len(phys_payload))
        + b"pHYs"
        + phys_payload
        + struct.pack(">I", phys_crc)
    )
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype in (b"tEXt", b"zTXt", b"iTXt", b"pHYs"):
            continue
        crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        out.extend(
            struct.pack(">I", length)
            + ctype
            + cdata
            + struct.pack(">I", crc)
        )
        if ctype == b"IHDR" and not phys_written:
            out.extend(phys_chunk)
            phys_written = True
    png_path.write_bytes(bytes(out))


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
        t_s = np.array(
            [int(r["frame_in_utt"]) * EXACT_FRAME_DURATION_S for r in rows],
            dtype=np.float64,
        )
        truth = np.array(
            [float(r["donor_true_fp32"]) for r in rows],
            dtype=np.float64,
        )
        dual = np.array(
            [float(r["pred_dualweight_swiglu"]) for r in rows],
            dtype=np.float64,
        )
        ridge = np.array(
            [float(r["pred_direct_ridge"]) for r in rows],
            dtype=np.float64,
        )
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
