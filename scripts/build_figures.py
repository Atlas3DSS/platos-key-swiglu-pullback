#!/usr/bin/env python3
"""Deterministically build all five publication figures from local CSV/JSONs.

Pure CPU only, zero random jitter, Okabe-Ito colorblind-safe palette,
exact 11811 x 11811 pHYs (300 DPI), valid PNG chunk CRCs, and 0 PNG text
metadata chunks.
"""
from __future__ import annotations

import csv
import json
import pathlib
import statistics
import struct
import zlib
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXP01_DIR = REPO_ROOT / "experiments" / "01_speech_switch_pullback"
EXP02_DIR = REPO_ROOT / "experiments" / "02_cross_family_text_pullback"
EXP04_DIR = REPO_ROOT / "experiments" / "04_speech_prosody_mosaic_stage0"
EXP05_DIR = REPO_ROOT / "experiments" / "05_speech_talker_vs_text_tts_part2"
EXP06_DIR = REPO_ROOT / "experiments" / "06_global_text_manifold_dual_h3_part1"
FIGURES_DIR = REPO_ROOT / "figures"
BASE_ART_PATH = FIGURES_DIR / "assets" / "platos_flashlight_base.png"

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#111111",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#7F8C8D",
}

TEXT_PNG_CHUNKS = {b"tEXt", b"zTXt", b"iTXt"}


def _rankdata(values: Sequence[float]) -> np.ndarray:
    """Compute 1-indexed average-tie ranks using stable mergesort.

    Args:
        values: Input numeric sequence.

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
        Spearman correlation coefficient in ``[-1.0, 1.0]``, or ``0.0`` when
        either sequence has zero variance.
    """
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def _style_ax(ax: plt.Axes) -> None:
    """Apply consistent publication spine and tick styling to an axis.

    Args:
        ax: Target Matplotlib ``Axes`` object to style in place.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#222222", labelsize=8.5)
    ax.set_axisbelow(True)


def save_clean_png(
    fig: plt.Figure,
    out_path: pathlib.Path,
    dpi: int = 300,
    facecolor: str = "white",
) -> Dict[str, Any]:
    """Save figure and rewrite PNG with 300 DPI ``pHYs`` and zero text chunks.

    Args:
        fig: Matplotlib figure to serialize and close.
        out_path: Destination PNG file path.
        dpi: Rasterization dots-per-inch resolution.
        facecolor: Background fill color passed to ``fig.savefig``.

    Returns:
        Metadata dictionary with relative path, pixel width/height, and pHYs.

    Raises:
        ValueError: If Matplotlib emits an invalid PNG signature.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(
        tmp_path,
        dpi=dpi,
        format="png",
        facecolor=facecolor,
        edgecolor="none",
    )
    plt.close(fig)

    raw = tmp_path.read_bytes()
    tmp_path.unlink()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature generated for {out_path}")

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

    width = 0
    height = 0
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype in TEXT_PNG_CHUNKS or ctype == b"pHYs":
            continue
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", cdata[:8])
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

    out_path.write_bytes(bytes(out))
    return {
        "path": str(out_path.relative_to(REPO_ROOT)),
        "width": width,
        "height": height,
        "phys": [11811, 11811],
    }


def load_csv_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        List of row dictionaries keyed by header column names.

    Raises:
        OSError: If ``path`` cannot be read.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_fig_architecture() -> Dict[str, Any]:
    """Render the conceptual architecture diagram with audited callouts.

    Returns:
        Clean PNG receipt dictionary returned by ``save_clean_png``.
    """
    art_rgb = np.asarray(
        Image.open(BASE_ART_PATH).convert("RGB"),
        dtype=np.float32,
    )
    # Use clean off-white paper tone matching the outer edges of the artwork
    bg_rgb = np.median(
        np.concatenate(
            [
                art_rgb[:8, :, :].reshape(-1, 3),
                art_rgb[-8:, :, :].reshape(-1, 3),
            ],
            axis=0,
        ),
        axis=0,
    )
    bg_hex = "#{:02x}{:02x}{:02x}".format(
        int(bg_rgb[0]),
        int(bg_rgb[1]),
        int(bg_rgb[2]),
    )
    # Feather top/bottom 40 px into bg_rgb so the extended canvas is seamless
    h_art = art_rgb.shape[0]
    fade = np.ones((h_art, 1, 1), dtype=np.float32)
    n_fade = 40
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)[:, None, None]
    fade[:n_fade] = ramp
    fade[-n_fade:] = ramp[::-1]
    blended = art_rgb * fade + bg_rgb[None, None, :] * (1.0 - fade)
    art = np.clip(blended, 0, 255).astype(np.uint8)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(15.0, 9.6), dpi=300, facecolor=bg_hex)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=bg_hex)
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(-1.6, 10.4)
    ax.axis("off")

    # Place editorial artwork cleanly in y in [0.2, 9.2] (16:9 ratio)
    ax.imshow(
        art,
        extent=(0.0, 16.0, 0.2, 9.2),
        aspect="auto",
        interpolation="lanczos",
        zorder=1,
    )

    # Top title banner
    ax.text(
        0.45,
        9.92,
        "Plato's Flashlight: Surviving Speech-to-Speech Rigid O(d) Mosaic "
        "& SwiGLU Pullback vs. Falsified Boundaries",
        fontsize=12.2,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        0.45,
        9.46,
        "Intermediate Audited Checkpoint (Codex 0 CRIT; zero stock weights "
        "redistributed; certifies_zero_unknowns: false) — Building on "
        "Vivien Cheng et al. (Stanford Hazy Research)",
        fontsize=8.3,
        color="#475569",
        ha="left",
        va="center",
        zorder=5,
    )

    # Callout 1: Left - Flashlight beam
    ax.text(
        0.45,
        8.25,
        "ZERO-SKEW RIGID O(d) BEAM\n"
        "• Orthogonal Procrustes + Simultaneous-GPA\n"
        "• FIT-only centering, zero held-out peer leakage\n"
        "• Orth error <= 5.52e-14 (replay diff 0.0)\n"
        "• Text LLM 0-bit null variance = 0.0e+00",
        fontsize=8.0,
        color="#0F172A",
        va="top",
        ha="left",
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.50",
            "facecolor": "#FFFBF0",
            "edgecolor": OI["orange"],
            "linewidth": 1.3,
        },
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(2.75, 5.95),
        xytext=(2.30, 6.95),
        arrowprops={"arrowstyle": "->", "color": OI["orange"], "lw": 1.5},
        zorder=6,
    )

    # Callout 2: Top-Right - Surviving Speech Mosaic
    ax.text(
        10.75,
        8.88,
        "SURVIVED: SPEECH-TO-SPEECH MOSAIC\n"
        "• Stage 0 (Whisper · WavLM · Qwen3-TTS-Tok):\n"
        "  Unseen carrier +0.3312 (p=0.0042), seed +0.8431,\n"
        "  double-OOD +0.3392, GPA +0.6423 / +0.7248,\n"
        "  100% contour LOO; voiceless F0=0 seam pinned\n"
        "• Part 2 Talker Anchor (0.6B <-> 1.7B):\n"
        "  Stiefel +0.8884 / +0.9238, RSA +0.9748, tax 0.0009",
        fontsize=7.8,
        color="#0F172A",
        va="top",
        ha="left",
        linespacing=1.32,
        bbox={
            "boxstyle": "round,pad=0.50",
            "facecolor": "#F0F9FF",
            "edgecolor": OI["blue"],
            "linewidth": 1.4,
        },
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(10.20, 6.28),
        xytext=(11.15, 7.20),
        arrowprops={"arrowstyle": "->", "color": OI["blue"], "lw": 1.5},
        zorder=6,
    )

    # Callout 3: Lower-Left - Surviving Sparse SwiGLU Pullback
    ax.text(
        0.45,
        1.55,
        "SURVIVED: SPARSE SwiGLU PULLBACK\n"
        "• 17/17 sparse speech switches (12.5 Hz clock):\n"
        "  +0.9159 vs +0.6007 DirectRidge (Holm p=4.58e-05)\n"
        "  8.2 KB/neuron (61.4 KB adapter), donor evicted\n"
        "• Whispering L26#1854: +0.9200 vs +0.0843\n"
        "• Dense L27 (+0.0087) & text (+0.0220): linear",
        fontsize=7.8,
        color="#0F172A",
        va="top",
        ha="left",
        linespacing=1.32,
        bbox={
            "boxstyle": "round,pad=0.50",
            "facecolor": "#ECFDF5",
            "edgecolor": OI["bluish_green"],
            "linewidth": 1.4,
        },
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(7.10, 4.90),
        xytext=(3.70, 1.70),
        arrowprops={
            "arrowstyle": "->",
            "color": OI["bluish_green"],
            "lw": 1.5,
            "linestyle": "--",
            "connectionstyle": "arc3,rad=-0.16",
        },
        zorder=6,
    )

    # Callout 4: Bottom-Center - Falsified Dark Hole 1 (Global Text Manifolds)
    ax.text(
        5.80,
        -0.15,
        "FALSIFIED DARK HOLE #1: GLOBAL TEXT MANIFOLDS (Part 1 v2)\n"
        "• M1 Lorentz Tree, M4 WALS, M5/M6 Dual-H3 -> BOTH_H3_NULL\n"
        "• M3 PanPhon Prosody 4D near-miss: +0.60..+0.81 beats Ridge 6/6\n"
        "  banks, p_holm=0.0519 on n=12 OOD families (not significant)",
        fontsize=7.7,
        color="#1E293B",
        va="top",
        ha="left",
        linespacing=1.32,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F1F5F9",
            "edgecolor": "#475569",
            "linewidth": 1.3,
            "linestyle": "--",
        },
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(9.20, 1.05),
        xytext=(8.80, -0.08),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.4},
        zorder=6,
    )

    # Callout 5: Bottom-Right - Falsified Dark Hole 2
    ax.text(
        11.20,
        -0.15,
        "FALSIFIED DARK HOLE #2: 1-HOP TEXT->TTS & WRITE WALL\n"
        "• Part 2 Text->TTS: +0.1225 / +0.1407 (BOTH_NULL vs anchor);\n"
        "  isolated switch hints L26#281 +0.46, L21#1474 +0.49\n"
        "• Text write 0/15 cells; Gemma-4 L24 script dip 0.6386",
        fontsize=7.7,
        color="#1E293B",
        va="top",
        ha="left",
        linespacing=1.32,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#FFF5F2",
            "edgecolor": OI["vermillion"],
            "linewidth": 1.3,
            "linestyle": "--",
        },
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(13.20, 2.75),
        xytext=(13.45, -0.08),
        arrowprops={"arrowstyle": "->", "color": OI["vermillion"], "lw": 1.4},
        zorder=6,
    )

    out_png = FIGURES_DIR / "fig_architecture_speech_mosaic_and_pullback.png"
    return save_clean_png(fig, out_png, dpi=300, facecolor=bg_hex)


def build_fig1_mechanistic_split() -> Dict[str, Any]:
    """Render Figure 1: dense linear collapse vs 17/17 sparse switch neurons.

    Returns:
        Clean PNG receipt dictionary returned by ``save_clean_png``.
    """
    neuron_rows = load_csv_rows(EXP01_DIR / "per_neuron_417_spearman.csv")
    exp01 = json.loads(
        (EXP01_DIR / "results_summary.json").read_text(encoding="utf-8")
    )
    exp02 = json.loads(
        (EXP02_DIR / "results_summary.json").read_text(encoding="utf-8")
    )

    l27_rows = [r for r in neuron_rows if int(r["layer"]) == 27]
    g17_rows = [r for r in neuron_rows if r["group"] != "400"]
    g400_rows = [r for r in neuron_rows if r["group"] == "400"]

    def med(rows: List[Dict[str, str]], col: str) -> float:
        """Compute the median float value of ``col`` across CSV rows."""
        return float(statistics.median(float(r[col]) for r in rows))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=300)
    fig.subplots_adjust(
        left=0.055,
        right=0.98,
        top=0.80,
        bottom=0.16,
        wspace=0.32,
    )

    # Panel A
    ax_a = axes[0]
    _style_ax(ax_a)
    groups = [
        f"Dense L27\n(n={len(l27_rows)})",
        f"All Mapped\n(n={len(neuron_rows)})",
        f"Named Switches\n(n={len(g17_rows)})",
    ]
    sub_lists = [l27_rows, neuron_rows, g17_rows]
    dec_specs = [
        ("DualWeight_SwiGLU", "r_dualweight_swiglu", OI["blue"]),
        ("DirectRidge", "r_direct_ridge", OI["orange"]),
        ("TwoLayerNorm", "r_two_layernorm", OI["reddish_purple"]),
        ("DualSum", "r_dualsum", OI["sky"]),
    ]
    x = np.arange(len(groups))
    bw = 0.19
    for idx, (label, col, color) in enumerate(dec_specs):
        vals = [med(s, col) for s in sub_lists]
        offset = (idx - 1.5) * bw
        bars = ax_a.bar(
            x + offset,
            vals,
            width=bw,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=label,
        )
        for b, v in zip(bars, vals):
            if idx in (0, 1) or (idx == 3 and v < 0.25):
                if idx == 0:
                    y_pos = v + 0.048
                    x_pos = b.get_x() + b.get_width() * 0.35
                elif idx == 1:
                    y_pos = v + 0.015
                    x_pos = b.get_x() + b.get_width() * 0.72
                else:
                    y_pos = v + 0.018
                    x_pos = b.get_x() + b.get_width() * 0.50
                ax_a.text(
                    x_pos,
                    y_pos,
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color="#111111",
                    fontweight="bold" if idx == 0 else "normal",
                )
    ax_a.axhline(0.0, color="#444444", linewidth=0.7)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(groups, fontsize=8.3)
    ax_a.set_ylim(-0.04, 1.24)
    ax_a.set_ylabel("Unseen Median Spearman r")
    ax_a.set_title(
        "A. Speech: Dense Collapse vs 17/17 Switches",
        loc="left",
        pad=8,
    )
    ax_a.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_a.legend(loc="upper center", fontsize=6.9, frameon=True, ncol=2)

    # Panel B
    ax_b = axes[1]
    _style_ax(ax_b)
    x_400 = [
        max(
            float(r["r_direct_ridge"]),
            float(r["r_dualsum"]),
            float(r["r_two_layernorm"]),
        )
        for r in g400_rows
    ]
    y_400 = [float(r["r_dualweight_swiglu"]) for r in g400_rows]
    x_17 = [
        max(
            float(r["r_direct_ridge"]),
            float(r["r_dualsum"]),
            float(r["r_two_layernorm"]),
        )
        for r in g17_rows
    ]
    y_17 = [float(r["r_dualweight_swiglu"]) for r in g17_rows]

    ax_b.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#666666",
        linewidth=1.0,
        label="y = x (Linear parity)",
    )
    ax_b.scatter(
        x_400,
        y_400,
        s=16,
        color=OI["sky"],
        alpha=0.60,
        edgecolors="#1F4E78",
        linewidths=0.3,
        label=f"Dense 400 group (n={len(g400_rows)})",
    )
    ax_b.scatter(
        x_17,
        y_17,
        s=46,
        color=OI["vermillion"],
        alpha=0.95,
        edgecolors="#111111",
        linewidths=0.7,
        zorder=4,
        label="17/17 Switch traits (p=4.58e-5)",
    )

    by_id = {r["id"]: r for r in g17_rows}
    w_row = by_id["L26#1854"]
    w_x = max(
        float(w_row["r_direct_ridge"]),
        float(w_row["r_dualsum"]),
        float(w_row["r_two_layernorm"]),
    )
    w_y = float(w_row["r_dualweight_swiglu"])
    ax_b.annotate(
        f"Whispering L26#1854\n({w_y:+.2f} vs {w_x:+.2f})",
        xy=(w_x, w_y),
        xytext=(0.03, 0.50),
        fontsize=7.3,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF7EB",
            "edgecolor": OI["vermillion"],
            "lw": 0.7,
        },
    )
    l_row = by_id["L26#2805"]
    l_x = max(
        float(l_row["r_direct_ridge"]),
        float(l_row["r_dualsum"]),
        float(l_row["r_two_layernorm"]),
    )
    l_y = float(l_row["r_dualweight_swiglu"])
    ax_b.annotate(
        f"Laughing L26#2805\n({l_y:+.2f} vs {l_x:+.2f})",
        xy=(l_x, l_y),
        xytext=(0.24, 0.70),
        fontsize=7.3,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF7EB",
            "edgecolor": OI["vermillion"],
            "lw": 0.7,
        },
    )

    ax_b.set_xlim(0.0, 1.02)
    ax_b.set_ylim(0.0, 1.02)
    ax_b.set_xlabel("Best Primary Linear Baseline (Spearman r)")
    ax_b.set_ylabel("DualWeight_SwiGLU Pullback (Spearman r)")
    ax_b.set_title(
        "B. All 417 Speech Neurons (Zero Jitter)",
        loc="left",
        pad=8,
    )
    ax_b.grid(True, alpha=0.25, linewidth=0.6)
    ax_b.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Panel C
    ax_c = axes[2]
    _style_ax(ax_c)
    ta_rows = [
        r
        for r in exp02["test_a_byte_matched_controls"]
        if r["pair"] == "l07_to_l19_top64"
    ]
    ta_map = {r["method"]: float(r["all_800"]) for r in ta_rows}
    c_specs = [
        (
            "DualWeight_SwiGLU\n(10.2 KB)",
            ta_map["DualWeight_SwiGLU_FP16"],
            OI["blue"],
        ),
        (
            "DualSum Linear\n(10.2 KB)",
            ta_map["Linear_ByteMatched_DualSum_FP16"],
            OI["sky"],
        ),
        (
            "DirectRidge\n(5.1 KB)",
            ta_map["Linear_HalfBudget_DirectRidge_FP16"],
            OI["orange"],
        ),
        (
            "TwoLayerNorm\n(10.2 KB)",
            ta_map["Linear_ByteMatched_TwoLayerNorm_FP16"],
            OI["reddish_purple"],
        ),
        (
            "Random Direction\n(0 B)",
            ta_map["Matched_Random_Direction"],
            OI["grey"],
        ),
        (
            "Gate-Only Strawman\n(5.1 KB)",
            ta_map["Linear_HalfBudget_Gate_FP16"],
            OI["vermillion"],
        ),
    ]
    y_c = np.arange(len(c_specs))
    c_vals = [v for _, v, _ in c_specs]
    c_cols = [c for _, _, c in c_specs]
    ax_c.barh(
        y_c,
        c_vals,
        height=0.62,
        color=c_cols,
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax_c.invert_yaxis()
    ax_c.axvline(0.0, color="#444444", linewidth=0.7)
    for yi, v in enumerate(c_vals):
        ha = "left" if v >= 0 else "right"
        dx = 0.025 if v >= 0 else -0.025
        ax_c.text(
            v + dx,
            yi,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=7.6,
            fontweight="bold" if yi == 0 else "normal",
        )
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for lbl, _, _ in c_specs], fontsize=7.8)
    ax_c.set_xlim(-0.34, 1.03)
    ax_c.set_xlabel("Unseen OOD Median Spearman r (N=800)")
    ax_c.set_title(
        "C. Dense Text (L07->L19): Linear Parity",
        loc="left",
        pad=8,
    )
    ax_c.grid(axis="x", alpha=0.25, linewidth=0.6)

    delta_l27 = exp01["subsets"]["dense_l27_304"][
        "dual_minus_best_primary_linear"
    ]
    delta_17 = exp01["subsets"]["sparse_17_named_traits"][
        "dual_minus_best_primary_linear"
    ]
    delta_txt = exp02["kill_gates"]["G_BYTE"]["dual_minus_dualsum_l07_l19"]
    fig.suptitle(
        "Mechanistic Split: Dense Units Collapse to Linear Ridge "
        "(+0.0087..+0.0220); 17/17 Sparse Switches Need SwiGLU (+0.3152)",
        fontsize=11.0,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "Derived directly from Codex-audited Exp 01 (v5) & Exp 02 (V5) "
        "CSV/JSONs (0 CRIT; donor weights evicted before eval). "
        f"Deltas: L27 {delta_l27:+.4f}, Text Top-64 {delta_txt:+.4f}, "
        f"17 Switches {delta_17:+.4f}.",
        ha="center",
        fontsize=7.8,
        color="#444444",
    )
    return save_clean_png(fig, FIGURES_DIR / "fig1_mechanistic_split.png")


def build_fig2_12hz_trait_meter() -> Dict[str, Any]:
    """Render Figure 2: 12.5 Hz unseen-utterance traces for two switches.

    Returns:
        Clean PNG receipt dictionary returned by ``save_clean_png``.
    """
    rows = load_csv_rows(EXP01_DIR / "per_frame_17traits_predictions.csv")
    cid = "arctic_a0096"
    targets = [
        ("L26#1854", "Whispering (L26#1854, nudge up)"),
        ("L26#2805", "Laughing while talking (L26#2805, nudge down)"),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 6.8), dpi=300, sharex=True)
    fig.subplots_adjust(
        left=0.08,
        right=0.975,
        top=0.86,
        bottom=0.12,
        hspace=0.34,
    )

    for ax, (nid, title) in zip(axes, targets):
        _style_ax(ax)
        all_nid = [r for r in rows if r["neuron_id"] == nid]
        utt_nid = sorted(
            [r for r in all_nid if r["cid"] == cid],
            key=lambda r: int(r["frame_in_utt"]),
        )

        all_t = [float(r["donor_true_fp32"]) for r in all_nid]
        all_d = [float(r["pred_dualweight_swiglu"]) for r in all_nid]
        all_r = [float(r["pred_direct_ridge"]) for r in all_nid]
        all_ln = [float(r["pred_two_layernorm"]) for r in all_nid]
        full_r_dual = spearman_r(all_t, all_d)
        full_r_ridge = spearman_r(all_t, all_r)
        full_r_ln = spearman_r(all_t, all_ln)

        t_s = np.array(
            [int(r["frame_in_utt"]) * (1920.0 / 24000.0) for r in utt_nid],
            dtype=np.float64,
        )
        u_t = np.array(
            [float(r["donor_true_fp32"]) for r in utt_nid],
            dtype=np.float64,
        )
        u_d = np.array(
            [float(r["pred_dualweight_swiglu"]) for r in utt_nid],
            dtype=np.float64,
        )
        u_r = np.array(
            [float(r["pred_direct_ridge"]) for r in utt_nid],
            dtype=np.float64,
        )
        u_ln = np.array(
            [float(r["pred_two_layernorm"]) for r in utt_nid],
            dtype=np.float64,
        )
        utt_r_dual = spearman_r(u_t, u_d)
        utt_r_ridge = spearman_r(u_t, u_r)

        ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")
        ax.plot(
            t_s,
            u_t,
            color=OI["black"],
            linewidth=2.0,
            label="Donor 0.6B Ground Truth (FP32)",
        )
        ax.plot(
            t_s,
            u_d,
            color=OI["blue"],
            linewidth=1.8,
            linestyle="--",
            label=(
                f"DualWeight_SwiGLU 8.2 KB "
                f"(all-896 r={full_r_dual:+.4f}, utt r={utt_r_dual:+.3f})"
            ),
        )
        ax.plot(
            t_s,
            u_r,
            color=OI["vermillion"],
            linewidth=1.4,
            alpha=0.92,
            label=(
                f"DirectRidge 4.1 KB "
                f"(all-896 r={full_r_ridge:+.4f}, utt r={utt_r_ridge:+.3f})"
            ),
        )
        ax.plot(
            t_s,
            u_ln,
            color=OI["reddish_purple"],
            linewidth=1.2,
            linestyle="-.",
            alpha=0.85,
            label=f"TwoLayerNorm 8.2 KB (all-896 r={full_r_ln:+.4f})",
        )
        ax.set_title(
            f"{title} - Unseen Utterance {cid} ({len(utt_nid)} frames)",
            loc="left",
            pad=7,
        )
        ax.set_ylabel("Post-SwiGLU Activation")
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.legend(loc="best", fontsize=7.8, frameon=True, framealpha=0.92)

    axes[-1].set_xlabel(
        "Utterance Time (s) at Exact 12.5 Hz Codec Clock "
        "(24,000 / 1,920 = 80 ms/frame; model label 12Hz)"
    )
    fig.suptitle(
        "Unseen 12.5 Hz Frame Meter: Multiplicative SwiGLU Pullback Tracks "
        "Donor Switch Neurons Where Linear Probes Flatten",
        fontsize=10.6,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "Plotted directly from Codex-audited Exp 01 (v5) "
        "per_frame_17traits_predictions.csv "
        "(0.6B->1.7B, donor weights evicted before eval, 0 CRIT, "
        "0.0 replay error).",
        ha="center",
        fontsize=7.9,
        color="#444444",
    )
    return save_clean_png(fig, FIGURES_DIR / "fig2_12hz_trait_meter.png")


def build_fig3_gemma4_depth_and_script_boundaries() -> Dict[str, Any]:
    """Render Figure 3: Latin-free script boundaries and Gemma-4 depth curve.

    Returns:
        Clean PNG receipt dictionary returned by ``save_clean_png``.

    Raises:
        KeyError: If any expected Test C row is missing from Experiment 02.
    """
    exp02 = json.loads(
        (EXP02_DIR / "results_summary.json").read_text(encoding="utf-8")
    )
    curve = exp02["gemma4_depth_resonance_curve"]
    tc_rows = exp02["test_c_panphon_script_stratified"]

    def find_tc(source: str, method: str) -> Dict[str, Any]:
        """Look up a single Test C row by ``(source, method)`` key."""
        for row in tc_rows:
            if row["source"] == source and row["method"] == method:
                return row
        raise KeyError(f"Missing Test C row for ({source}, {method})")

    native_l19 = find_tc("native_qwen_l19", "Native_L19")
    native_we = find_tc("native_qwen_we", "Native_W_E")
    rand8 = find_tc("random_8", "Random_8_H_P1")
    g_l24 = find_tc("gemma4_l24_premlp", "DualWeight_SwiGLU_FP16")
    g_l28 = find_tc("gemma4_l28_premlp", "DualWeight_SwiGLU_FP16")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.5), dpi=300)
    fig.subplots_adjust(
        left=0.065,
        right=0.975,
        top=0.81,
        bottom=0.17,
        wspace=0.25,
    )

    ax_a = axes[0]
    _style_ax(ax_a)
    layers = [int(row["layer"]) for row in curve]
    auroc_dual = [
        float(row["test_c_k8_dual_strict_nonlatin_auroc"]) for row in curve
    ]
    auroc_direct = [
        float(row["test_c_k8_direct_strict_nonlatin_auroc"]) for row in curve
    ]
    fwd_r = [float(row["forward_top64_dual_all_r"]) for row in curve]

    nat_val = float(native_l19["strict_non_latin_167"])
    we_val = float(native_we["strict_non_latin_167"])
    r8_val = float(rand8["strict_non_latin_167"])

    ax_a.axhline(
        nat_val,
        color=OI["bluish_green"],
        linestyle="--",
        linewidth=1.1,
        label=f"Native Qwen3.5 L19 ({nat_val:.4f})",
    )
    ax_a.axhline(
        we_val,
        color=OI["grey"],
        linestyle=":",
        linewidth=1.1,
        label=f"Input W_E baseline ({we_val:.4f})",
    )
    ax_a.axhline(
        r8_val,
        color="#AAAAAA",
        linestyle="-.",
        linewidth=1.0,
        label=f"Random-8 guard ({r8_val:.4f})",
    )

    ax_a.plot(
        layers,
        auroc_dual,
        color=OI["blue"],
        marker="o",
        linewidth=2.0,
        markersize=6.5,
        label="Gemma-4 DualWeight AUROC (N=167)",
    )
    ax_a.plot(
        layers,
        auroc_direct,
        color=OI["orange"],
        marker="s",
        linewidth=1.4,
        markersize=5.0,
        linestyle="--",
        label="Gemma-4 DirectRidge AUROC (N=167)",
    )
    ax_a.plot(
        layers,
        fwd_r,
        color=OI["reddish_purple"],
        marker="^",
        linewidth=1.5,
        markersize=5.5,
        label="Forward Top-64 Spearman r (N=800)",
    )

    idx_24 = layers.index(24)
    idx_28 = layers.index(28)
    ax_a.scatter(
        [24],
        [auroc_dual[idx_24]],
        s=95,
        color=OI["vermillion"],
        edgecolors="#111111",
        linewidth=1.0,
        zorder=5,
    )
    ax_a.scatter(
        [28],
        [auroc_dual[idx_28]],
        s=95,
        facecolor="white",
        edgecolors=OI["blue"],
        linewidth=2.0,
        zorder=5,
    )

    ax_a.annotate(
        f"Pre-reg L24 dip\nAUROC {auroc_dual[idx_24]:.4f}\n"
        "(KV-sharing, FALSIFIED)",
        xy=(24, auroc_dual[idx_24]),
        xytext=(15.4, 0.598),
        fontsize=7.3,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": OI["vermillion"], "lw": 1.0},
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF3EE",
            "edgecolor": OI["vermillion"],
            "lw": 0.8,
        },
    )
    ax_a.annotate(
        f"L28 rebound {auroc_dual[idx_28]:.4f}\n(EXPLORATORY ONLY)",
        xy=(28, auroc_dual[idx_28]),
        xytext=(19.8, 0.835),
        fontsize=7.3,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": OI["blue"], "lw": 1.0},
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#EEF6FC",
            "edgecolor": OI["blue"],
            "lw": 0.8,
        },
    )

    ax_a.set_xticks(layers)
    ax_a.set_xticklabels([f"L{lv}" for lv in layers])
    ax_a.set_xlim(11.0, 29.5)
    ax_a.set_ylim(0.30, 0.91)
    ax_a.set_xlabel("Gemma-4-E4B-it Source Layer")
    ax_a.set_ylabel("Macro-AUROC (N=167) / Spearman r (N=800)")
    ax_a.set_title(
        "A. Gemma-4 Depth Curve: L24 Dip & Exploratory L28",
        loc="left",
        pad=8,
    )
    ax_a.grid(True, alpha=0.25, linewidth=0.6)
    ax_a.legend(
        loc="lower left",
        fontsize=6.7,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    ax_b = axes[1]
    _style_ax(ax_b)
    strata = [
        ("STRICT_NON_LATIN\n(N=167)", "strict_non_latin_167"),
        ("THAI\n(N=80)", "thai_80"),
        ("CYRILLIC\n(N=79)", "cyrillic_79"),
        ("CJK\n(N=8, high var)", "cjk_8"),
    ]
    series = [
        ("Native Qwen3.5 L19", native_l19, OI["bluish_green"], None),
        ("Input W_E Baseline", native_we, OI["grey"], None),
        ("Random-8 Guard", rand8, "#B8C2C8", None),
        ("Gemma-4 L24 (Pre-Reg)", g_l24, OI["vermillion"], None),
        ("Gemma-4 L28 (Explor.)", g_l28, OI["blue"], "//"),
    ]
    x = np.arange(len(strata))
    bw = 0.155
    for idx, (lbl, row_dict, col, hatch) in enumerate(series):
        vals = [float(row_dict[key]) for _, key in strata]
        offset = (idx - 2.0) * bw
        bars = ax_b.bar(
            x + offset,
            vals,
            width=bw,
            color=col,
            edgecolor="#222222",
            linewidth=0.5,
            hatch=hatch,
            label=lbl,
        )
        for s_idx, (b, v) in enumerate(zip(bars, vals)):
            if idx in (0, 3, 4):
                x_pos = b.get_x() + b.get_width() / 2.0
                y_pos = v + 0.014
                if idx == 3:
                    x_pos -= 0.03
                    y_pos = v + 0.012
                elif idx == 4:
                    x_pos += 0.035
                    g24_val = float(g_l24[strata[s_idx][1]])
                    y_pos = v + 0.036 if abs(v - g24_val) < 0.04 else v + 0.014
                ax_b.text(
                    x_pos,
                    y_pos,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold" if idx in (3, 4) else "normal",
                )
    ax_b.axhline(0.50, color="#555555", linestyle=":", linewidth=0.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for lbl, _ in strata], fontsize=8.2)
    ax_b.set_ylim(0.20, 1.07)
    ax_b.set_ylabel("PanPhon Macro-AUROC (k=8)")
    ax_b.set_title(
        "B. Strict Latin-Free Within-Script AUROC",
        loc="left",
        pad=8,
    )
    ax_b.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_b.legend(
        loc="upper center",
        fontsize=6.9,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.suptitle(
        "Cross-Family Boundaries: Pre-Registered Gemma-4 L24 Falsified on "
        "Latin-Free Scripts; L28 Rebound Strictly Exploratory",
        fontsize=10.6,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "Plotted directly from Codex-audited Exp 02 (V5) results_summary.json "
        "(10 unseen Glottolog families, N=167 strict Latin-free, 0 CRIT, "
        "1.11e-16 replay error).",
        ha="center",
        fontsize=7.8,
        color="#444444",
    )
    out_png = FIGURES_DIR / "fig3_gemma4_depth_and_script_boundaries.png"
    return save_clean_png(fig, out_png)


def build_fig4_speech_mosaic_and_manifolds() -> Dict[str, Any]:
    """Render Figure 4: Stage 0 speech mosaic vs Part 2 and Part 1 nulls.

    Returns:
        Clean PNG receipt dictionary returned by ``save_clean_png``.
    """
    s0_rows = load_csv_rows(EXP04_DIR / "pairwise_rigid_alignment.csv")
    p2_rows = load_csv_rows(EXP05_DIR / "part2_pair_metrics.csv")
    p1_rows = load_csv_rows(EXP06_DIR / "manifold_m1_to_m6_summary.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=300)
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        top=0.80,
        bottom=0.19,
        wspace=0.33,
    )

    # Panel A: Stage 0 Ambient Rigid O(d) across slices
    ax_a = axes[0]
    _style_ax(ax_a)
    slices = [
        ("Unseen\nCarrier\n(n=24)", "SLICE_UNSEEN_CARRIER"),
        ("Double\nOOD\n(n=6)", "SLICE_DOUBLE_HELD_OUT"),
        ("Unseen\nSeed\n(n=24)", "SLICE_UNSEEN_SEED"),
        ("Voiceless\nF0=0\n(n=24)", "SLICE_VOICELESS_CTRL"),
    ]
    pair_specs = [
        (
            "Whisper-L8 vs QwenTok-L8",
            "whisper_small_en_L8__vs__qwen3_tts_tok12hz_L8",
            OI["blue"],
        ),
        (
            "WavLM-L8 vs QwenTok-L8",
            "wavlm_base_plus_sv_L8__vs__qwen3_tts_tok12hz_L8",
            OI["bluish_green"],
        ),
        (
            "Whisper-L8 vs WavLM-L8",
            "whisper_small_en_L8__vs__wavlm_base_plus_sv_L8",
            OI["orange"],
        ),
    ]
    s0_idx = {(r["slice"], r["pair_id"]): r for r in s0_rows}
    x = np.arange(len(slices))
    bw = 0.22
    for idx, (lbl, pair_key, col) in enumerate(pair_specs):
        vals = [
            float(s0_idx[(sk, pair_key)]["rigid_ambient_r"])
            for _, sk in slices
        ]
        bars = ax_a.bar(
            x + (idx - 1) * bw,
            vals,
            width=bw,
            color=col,
            edgecolor="#222222",
            linewidth=0.5,
            label=lbl,
        )
        for b, v in zip(bars, vals):
            if idx == 0 or (idx == 2 and v > 0.30 and b.get_x() > 2.5):
                ax_a.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.02,
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    fontweight="bold",
                )
    rand_maxes = [
        max(
            float(s0_idx[(sk, pk)]["random_ambient_max_r"])
            for _, pk, _ in pair_specs
        )
        for _, sk in slices
    ]
    ax_a.plot(
        x,
        rand_maxes,
        color=OI["vermillion"],
        marker="x",
        linewidth=1.4,
        linestyle="--",
        markersize=6.5,
        label="Ambient Random-O(d) max",
    )
    ax_a.axhline(
        0.25,
        color="#555555",
        linestyle=":",
        linewidth=0.9,
        label="Registered gate (r >= 0.25)",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s[0] for s in slices], fontsize=7.8)
    ax_a.set_ylim(0.0, 1.06)
    ax_a.set_ylabel("FIT-Centered Ambient Rigid O(d) r")
    ax_a.set_title(
        "A. Stage 0: Rigid Speech Mosaic (Text Null=0.0)",
        loc="left",
        pad=8,
    )
    ax_a.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_a.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.95)

    # Panel B: Part 2 Speech-to-Speech Anchor vs Falsified 1-Hop Text -> TTS
    ax_b = axes[1]
    _style_ax(ax_b)
    p2_idx = {r["pair_id"]: r for r in p2_rows}
    b_specs = [
        (
            "1.7B -> 0.6B Talker\n(Speech Anchor)",
            "tts17b_talker_to_tts06b_talker",
            OI["bluish_green"],
        ),
        (
            "0.6B -> 1.7B Talker\n(Speech Anchor)",
            "tts06b_talker_to_tts17b_talker",
            OI["blue"],
        ),
        (
            "4B Text -> 1.7B Talker\n(1-Hop FALSIFIED)",
            "qwen4b_l19_to_tts17b_talker",
            OI["vermillion"],
        ),
        (
            "4B Text -> 0.6B Talker\n(1-Hop FALSIFIED)",
            "qwen4b_l19_to_tts06b_talker",
            OI["vermillion"],
        ),
        (
            "4B Text -> 17 Switches\n(0.6B Native)",
            "qwen4b_l19_to_tts06b_17traits",
            OI["orange"],
        ),
        (
            "4B Text -> 17 Switches\n(1.7B Same-Idx)",
            "qwen4b_l19_to_tts17b_17traits",
            OI["grey"],
        ),
    ]
    y_b = np.arange(len(b_specs))
    stief_vals = [
        float(p2_idx[k]["stiefel_ood_pearson_r"]) for _, k, _ in b_specs
    ]
    ridge_vals = [
        float(p2_idx[k]["skewed_ridge_ood_pearson_r"]) for _, k, _ in b_specs
    ]
    b_cols = [c for _, _, c in b_specs]
    ax_b.barh(
        y_b - 0.16,
        stief_vals,
        height=0.30,
        color=b_cols,
        edgecolor="#222222",
        linewidth=0.5,
        label="Rigid Stiefel OOD r",
    )
    ax_b.barh(
        y_b + 0.16,
        ridge_vals,
        height=0.30,
        color="#CBD5E1",
        edgecolor="#334155",
        linewidth=0.5,
        hatch="//",
        label="Skewed Ridge OOD r",
    )
    ax_b.invert_yaxis()
    ax_b.axvline(
        0.20,
        color="#333333",
        linestyle=":",
        linewidth=1.0,
        label="Gate threshold (r >= 0.20)",
    )
    for yi, sv in enumerate(stief_vals):
        ax_b.text(
            max(sv, ridge_vals[yi]) + 0.02,
            yi,
            f"{sv:+.3f}",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold",
        )
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for lbl, _, _ in b_specs], fontsize=7.4)
    ax_b.set_xlim(0.0, 1.12)
    ax_b.set_xlabel("OOD Utterance Alignment (Pearson r, n=33)")
    ax_b.set_title(
        "B. Part 2: Speech Anchor vs 1-Hop Text->TTS",
        loc="left",
        pad=8,
    )
    ax_b.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax_b.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.95)

    # Panel C: Part 1 v2 Global Text Manifolds M1..M6 across all 6 banks
    ax_c = axes[2]
    _style_ax(ax_c)
    targets = [
        ("M1 Lorentz\nTree\n(n=97)", "M1_LORENTZ_TREE"),
        ("M2 PanPhon\nSeg 20D\n(n=12)", "M2_PANPHON_SEGMENTAL_20D"),
        ("M3 PanPhon\nPros 4D*\n(n=12)", "M3_PANPHON_PROSODY_4D"),
        ("M4 WALS\nProsody\n(n=97)", "M4_WALS_PROSODY_TYPOLOGY"),
        ("M5 Hyp.\nH3\n(n=97)", "M5_HYPERBOLIC_H3"),
        ("M6 Geo\nH3/S2\n(n=97)", "M6_UBER_H3_GEOSPATIAL"),
    ]
    p1_primary: Dict[str, List[Tuple[float, float]]] = {
        t[1]: [] for t in targets
    }
    for row in p1_rows:
        target = row["target"]
        if target not in p1_primary:
            continue
        if (
            row["stratum"] != "ALL"
            or row["evaluable"] != "True"
            or row["is_fit_selected_k"] != "1"
        ):
            continue
        p1_primary[target].append(
            (
                float(row["rigid_stiefel_rsa_r"]),
                float(row["skewed_ridge_rsa_r"]),
            )
        )

    x_c = np.arange(len(targets))
    med_rig = [
        statistics.median([p[0] for p in p1_primary[tk]])
        if p1_primary[tk]
        else 0.0
        for _, tk in targets
    ]
    med_skw = [
        statistics.median([p[1] for p in p1_primary[tk]])
        if p1_primary[tk]
        else 0.0
        for _, tk in targets
    ]
    bw_c = 0.34
    bar_cols = [
        OI["orange"] if tk == "M3_PANPHON_PROSODY_4D" else OI["blue"]
        for _, tk in targets
    ]
    bars_r = ax_c.bar(
        x_c - bw_c / 2,
        med_rig,
        width=bw_c,
        color=bar_cols,
        edgecolor="#222222",
        linewidth=0.5,
        label="Rigid Stiefel RSA (6-bank med)",
    )
    ax_c.bar(
        x_c + bw_c / 2,
        med_skw,
        width=bw_c,
        color="#CBD5E1",
        edgecolor="#334155",
        linewidth=0.5,
        hatch="//",
        label="Skewed Ridge RSA (6-bank med)",
    )
    for b, v in zip(bars_r, med_rig):
        ax_c.text(
            b.get_x() + b.get_width() / 2.0,
            max(v, 0.0) + 0.025,
            f"{v:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
        )
    ax_c.axhline(0.0, color="#444444", linewidth=0.7)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([t[0] for t in targets], fontsize=7.2)
    ax_c.set_ylim(-0.08, 0.96)
    ax_c.set_ylabel("Unseen-Family RSA (6-Bank Median)")
    ax_c.set_title(
        "C. Part 1: Text Manifolds Null (*M3 p=0.0519)",
        loc="left",
        pad=8,
    )
    ax_c.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax_c.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Plato's Flashlight Intermediate Checkpoint: Speech-to-Speech Rigid "
        "O(d) Survives; Global Text Manifolds & 1-Hop Text->TTS Falsify",
        fontsize=10.6,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.028,
        "Plotted directly from Codex-audited Exp 04 (Stage 0 v4), Exp 05 "
        "(Part 2 v2), and Exp 06 (Part 1 v2) CSVs (0.0 jitter, 0 CRIT). "
        "*M3_PANPHON_PROSODY_4D beats Ridge on 6/6 banks (+0.60..+0.81) yet "
        "misses alpha=0.05 Holm threshold (p=0.0519 on n=12 OOD families).",
        ha="center",
        fontsize=7.6,
        color="#444444",
    )
    out_png = (
        FIGURES_DIR / "fig4_speech_mosaic_and_manifold_falsifications.png"
    )
    return save_clean_png(fig, out_png)


def build_all() -> List[Dict[str, Any]]:
    """Build all five clean 300 DPI publication PNG figures.

    Returns:
        List of five figure metadata receipts.
    """
    return [
        build_fig_architecture(),
        build_fig1_mechanistic_split(),
        build_fig2_12hz_trait_meter(),
        build_fig3_gemma4_depth_and_script_boundaries(),
        build_fig4_speech_mosaic_and_manifolds(),
    ]


def main() -> int:
    """Rebuild all publication figures and print JSON receipts to stdout.

    Returns:
        Process exit code (``0`` on success).
    """
    receipts = build_all()
    print(
        json.dumps(
            {"figures": receipts, "certifies_zero_unknowns": False},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
