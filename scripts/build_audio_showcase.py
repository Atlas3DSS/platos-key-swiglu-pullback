#!/usr/bin/env python3
"""Build self-contained zero-CDN GitHub Pages Audio Showcase (docs/index.html).

Features:
- Zero external CDNs, fonts, or scripts (100% offline/static).
- Master volume control defaulting to 0.45 (45%) on every audio/video player.
- Normalized -18 LUFS / <= -3 dBTP preview WAVs + raw 24 kHz WAV links.
- Printed transcripts, audited Priority 2 v2 write-diagnostic summary, and
  inline silent 1080p 60fps MP4 loops.
- Interactive 12.5 Hz (24,000 / 1,920 = 80 ms/frame) live trait meter driven
  by ``per_frame_17traits_predictions.csv`` in
  ``experiments/01_speech_switch_pullback/``.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CSV = (
    REPO_ROOT
    / "experiments"
    / "01_speech_switch_pullback"
    / "per_frame_17traits_predictions.csv"
)
DEFAULT_OUT = REPO_ROOT / "docs" / "index.html"
DEFAULT_CIDS = ("arctic_a0096", "arctic_a0074")


def extract_meter_payload(
    csv_path: pathlib.Path,
    cids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Extract per-frame 12.5 Hz trait meter series for embedded HTML plotting.

    Args:
        csv_path: Path to ``per_frame_17traits_predictions.csv``.
        cids: Utterance IDs to embed; defaults to ``DEFAULT_CIDS``.

    Returns:
        Dictionary containing codec timing metadata and per-utterance series
        for ``L26#1854`` and ``L26#2805``.

    Raises:
        OSError: If ``csv_path`` cannot be read.
    """
    target_cids = list(DEFAULT_CIDS if cids is None else cids)
    neurons = ["L26#1854", "L26#2805"]
    out: Dict[str, Any] = {
        "codec_clock_hz": 12.5,
        "frame_duration_s": 0.08,
        "utterances": {},
    }
    by_key: Dict[tuple[str, str], List[Dict[str, str]]] = {
        (c, n): [] for c in target_cids for n in neurons
    }
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            k = (row["cid"], row["neuron_id"])
            if k in by_key:
                by_key[k].append(row)
    for cid in target_cids:
        u_obj: Dict[str, Any] = {}
        for nid in neurons:
            rows = sorted(
                by_key[(cid, nid)],
                key=lambda r: int(r["frame_in_utt"]),
            )
            u_obj[nid] = {
                "trait": rows[0]["trait"] if rows else nid,
                "frames": len(rows),
                "t": [round(int(r["frame_in_utt"]) * 0.08, 3) for r in rows],
                "truth": [
                    round(float(r["donor_true_fp32"]), 4) for r in rows
                ],
                "dual": [
                    round(float(r["pred_dualweight_swiglu"]), 4) for r in rows
                ],
                "ridge": [
                    round(float(r["pred_direct_ridge"]), 4) for r in rows
                ],
                "twoln": [
                    round(float(r["pred_two_layernorm"]), 4) for r in rows
                ],
            }
        out["utterances"][cid] = u_obj
    return out


def _render_one_card(card: Dict[str, Any]) -> str:
    """Render a single HTML audio showcase card with escaped metadata fields.

    Args:
        card: Audio card metadata dictionary from ``audio_cards.json``.

    Returns:
        Rendered HTML string for one ``.audio-card`` element.
    """
    badge_cls = html.escape(card.get("badge_class", "badge-neutral"))
    badge_txt = html.escape(card.get("badge", "AUDITED"))
    title = html.escape(card["title"])
    listen_for = html.escape(card.get("listen_for", ""))
    why_it_matters = html.escape(card.get("why_it_matters", ""))
    default_prompt = "I love you and I just want us to be friends."
    transcript = html.escape(card.get("transcript", default_prompt))
    asr_heard = html.escape(card.get("asr_heard", ""))
    tech_prov = html.escape(
        card.get("tech_provenance", card.get("metrics", ""))
    )
    preview_rel = html.escape(card["preview_rel"])
    raw_rel = html.escape(card["raw_rel"])
    raw_sha = html.escape(card.get("raw_sha256_short", ""))
    lufs_str = (
        f"{card['preview_lufs']:.2f} LUFS / {card['preview_tp_dbtp']:.2f} dBTP"
        if "preview_lufs" in card
        else "-18.4 to -18.0 LUFS / <= -3.0 dBTP"
    )
    asr_block = (
        '<div class="asr-fail"><strong>What speech-to-text actually heard:'
        f"</strong> &ldquo;{asr_heard}&rdquo;</div>"
        if asr_heard
        else ""
    )
    sha_suffix = f"(<code>sha256:{raw_sha}</code>)" if raw_sha else ""
    clip_id = html.escape(card["id"])
    return (
        f'\n      <div class="audio-card" id="clip-{clip_id}">\n'
        '        <div class="audio-head">\n'
        f"          <h3>{title}</h3>\n"
        f'          <span class="badge {badge_cls}">{badge_txt}</span>\n'
        "        </div>\n"
        '        <div class="human-guide">\n'
        '          <p class="listen-for">'
        f"<strong>Listen for:</strong> {listen_for}</p>\n"
        '          <p class="why-matters">'
        f"<strong>Why it matters:</strong> {why_it_matters}</p>\n"
        "        </div>\n"
        '        <div class="transcript"><strong>Prompt read:</strong> '
        f"&ldquo;{transcript}&rdquo;</div>\n"
        f"        {asr_block}\n"
        '        <audio class="safe-media" controls preload="metadata" '
        f'src="{preview_rel}">\n'
        "          Your browser does not support HTML5 audio.\n"
        "        </audio>\n"
        '        <div class="audio-meta">\n'
        "          <span><strong>Preview:</strong> normalized "
        f"<code>{lufs_str}</code> WAV "
        "(0 clipped · default slider 45%)</span>\n"
        f'          <span><a href="{raw_rel}" download>'
        f"Download Raw 24 kHz Scientific WAV</a> {sha_suffix}</span>\n"
        "        </div>\n"
        '        <details class="tech-details">\n'
        "          <summary>Technical provenance &amp; audited "
        "metrics</summary>\n"
        f'          <div class="metrics-pill">{tech_prov}</div>\n'
        "        </details>\n"
        "      </div>"
    )


def render_audio_cards(audio_cards: List[Dict[str, Any]]) -> str:
    """Group and render all audited showcase audio cards into HTML sections.

    Args:
        audio_cards: List of audio card metadata dictionaries.

    Returns:
        Combined HTML markup for all showcase groups or a placeholder notice.
    """
    if not audio_cards:
        return (
            '<div class="card warn-card"><h3>Audited Priority 2 v2 Demo '
            "Clips Pending Sibling Audit</h3>"
            "<p>Audio cards populate automatically from the Codex-audited "
            "Priority 2 v2 manifest.</p></div>"
        )
    groups = [
        (
            "step1_benchmark",
            "step-1-break-fix",
            (
                "Control #1: Naive Linear Blowup vs. 61 KB SwiGLU Write Heads "
                "(A1 &rarr; A2 &rarr; A3)"
            ),
            (
                "Exact same voice and random seed from our 384-clip audited "
                "benchmark. Do NOT listen for a cartoon voice filter on A3 "
                "— listen for A2 breaking down mid-sentence (20.7 s, 41.4% "
                "words lost, 5.95x raw RMS amplitude blowup) and A3 "
                "completely curing that meltdown in 61 KB with zero donor "
                "weights (7.9 s, 0% errors; gentler 24-clip suite mean F0 "
                "SD 41.7 vs. native 0.6B 51.1 Hz)."
            ),
        ),
        (
            "step1_short",
            "step-1-short",
            (
                "Same Break &amp; Fix on the Short 11-Word Prompt "
                "(Clips 01 &rarr; 02 &rarr; 03)"
            ),
            (
                "The exact same comparison on the short 11-word sentence "
                "used in Control #2 and the mild donor edits below."
            ),
        ),
        (
            "step2_whisper",
            "step-2-whisper",
            (
                "Control #2: Codec vs. Talker-LM Voicing Split "
                "(Play 06 &rarr; 07 &rarr; 08 Back-to-Back)"
            ),
            (
                "AI &ldquo;whisper&rdquo; (06) stays 87.5% pYIN-voiced (quiet "
                "normal hum, HNR +5.27 dB). A 1980s order-28 LPC vocal-tract "
                "filter (07) measures 0.0% pYIN-voiced frames (HNR &minus;4.94 dB). "
                "Qwen's audio codec ALONE (08, zero language model) reproduces "
                "0.0% pYIN-voiced frames (HNR &minus;4.64 dB, log-mel r = 0.9625, "
                "0.0% WER), isolating the voicing shift to the talker LM on this "
                "utterance rather than the vocal codec."
            ),
        ),
        (
            "step3_subtle",
            "step-3-subtle",
            (
                "Subtle / Mild Donor Edits (Not Theatrical) &mdash; "
                "Clips 04 &amp; 05"
            ),
            (
                "Important expectation check for human ears: even in the "
                "original un-transferred 0.6B donor, these two extracted "
                "edits were mild (laugh_mod 0.1967 &rarr; 0.2115; pause_s "
                "0.400 &rarr; 0.310 s). Our 61 KB transfer matches those "
                "mild directions cleanly at smaller magnitude (Laughing "
                "+0.0020 vs. native +0.0148; Pauses &minus;0.0583 s vs. "
                "native &minus;0.0900 s) &mdash; do not expect a theatrical "
                "belly laugh or dramatic pause that was never in the donor."
            ),
        ),
    ]
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for card in audio_cards:
        by_group.setdefault(card.get("group", "other"), []).append(card)

    sections: List[str] = []
    for gkey, anchor, gtitle, gdesc in groups:
        gcards = by_group.get(gkey, [])
        if not gcards:
            continue
        inner = "\n".join(_render_one_card(card) for card in gcards)
        sections.append(
            f'\n      <div class="group-block" id="{anchor}">\n'
            '        <div class="group-head">\n'
            f"          <h3>{gtitle}</h3>\n"
            f"          <p>{gdesc}</p>\n"
            "        </div>\n"
            '        <div class="audio-grid">\n'
            f"          {inner}\n"
            "        </div>\n"
            "      </div>"
        )
    if "other" in by_group:
        inner = "\n".join(_render_one_card(card) for card in by_group["other"])
        sections.append(f'<div class="audio-grid">{inner}</div>')
    return "\n".join(sections)


def _render_reel_block(reel_rel: Optional[str]) -> str:
    """Render the optional 4-loop 1080p 60fps MP4 showcase HTML section.

    Args:
        reel_rel: Relative path to the overview MP4 reel, or ``None``.

    Returns:
        Rendered HTML ``<section>`` block or an empty string if omitted.
    """
    if not reel_rel:
        return ""
    esc_reel = html.escape(reel_rel)
    p_style = "margin:0 0 8px;font-size:0.88rem;color:var(--muted);"
    div_top = (
        "margin-bottom:20px;padding-top:12px;"
        "border-top:1px solid var(--border);"
    )
    div_last = "padding-top:12px;border-top:1px solid var(--border);"
    vid_attrs = (
        'class="safe-media reel-video" autoplay loop muted '
        'controls playsinline preload="metadata"'
    )
    r1 = "media/platos_flashlight_01_extract_map_swap.mp4"
    r2 = "media/platos_flashlight_02_speech_mosaic_chaining.mp4"
    r3 = "media/platos_flashlight_03_sparse_switch_unlock.mp4"
    return (
        '\n    <section class="card" id="reel">\n'
        '      <div class="sec-head">\n'
        "        <h2>Plato's Flashlight — Extending <em>Plato's Key</em> "
        "(4 Silent 1080p 60fps Loops)</h2>\n"
        '        <span class="badge badge-pass">1080P 60 FPS · SILENT LOOPS '
        "· EXTENDING PLATO'S KEY</span>\n"
        "      </div>\n"
        "      <p>Four beat-for-beat visual extensions crediting "
        "<strong>Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau &amp; Christopher R&eacute;"
        "</strong> (Stanford Hazy Research, <em>Plato's Key</em>). Each loop "
        "extends one official <em>Plato's Key</em> figure onto speech "
        "prosody, SwiGLU switches, and falsified boundaries (<code>0 B</code> "
        "stock weights · <code>certifies_zero_unknowns: false</code>).</p>\n\n"
        '      <div style="margin-bottom:20px;">\n'
        '        <h3 style="margin:0 0 6px;">Overview · Shared Prosody Globe '
        "&amp; Falsified Boundaries (18.5 s · extends Fig. 6 "
        "<code>#ss</code>)</h3>\n"
        f'        <p style="{p_style}">Five speech encoders/talkers rigidly '
        "align onto a shared prosody contour (<code>zohzoh</code> anchor), "
        "while <code>1-hop Text &rarr; TTS</code>, global text manifolds, and "
        "voiceless <code>shfsh</code> rebound at the <code>O(d)</code> "
        f'boundary. <a href="{esc_reel}" download>'
        "Download 1080p 60fps MP4</a>.</p>\n"
        f'        <video {vid_attrs} src="{esc_reel}">\n'
        "          Your browser does not support HTML5 video. "
        f'<a href="{esc_reel}">Download MP4</a>.\n'
        "        </video>\n"
        "      </div>\n\n"
        f'      <div id="reel-1" style="{div_top}">\n'
        '        <h3 style="margin:0 0 6px;">1 · Speech Talker Transfer &amp; '
        "Write Asymmetry (15.0 s · extends Fig. 1 <code>#mx</code>)</h3>\n"
        f'        <p style="{p_style}"><code>Extract</code> '
        "(<code>0.6B</code>, <code>0 B</code> kept) &rarr; "
        "<code>Rotate</code> (<code>0.6B &harr; 1.7B</code> Stiefel "
        "<code>+0.8884 / +0.9238</code>, RSA <code>+0.9748</code>; "
        "<code>1-hop Text &rarr; TTS</code> falsified) &rarr; "
        "<code>Write &amp; Test</code> (<code>Arm A 3.45 MB</code> meltdown "
        "vs. <code>Arm C 61.4 KB 0.0089 WER</code>, honestly noting "
        "<code>3/5</code> prereg / <code>Whispering 87.5%</code> voiced). "
        f'<a href="{r1}" download>Download 1080p 60fps MP4</a>.</p>\n'
        f'        <video {vid_attrs} src="{r1}">\n'
        "          Your browser does not support HTML5 video. "
        f'<a href="{r1}">Download MP4</a>.\n'
        "        </video>\n"
        "      </div>\n\n"
        f'      <div id="reel-2" style="{div_top}">\n'
        '        <h3 style="margin:0 0 6px;">2 · 3-Family Constant-Carrier '
        "Speech Mosaic (18.0 s · extends Fig. 3 <code>#cx</code>)</h3>\n"
        f'        <p style="{p_style}"><code>Whisper</code> &middot; '
        "<code>WavLM</code> &middot; <code>Qwen-Tok 12Hz</code> on "
        "zero-text-variance <code>zohzoh</code> "
        "(<code>+0.2852..+0.3312</code>, <code>p = 0.0042</code>), sweeping "
        "<code>Ambient O(d)</code> &rarr; <code>Subspace O(16) +0.7313</code> "
        "&rarr; honest drop at voiceless <code>shfsh</code> "
        "(<code>F0 = 0</code>, <code>WavLM p = 0.172</code>) &rarr; shared "
        "equatorial plane (<code>Simultaneous-GPA +0.7248</code>). "
        f'<a href="{r2}" download>Download 1080p 60fps MP4</a>.</p>\n'
        f'        <video {vid_attrs} src="{r2}">\n'
        "          Your browser does not support HTML5 video. "
        f'<a href="{r2}">Download MP4</a>.\n'
        "        </video>\n"
        "      </div>\n\n"
        f'      <div id="reel-3" style="{div_last}">\n'
        '        <h3 style="margin:0 0 6px;">3 · Sparse SwiGLU Switch '
        "Pullback &amp; Codec Split (15.5 s · extends Fig. 5 "
        "<code>#fig6</code>)</h3>\n"
        f'        <p style="{p_style}">Byte-matched linear probes track '
        "dense <code>L27</code> (<code>+0.8358</code>) yet flatten on sparse "
        "<code>Whispering L26#1854</code> (<code>+0.0843</code>); passing "
        "<code>8.2 KB</code> dual-weight <code>w_g, w_u</code> through "
        "<code>R &middot; SiLU</code> unlocks <code>+0.9200</code> "
        "(<code>17/17</code> switches <code>+0.9159</code> vs "
        "<code>+0.6007</code>, <code>Holm p = 4.58e-05</code>), while "
        "<code>Reverse Tok12Hz</code> preserves <code>0.0% F0</code> whisper "
        "at <code>0.0000 WER</code>. "
        f'<a href="{r3}" download>Download 1080p 60fps MP4</a>.</p>\n'
        f'        <video {vid_attrs} src="{r3}">\n'
        "          Your browser does not support HTML5 video. "
        f'<a href="{r3}">Download MP4</a>.\n'
        "        </video>\n"
        "      </div>\n"
        "    </section>"
    )


def _render_css() -> str:
    """Return the inline stylesheet for the zero-CDN showcase page.

    Returns:
        CSS rules string embedded inside a ``<style>`` block.
    """
    return """  :root {
    --bg: #f6f8fa;
    --surface: #ffffff;
    --navy: #0b0f17;
    --ink: #161b22;
    --muted: #57606a;
    --border: #d0d7de;
    --blue: #0072B2;
    --green: #009E73;
    --orange: #E69F00;
    --vermillion: #D55E00;
    --purple: #CC79A7;
    --warn-bg: #fff8eb;
    --pass-bg: #ecfdf5;
    --fail-bg: #fef2f2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
      Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.55;
    font-size: 15px;
  }
  a { color: var(--blue); text-decoration: none; font-weight: 600; }
  a:hover { text-decoration: underline; }
  code {
    background: #eef2f6;
    padding: 1px 5px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
      monospace;
    font-size: 0.88em;
  }
  header {
    background: var(--navy);
    color: #f0f6fc;
    border-bottom: 4px solid var(--orange);
    padding: 24px 20px;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 0 18px; }
  header h1 {
    margin: 0 0 6px;
    font-size: 1.55rem;
    letter-spacing: -0.01em;
  }
  header p { margin: 4px 0; color: #c9d1d9; font-size: 0.94rem; }
  .credit-bar {
    background: #161f2e;
    border: 1px solid #303c4f;
    border-left: 4px solid var(--orange);
    border-radius: 6px;
    padding: 10px 14px;
    margin-top: 14px;
    font-size: 0.9rem;
    color: #f8fafc;
  }
  .credit-bar strong { color: #ffd678; }
  .volume-dock {
    position: sticky;
    top: 0;
    z-index: 40;
    background: #ffffff;
    border-bottom: 1px solid var(--border);
    box-shadow: 0 2px 8px rgba(11,15,23,0.06);
    padding: 10px 0;
  }
  .volume-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .vol-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .vol-controls input[type="range"] {
    width: 170px;
    accent-color: var(--blue);
  }
  .vol-pill {
    background: var(--pass-bg);
    color: #065f46;
    border: 1px solid #a7f3d0;
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
  }
  main { padding: 22px 0 44px; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px 22px;
    margin-bottom: 20px;
  }
  .warn-card {
    background: var(--warn-bg);
    border-color: #f0c987;
    border-left: 5px solid var(--orange);
  }
  .sec-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }
  h2 { margin: 0 0 8px; font-size: 1.22rem; color: var(--navy); }
  h3 { margin: 0 0 4px; font-size: 1.02rem; color: var(--navy); }
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }
  .badge-pass {
    background: var(--pass-bg);
    color: #065f46;
    border: 1px solid #6ee7b7;
  }
  .badge-fail {
    background: var(--fail-bg);
    color: #991b1b;
    border: 1px solid #fca5a5;
  }
  .badge-warn {
    background: var(--warn-bg);
    color: #92400e;
    border: 1px solid #fcd34d;
  }
  .badge-neutral {
    background: #eef2f6;
    color: #334155;
    border: 1px solid #cbd5e1;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 12px;
    margin: 14px 0 4px;
  }
  .kpi {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue);
    border-radius: 6px;
    padding: 12px 14px;
  }
  .kpi.pass { border-top-color: var(--green); }
  .kpi.fail { border-top-color: var(--vermillion); }
  .kpi.warn { border-top-color: var(--orange); }
  .kpi .k-lbl {
    font-size: 0.76rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi .k-val {
    font-size: 1.25rem;
    font-weight: 800;
    color: var(--navy);
    margin: 3px 0;
  }
  .kpi .k-sub { font-size: 0.80rem; color: var(--muted); }
  .audio-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 14px;
  }
  .audio-card {
    background: #fbfcfd;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 14px 16px;
  }
  .audio-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 8px;
  }
  .audio-sub { font-size: 0.84rem; color: var(--muted); }
  .transcript {
    font-size: 0.87rem;
    background: #f1f5f9;
    border-left: 3px solid var(--blue);
    padding: 6px 10px;
    border-radius: 4px;
    margin: 8px 0 10px;
  }
  audio.safe-media { width: 100%; height: 38px; margin: 4px 0 8px; }
  video.reel-video {
    width: 100%;
    max-height: 600px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #ffffff;
    display: block;
  }
  .audio-meta {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 0.80rem;
    color: var(--muted);
  }
  .metrics-pill {
    margin-top: 8px;
    padding: 6px 9px;
    background: #eef2f6;
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
    color: #1e293b;
  }
  .takeaway { margin: 8px 0 0; font-size: 0.86rem; color: #334155; }
  .tour-box {
    background: #f0f7ff;
    border: 1px solid #b6d4fe;
    border-left: 5px solid var(--blue);
    border-radius: 7px;
    padding: 14px 16px;
    margin: 10px 0 18px;
  }
  .tour-box h3 { margin: 0 0 8px; color: var(--navy); font-size: 1.02rem; }
  .tour-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 10px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .tour-steps li {
    background: #ffffff;
    border: 1px solid #d0e2ff;
    border-radius: 6px;
    padding: 10px 12px;
    font-size: 0.88rem;
  }
  .group-block { margin-top: 22px; }
  .group-head {
    border-bottom: 2px solid var(--border);
    padding-bottom: 6px;
    margin-bottom: 12px;
  }
  .group-head h3 { margin: 0 0 3px; font-size: 1.08rem; color: var(--navy); }
  .group-head p { margin: 0; font-size: 0.88rem; color: var(--muted); }
  .human-guide { margin: 6px 0 8px; }
  .listen-for {
    margin: 0 0 5px;
    padding: 7px 10px;
    background: #fffbeb;
    border-left: 3px solid var(--orange);
    border-radius: 4px;
    font-size: 0.90rem;
    color: #1f2937;
  }
  .why-matters {
    margin: 0;
    font-size: 0.88rem;
    color: #334155;
  }
  .asr-fail {
    font-size: 0.84rem;
    background: var(--fail-bg);
    border-left: 3px solid var(--vermillion);
    padding: 6px 10px;
    border-radius: 4px;
    margin: 0 0 8px;
    color: #7f1d1d;
  }
  details.tech-details {
    margin-top: 8px;
    font-size: 0.82rem;
    color: var(--muted);
  }
  details.tech-details summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--blue);
  }
  .meter-toolbar {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  .meter-toolbar button, .meter-toolbar select {
    padding: 6px 12px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: #ffffff;
    font-weight: 600;
    cursor: pointer;
    color: var(--navy);
  }
  .meter-toolbar button.primary {
    background: var(--blue);
    color: #ffffff;
    border-color: var(--blue);
  }
  .meter-wrap { width: 100%; overflow-x: auto; }
  canvas.meter-canvas {
    width: 100%;
    height: auto;
    display: block;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #ffffff;
  }
  .fig-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 16px;
  }
  figure {
    margin: 0;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    background: #ffffff;
  }
  figure img { width: 100%; height: auto; display: block; border-radius: 4px; }
  figcaption { font-size: 0.84rem; color: var(--muted); margin-top: 8px; }
  footer {
    border-top: 1px solid var(--border);
    background: #ffffff;
    padding: 18px 0;
    color: var(--muted);
    font-size: 0.85rem;
  }"""


def _render_script(meter_json: str) -> str:
    """Return the inline vanilla JS controlling playback and the 12.5 Hz meter.

    Args:
        meter_json: Compact JSON string of per-utterance trait meter traces.

    Returns:
        JavaScript source string embedded inside a ``<script>`` block.
    """
    return f"""(function() {{
  const DEFAULT_VOL = 0.45;
  const slider = document.getElementById("masterVol");
  const volLabel = document.getElementById("volLabel");

  function applyVolume(v) {{
    const clamped = Math.max(0, Math.min(1, v));
    document.querySelectorAll("audio, video").forEach(function(el) {{
      el.volume = clamped;
    }});
    const pct = Math.round(clamped * 100);
    const suffix = pct === 45 ? " (Conservative Default)" : "";
    volLabel.textContent = pct + "%" + suffix;
  }}

  document.addEventListener("DOMContentLoaded", function() {{
    slider.value = String(Math.round(DEFAULT_VOL * 100));
    applyVolume(DEFAULT_VOL);
  }});
  slider.addEventListener("input", function() {{
    applyVolume(Number(slider.value) / 100.0);
  }});
  applyVolume(DEFAULT_VOL);

  // Embedded audited 12.5 Hz CSV trace payload
  const METER = {meter_json};
  const canvas = document.getElementById("meterCanvas");
  const ctx = canvas.getContext("2d");
  const uttSel = document.getElementById("uttSel");
  const scrub = document.getElementById("frameScrub");
  const readout = document.getElementById("frameReadout");
  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");

  let curUtt = "arctic_a0096";
  let curFrame = METER.utterances[curUtt]["L26#1854"].frames - 1;
  let timer = null;

  function drawPanel(yTop, height, title, d, kMax) {{
    const padL = 62, padR = 24, padT = 48, padB = 26;
    const x0 = padL, x1 = canvas.width - padR;
    const py0 = yTop + padT, py1 = yTop + height - padB;
    const n = d.frames;
    const allVals = d.truth.concat(d.dual, d.ridge, d.twoln);
    const ymin = Math.min.apply(null, allVals) - 0.15;
    const ymax = Math.max.apply(null, allVals) + 0.15;
    const px = function(i) {{
      return x0 + (x1 - x0) * (i / Math.max(1, n - 1));
    }};
    const py = function(v) {{
      return py1 - (py1 - py0) * ((v - ymin) / Math.max(1e-6, ymax - ymin));
    }};

    ctx.fillStyle = "#fbfcfd";
    ctx.fillRect(x0, py0, x1 - x0, py1 - py0);
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(x0, py0, x1 - x0, py1 - py0);

    // Zero line
    if (ymin < 0 && ymax > 0) {{
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#94a3b8";
      ctx.beginPath();
      ctx.moveTo(x0, py(0));
      ctx.lineTo(x1, py(0));
      ctx.stroke();
      ctx.restore();
    }}

    // Row 1: Title (dedicated row, never collides with legend)
    ctx.fillStyle = "#0b0f17";
    ctx.font = "bold 13px system-ui, sans-serif";
    ctx.fillText(title, x0, yTop + 16);

    // Row 2: Legend with dynamically measured spacing
    const legend = [
      ["Donor 0.6B Truth", "#111111", []],
      ["DualWeight_SwiGLU (8.2 KB)", "#0072B2", [6, 3]],
      ["DirectRidge (4.1 KB)", "#D55E00", []],
      ["TwoLayerNorm (8.2 KB)", "#CC79A7", [2, 3]]
    ];
    let lx = x0;
    ctx.font = "11.5px system-ui, sans-serif";
    legend.forEach(function(item) {{
      ctx.save();
      ctx.strokeStyle = item[1];
      ctx.lineWidth = 2.4;
      ctx.setLineDash(item[2]);
      ctx.beginPath();
      ctx.moveTo(lx, yTop + 34);
      ctx.lineTo(lx + 18, yTop + 34);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#334155";
      ctx.fillText(item[0], lx + 24, yTop + 38);
      const hasMeasure = typeof ctx.measureText === "function";
      const m = hasMeasure ? ctx.measureText(item[0]) : null;
      const validW = m && typeof m.width === "number" && m.width > 0;
      const tw = validW ? m.width : (item[0].length * 7.5);
      lx += 24 + Math.ceil(tw) + 22;
    }});

    // Y ticks
    ctx.fillStyle = "#64748b";
    ctx.font = "11px monospace";
    ctx.fillText(ymax.toFixed(1), 8, py0 + 10);
    ctx.fillText(ymin.toFixed(1), 8, py1);

    // Step traces
    const series = [
      [d.twoln, "#CC79A7", 1.5, [3, 3]],
      [d.ridge, "#D55E00", 1.8, []],
      [d.truth, "#111111", 2.5, []],
      [d.dual,  "#0072B2", 2.2, [6, 3]]
    ];
    series.forEach(function(s) {{
      const vals = s[0];
      ctx.save();
      ctx.strokeStyle = s[1];
      ctx.lineWidth = s[2];
      ctx.setLineDash(s[3]);
      ctx.beginPath();
      for (let i = 0; i <= kMax && i < n; i++) {{
        const x = px(i), y = py(vals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else {{
          ctx.lineTo(x, py(vals[i - 1]));
          ctx.lineTo(x, y);
        }}
      }}
      ctx.stroke();
      ctx.restore();
    }});

    // Playhead
    const hx = px(kMax);
    ctx.strokeStyle = "#E69F00";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(hx, py0);
    ctx.lineTo(hx, py1);
    ctx.stroke();

    // X ticks (seconds)
    ctx.fillStyle = "#64748b";
    ctx.font = "11px monospace";
    const maxS = Math.floor((n - 1) * 0.08);
    for (let sec = 0; sec <= maxS; sec++) {{
      const idx = Math.min(n - 1, Math.round(sec * 12.5));
      ctx.fillText(sec + "s", px(idx) - 6, py1 + 16);
    }}
  }}

  function renderMeter() {{
    const u = METER.utterances[curUtt];
    const n = u["L26#1854"].frames;
    scrub.max = String(n - 1);
    curFrame = Math.min(curFrame, n - 1);
    scrub.value = String(curFrame);
    const tStr = (curFrame * 0.08).toFixed(2);
    readout.textContent = (
      "frame " + (curFrame + 1) + "/" + n + "  (t=" + tStr + "s @ 12.5 Hz)"
    );
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const wTitle = (
      "Whispering Switch (L26#1854) — all-896 r: " +
      "SwiGLU +0.9200 vs DirectRidge +0.0763"
    );
    const lTitle = (
      "Laughing Switch (L26#2805) — all-896 r: " +
      "SwiGLU +0.9275 vs DirectRidge +0.1046"
    );
    drawPanel(4, 236, wTitle, u["L26#1854"], curFrame);
    drawPanel(244, 236, lTitle, u["L26#2805"], curFrame);
  }}

  function stopPlayback() {{
    if (timer) {{
      clearInterval(timer);
      timer = null;
      btnPlay.textContent = "Play 12.5 Hz Trace";
    }}
  }}

  uttSel.addEventListener("change", function() {{
    stopPlayback();
    curUtt = uttSel.value;
    curFrame = METER.utterances[curUtt]["L26#1854"].frames - 1;
    renderMeter();
  }});
  scrub.addEventListener("input", function() {{
    curFrame = Number(scrub.value);
    renderMeter();
  }});
  btnReset.addEventListener("click", function() {{
    stopPlayback();
    curFrame = 0;
    renderMeter();
  }});
  btnPlay.addEventListener("click", function() {{
    if (timer) {{
      stopPlayback();
      return;
    }}
    const startN = METER.utterances[curUtt]["L26#1854"].frames;
    if (curFrame >= startN - 1) curFrame = 0;
    btnPlay.textContent = "Pause Trace";
    timer = setInterval(function() {{
      const activeN = METER.utterances[curUtt]["L26#1854"].frames;
      if (curFrame >= activeN - 1) {{
        stopPlayback();
        return;
      }}
      curFrame += 1;
      renderMeter();
    }}, 80); // Exact 12.5 Hz = 80 ms/frame
  }});

  renderMeter();
}})();"""


def build_html(
    meter_payload: Dict[str, Any],
    audio_cards: List[Dict[str, Any]],
    reel_rel: Optional[str] = None,
    p2_summary_html: str = "",
) -> str:
    """Assemble the complete offline zero-CDN HTML document for the showcase.

    Args:
        meter_payload: Serialized 12.5 Hz trait meter data dictionary.
        audio_cards: Audited audio card descriptors.
        reel_rel: Optional relative path to the overview MP4 reel.
        p2_summary_html: Optional HTML summary snippet for Priority 2 v2.

    Returns:
        Complete HTML5 document string ready to write to ``docs/index.html``.
    """
    meter_json = json.dumps(meter_payload, separators=(",", ":"))
    cards_html = render_audio_cards(audio_cards)
    reel_block = _render_reel_block(reel_rel)
    css_block = _render_css()
    js_block = _render_script(meter_json)
    gh_url = "https://github.com/Atlas3DSS/platos-key-swiglu-pullback"
    hf_url = (
        "https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1">\n'
        "<title>Plato's Flashlight &amp; SwiGLU Pullback — Zero-CDN "
        "Interactive Audio Showcase</title>\n"
        "<style>\n"
        f"{css_block}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<header>\n"
        '  <div class="wrap">\n'
        "    <h1>Plato's Flashlight &amp; Dual-Weight SwiGLU Pullback — "
        "Interactive Audio Showcase</h1>\n"
        "    <p>Zero-CDN Self-Contained Evidence Page · Intermediate Audited "
        "Checkpoint (Codex PASS 0 CRIT / 0 MOD / 0 MIN on Priority 2 v2 · "
        "Zero Stock Weights)</p>\n"
        '    <div class="credit-bar">\n'
        "      <strong>Credit First:</strong> We thank "
        "<strong>Vivien Cheng</strong> (Stanford Hazy Research) — whose "
        "public post on X/Twitter announcing <em>Plato's Key</em> set this "
        "entire investigation in motion — together with Jerry Liu, Stuart H. Sul, Yasa Baig, Morris "
        "Yau, and Christopher R&eacute; (Cheng et al., 2026) and "
        "<code>areu01or00/qwen-tts-neuron-mapping</code> (2026).\n"
        "    </div>\n"
        "  </div>\n"
        "</header>\n\n"
        '<div class="volume-dock">\n'
        '  <div class="wrap volume-row">\n'
        '    <div class="vol-controls">\n'
        '      <label for="masterVol"><strong>Master Playback Volume:'
        "</strong></label>\n"
        '      <input id="masterVol" type="range" min="0" max="100" '
        'value="45" step="1" aria-label="Master playback volume">\n'
        '      <span id="volLabel" class="vol-pill">45% '
        "(Conservative Default)</span>\n"
        "    </div>\n"
        '    <div style="font-size:0.84rem;color:#57606a;">\n'
        "      All 11 preview WAVs normalized to "
        "<code>-18.4 to -18.0 LUFS</code> (<code>&le; -3.0 dBTP</code>, "
        "0 clipped; verify your own device/headphone volume) · Raw "
        "<code>24 kHz</code> WAVs linked separately ·\n"
        f'      <a href="{gh_url}">GitHub</a> ·\n'
        f'      <a href="{hf_url}">Hugging Face Keys</a>\n'
        "    </div>\n"
        "  </div>\n"
        "</div>\n\n"
        '<main class="wrap">\n'
        '  <section class="card">\n'
        "    <h2>Layer 0: 20-Second Plain-English Summary</h2>\n"
        "    <p>We tested where closed-form linear &amp; rigid "
        "<code>O(d)</code> coordinate maps survive across frozen speech and "
        "text models — and exactly where they break:</p>\n"
        '    <div class="kpi-grid">\n'
        '      <div class="kpi pass">\n'
        '        <div class="k-lbl">Stage 0 Speech Mosaic</div>\n'
        '        <div class="k-val">+0.3312 / +0.8431</div>\n'
        '        <div class="k-sub">Unseen carrier (p=0.0042) &amp; seed; '
        "0.0 text null; GPA +0.6423/+0.7248; 100% LOO</div>\n"
        "      </div>\n"
        '      <div class="kpi pass">\n'
        '        <div class="k-lbl">17/17 Sparse Switches</div>\n'
        '        <div class="k-val">+0.9159 vs +0.6007</div>\n'
        '        <div class="k-sub">SwiGLU pullback at 12.5 Hz (Holm '
        "p=4.58e-05), 8.2 KB/neuron, donor evicted</div>\n"
        "      </div>\n"
        '      <div class="kpi pass">\n'
        '        <div class="k-lbl">Speech Talker Anchor</div>\n'
        '        <div class="k-val">+0.8884 / +0.9238</div>\n'
        '        <div class="k-sub">0.6B &harr; 1.7B Stiefel (RSA +0.9748, '
        "skew tax 0.0009, orth err 3.39e-14)</div>\n"
        "      </div>\n"
        '      <div class="kpi fail">\n'
        '        <div class="k-lbl">1-Hop Text &rarr; TTS</div>\n'
        '        <div class="k-val">+0.1225 / +0.1407</div>\n'
        '        <div class="k-sub">FALSIFIED (BOTH_NULL); Global text '
        "M1/M4/M5/M6 BOTH_H3_NULL</div>\n"
        "      </div>\n"
        '      <div class="kpi warn">\n'
        '        <div class="k-lbl">Honest Seams &amp; Near-Misses</div>\n'
        '        <div class="k-val">F0=0 &amp; M3 p=0.0519</div>\n'
        '        <div class="k-sub">Voiceless whisper physics seam (+0.2105); '
        "M3 prosody beats Ridge 6/6 on n=12</div>\n"
        "      </div>\n"
        "    </div>\n"
        "  </section>\n\n"
        f"  {reel_block}\n\n"
        '  <section class="card" id="audio-showcase">\n'
        '    <div class="sec-head">\n'
        "      <h2>Hear the Experiment: Plain-English Guided Audio Showcase "
        "(11 Audited Clips)</h2>\n"
        '      <span class="badge badge-pass">-18.4 TO -18.0 LUFS · '
        "&le; -3.0 dBTP · 45% DEFAULT</span>\n"
        "    </div>\n"
        '    <div class="tour-box">\n'
        "      <h3>What Are We Actually Doing? (30-Second Novice Guide "
        "&mdash; Start Here)</h3>\n"
        '      <p style="margin:0 0 10px;font-size:0.90rem;color:#1e293b;">'
        "<strong>The goal:</strong> Take voice-control switches discovered "
        "inside a <em>small</em> AI speech model (<code>0.6B</code>), "
        "translate them into a <em>different, larger frozen</em> speech model "
        "(<code>1.7B</code>) without retraining, and then <strong>delete the "
        "small model (<code>0 B</code> kept)</strong>. <strong>What to "
        "expect:</strong> Do <em>not</em> listen for theatrical cartoon voice "
        "acting. Instead, focus on the <strong>two primary audible "
        "controls</strong> below &mdash; and read our honest notes where "
        "effects stay subtle or fail:</p>\n"
        '      <ul class="tour-steps">\n'
        '        <li><strong><a href="#step-1-break-fix">Control #1: Naive '
        "Linear Blowup vs. 61 KB SwiGLU Heads (A1 &rarr; A2 &rarr; A3):</a></strong> Naive "
        "cross-model copying (<code>A2</code>) melts down mid-sentence "
        "(<code>20.72 s</code>, <code>41.4%</code> words lost, "
        "<code>5.95x</code> raw RMS amplitude blowup, <code>18.18x</code> "
        "internal spike). Our <code>61 KB</code> SwiGLU-safe translator "
        "(<code>A3</code>, <code>0 B</code> donor) cures the meltdown "
        "completely (<code>7.92 s</code>, <code>0.0%</code> errors), keeping "
        "clean speech with gentler 24-clip suite mean expressivity than "
        "native <code>0.6B</code> (<code>F0 SD 41.7</code> vs. "
        "<code>51.1 Hz</code>).</li>\n"
        '        <li><strong><a href="#step-2-whisper">Control #2: Codec vs. '
        "Talker-LM Voicing Split (06 &rarr; 07 &rarr; 08):</a></strong> Neural "
        "&ldquo;whisper&rdquo; (<code>06</code>) stays <code>87.5%</code> "
        "pYIN-voiced (<code>HNR +5.27 dB</code>). A 1980s order-28 LPC filter "
        "(<code>07</code>) measures <code>0.0%</code> pYIN-voiced frames "
        "(<code>HNR &minus;4.94 dB</code>). Qwen's audio codec ALONE "
        "(<code>08</code>, zero language model) reproduces "
        "<code>0.0%</code> pYIN-voiced frames (<code>HNR &minus;4.64 dB</code>, "
        "<code>log-mel r = 0.9625</code>, <code>0.0% WER</code>), isolating "
        "the voicing shift to the talker LM on this utterance rather than the "
        "vocal codec.</li>\n"
        '        <li><strong><a href="#step-3-subtle">Why Clips 04 &amp; 05 '
        "Sound Subtle (Mild Donor Edits):</a></strong> Even inside the "
        "original un-transferred <code>0.6B</code> donor, Laughing "
        "(<code>laugh_mod 0.1967 &rarr; 0.2115</code>) and Natural Pauses "
        "(<code>pause_s 0.400 &rarr; 0.310 s</code>) were mild edits, not "
        "theatrical acting. Our <code>61 KB</code> transfer mirrors those "
        "mild shifts cleanly.</li>\n"
        "      </ul>\n"
        "    </div>\n"
        f"    {p2_summary_html}\n"
        f"    {cards_html}\n"
        "  </section>\n\n"
        '  <section class="card" id="trait-meter">\n'
        '    <div class="sec-head">\n'
        "      <h2>Live Interactive 12.5 Hz (24,000 / 1,920) Switch-Neuron "
        "Trait Meter</h2>\n"
        '      <span class="badge badge-pass">REAL UNSEEN CSV TRACES · '
        "ZERO JITTER</span>\n"
        "    </div>\n"
        "    <p>Every frame below is an exact <code>80 ms</code> "
        "(<code>12.5 Hz</code>) measurement from Codex-audited Experiment 01 "
        "(<code>Qwen3-TTS 0.6B &rarr; 1.7B</code>, donor weights evicted "
        "before evaluation). Scrub or play to watch "
        "<code>DualWeight_SwiGLU</code> (blue) lock onto donor ground truth "
        "(black) while linear <code>DirectRidge</code> (vermillion) and "
        "<code>TwoLayerNorm</code> (purple) flatten on sparse switches.</p>\n"
        '    <div class="meter-toolbar">\n'
        '      <button id="btnPlay" class="primary" type="button">'
        "Play 12.5 Hz Trace</button>\n"
        '      <button id="btnReset" type="button">Reset</button>\n'
        '      <label for="uttSel">Utterance:</label>\n'
        '      <select id="uttSel">\n'
        '        <option value="arctic_a0096">'
        "arctic_a0096 (47 frames, 3.68 s)</option>\n"
        '        <option value="arctic_a0074">'
        "arctic_a0074 (unseen CMU Arctic)</option>\n"
        "      </select>\n"
        '      <label for="frameScrub">Frame:</label>\n'
        '      <input id="frameScrub" type="range" min="0" max="46" '
        'value="46" style="width:200px;accent-color:#0072B2;">\n'
        '      <span id="frameReadout" style="font-family:monospace;'
        'font-size:0.86rem;">frame 47/47 (t=3.68s)</span>\n'
        "    </div>\n"
        '    <div class="meter-wrap">\n'
        '      <canvas id="meterCanvas" class="meter-canvas" width="1060" '
        'height="484"></canvas>\n'
        "    </div>\n"
        "  </section>\n\n"
        '  <section class="card" id="figures">\n'
        "    <h2>Audited Architecture &amp; Quantitative Figures (300 DPI, "
        "Zero Metadata)</h2>\n"
        '    <div class="fig-grid">\n'
        "      <figure>\n"
        '        <img src="figures/'
        'fig_architecture_speech_mosaic_and_pullback.png" '
        'alt="Plato\'s Flashlight conceptual architecture diagram">\n'
        "        <figcaption><strong>Architecture Overview:</strong> "
        "Surviving Speech-to-Speech Rigid <code>O(d)</code> Mosaic &amp; "
        "<code>17/17</code> Sparse SwiGLU Pullback contrasted against "
        "falsified dark holes (Global Text Manifolds &amp; 1-Hop "
        "Text&rarr;TTS / Write Wall).</figcaption>\n"
        "      </figure>\n"
        "      <figure>\n"
        '        <img src="figures/'
        'fig4_speech_mosaic_and_manifold_falsifications.png" '
        'alt="Stage 0, Part 2, and Part 1 quantitative results">\n'
        "        <figcaption><strong>Intermediate Quantitative Summary:"
        "</strong> (A) Stage 0 constant-carrier rigid <code>O(d)</code> "
        "speech mosaic &amp; voiceless <code>F0=0</code> seam; (B) Part 2 "
        "speech anchor vs falsified 1-hop <code>Text&rarr;TTS</code>; "
        "(C) Part 1 global text manifolds null &amp; <code>M3</code> "
        "near-miss (<code>p=0.0519</code>).</figcaption>\n"
        "      </figure>\n"
        "      <figure>\n"
        '        <img src="figures/fig1_mechanistic_split.png" '
        'alt="Dense linear collapse vs 17/17 sparse switches">\n'
        "        <figcaption><strong>Mechanistic Split:</strong> Dense "
        "<code>L27</code> speech (<code>+0.0087</code>) and dense text "
        "(<code>+0.0220</code>) collapse to linear ridge, while "
        "<code>17/17</code> sparse speech switches separate under "
        "multiplicative SwiGLU pullback "
        "(<code>Holm p=4.58e-05</code>).</figcaption>\n"
        "      </figure>\n"
        "    </div>\n"
        "  </section>\n"
        "</main>\n\n"
        "<footer>\n"
        '  <div class="wrap">\n'
        "    <strong>Epistemic Boundary:</strong> Intermediate audited "
        "checkpoint (active investigation ongoing). Local verification "
        "confirms bundle integrity and exact numeric reconciliation only; it "
        "does not certify absence of unmodeled confounds. · "
        "<code>certifies_zero_unknowns: false</code> · License: "
        "Apache-2.0.\n"
        "  </div>\n"
        "</footer>\n\n"
        "<script>\n"
        f"{js_block}\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


def main() -> int:
    """Parse CLI options, build the showcase HTML page, and print a receipt.

    Returns:
        Process exit code (``0`` on success).
    """
    ap = argparse.ArgumentParser(
        description="Build zero-CDN GitHub Pages Audio Showcase."
    )
    ap.add_argument("--csv", type=pathlib.Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--audio-cards-json", type=pathlib.Path, default=None)
    ap.add_argument("--reel-rel", type=str, default=None)
    ap.add_argument("--p2-summary-html", type=str, default="")
    args = ap.parse_args()

    meter = extract_meter_payload(args.csv)
    audio_cards = (
        json.loads(args.audio_cards_json.read_text(encoding="utf-8"))
        if args.audio_cards_json
        else []
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        build_html(meter, audio_cards, args.reel_rel, args.p2_summary_html),
        encoding="utf-8",
    )
    receipt = {
        "written": str(args.out),
        "audio_cards": len(audio_cards),
        "reel": args.reel_rel,
        "certifies_zero_unknowns": False,
    }
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
