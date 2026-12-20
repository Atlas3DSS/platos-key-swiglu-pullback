#!/usr/bin/env python3
"""Pure-CPU repository integrity, hygiene, PNG, HTML, and checksum verifier.

Validates Apache-2.0 + MITNC-1.0 Axiom-0 license identity, leak-free text and
Python bytecode constants, 300 DPI PNG metadata hygiene, HTML showcase
invariants, cross-file experiment reconciliation, and ``SHA256SUMS.txt``
completeness.
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import pathlib
import re
import socket
import statistics
import struct
import types
import zlib
from typing import Any, Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LICENSE_SHA256 = (
    "d8828ca49a3521849730f67aba7d5db3597fa46be204c1f5f3b3d6ae8e3140ac"
)
APACHE2_SHA256 = LICENSE_SHA256
TEXT_PNG_CHUNKS = {b"tEXt", b"zTXt", b"iTXt"}
BINARY_SUFFIXES = {
    ".gif",
    ".jpeg",
    ".jpg",
    ".mp4",
    ".npz",
    ".pdf",
    ".png",
    ".wav",
    ".webp",
    ".zip",
}

AUTHORIZED_MP4_FILES = [
    "docs/media/beat_0_intro.mp4",
    "docs/media/beat_1_nonsense_sphere.mp4",
    "docs/media/beat_2_falsification_wall.mp4",
    "docs/media/beat_3_switches_write.mp4",
    "docs/media/platos_flashlight_01_extract_map_swap.mp4",
    "docs/media/platos_flashlight_02_speech_mosaic_chaining.mp4",
    "docs/media/platos_flashlight_03_sparse_switch_unlock.mp4",
    "docs/media/platos_flashlight_typographic_reel.mp4",
]

GENERIC_LEAK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "abs_home_or_mount",
        re.compile(r"/(?:home|Users|mnt|root)/[A-Za-z0-9._-]+"),
    ),
    ("win_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    (
        "rfc1918_ip",
        re.compile(
            r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
            r"\.\d{1,3}\.\d{1,3}\b"
        ),
    ),
    (
        "internal_gpu_job_id",
        re.compile(r"\bgpu-\d{8}T\d{6}Z-[0-9a-f]{8}\b"),
    ),
    ("internal_attest_id", re.compile(r"\batt-[0-9a-f]{8}\b")),
    (
        "internal_queue_ref",
        re.compile(r"#[0-9]{4}\s+ref\b|rback_[0-9]{4}\b", re.IGNORECASE),
    ),
    (
        "vault_prefix_rule",
        re.compile(r"\bblind[-_][a-z0-9_-]+\b", re.IGNORECASE),
    ),
    (
        "vault_suffix_rule",
        re.compile(r"\b[a-z0-9]+_blind(?:_[a-z0-9]+)?\b", re.IGNORECASE),
    ),
)


def runtime_identity_tokens() -> List[str]:
    """Collect non-generic local username and hostname tokens for leak checks.

    Returns:
        Sorted list of runtime identity strings with length at least 4.
    """
    raw = set()
    for getter in (getpass.getuser, socket.gethostname):
        try:
            val = getter()
            if val and len(val) >= 4:
                raw.add(val)
        except Exception:
            pass
    for env_key in ("USER", "LOGNAME", "HOSTNAME"):
        val = os.environ.get(env_key, "").strip()
        if val and len(val) >= 4:
            raw.add(val)
    try:
        home_name = pathlib.Path.home().name
        if home_name and len(home_name) >= 4:
            raw.add(home_name)
    except Exception:
        pass
    generic_skip = {
        "admin",
        "build",
        "linux",
        "localhost",
        "root",
        "runner",
        "test",
        "ubuntu",
        "user",
    }
    return sorted(t for t in raw if t.lower() not in generic_skip)


def iter_repo_files(repo_root: pathlib.Path = REPO_ROOT) -> List[pathlib.Path]:
    """List all regular repository files excluding ``.git`` and caches.

    Args:
        repo_root: Root directory of the repository to traverse.

    Returns:
        Sorted list of regular file paths under ``repo_root``.
    """
    files: List[pathlib.Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if ".git" in rel_parts or "__pycache__" in rel_parts:
            continue
        files.append(path)
    return files


def sha256_file(path: pathlib.Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file.

    Args:
        path: Path to the file to hash.

    Returns:
        64-character hexadecimal SHA-256 digest string.

    Raises:
        OSError: If ``path`` cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_four_word_metrics(text: str) -> Dict[str, int]:
    """Compute four independent word-count metrics for markdown budget checks.

    Args:
        text: Raw markdown document text.

    Returns:
        Dictionary with keys ``whitespace``, ``md_stripped``,
        ``regex_words``, and ``hyphen_split``.
    """
    c_whitespace = len(text.split())
    stripped = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    stripped = re.sub(r"[#*_`>|~]", " ", stripped)
    c_md_stripped = len(stripped.split())
    c_regex = len(re.findall(r"\b\w+\b", stripped))
    c_hyphen = len(
        [
            tok
            for word in stripped.split()
            for tok in re.split(r"[-–—/]+", word)
            if re.search(r"[A-Za-z0-9]", tok)
        ]
    )
    return {
        "whitespace": c_whitespace,
        "md_stripped": c_md_stripped,
        "regex_words": c_regex,
        "hyphen_split": c_hyphen,
    }


def inspect_png(path: pathlib.Path) -> Dict[str, Any]:
    """Parse PNG chunks to verify CRCs, ``pHYs`` DPI, and zero text metadata.

    Args:
        path: Path to a PNG image file.

    Returns:
        Dictionary summarizing dimensions, byte length, ``pHYs`` tuple, text
        chunk count, CRC error count, and ``IEND`` presence.

    Raises:
        ValueError: If ``path`` lacks a valid 8-byte PNG signature.
    """
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {path}")
    pos = 8
    text_chunks = 0
    phys: Tuple[int, int, int] | None = None
    width = 0
    height = 0
    crc_errors = 0
    seen_iend = False
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        crc_start = pos + 8 + length
        stored_crc = struct.unpack(">I", raw[crc_start : crc_start + 4])[0]
        calc_crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            crc_errors += 1
        if ctype in TEXT_PNG_CHUNKS:
            text_chunks += 1
        elif ctype == b"IHDR":
            width, height = struct.unpack(">II", cdata[:8])
        elif ctype == b"pHYs":
            phys = struct.unpack(">IIB", cdata)
        elif ctype == b"IEND":
            seen_iend = True
        pos += 12 + length
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "bytes": len(raw),
        "width": width,
        "height": height,
        "phys": list(phys) if phys is not None else None,
        "text_chunks": text_chunks,
        "crc_errors": crc_errors,
        "seen_iend": seen_iend,
    }


def _walk_code_consts(code_obj: types.CodeType) -> Iterable[str]:
    """Recursively yield all string and decoded byte constants in code objects.

    Args:
        code_obj: Compiled Python ``types.CodeType`` object.

    Yields:
        String constants (and latin-1 decoded byte literals) found recursively
        inside ``code_obj.co_consts``.
    """
    for const in code_obj.co_consts:
        if isinstance(const, types.CodeType):
            yield from _walk_code_consts(const)
        elif isinstance(const, str):
            yield const
        elif isinstance(const, bytes):
            yield const.decode("latin-1", errors="replace")
        elif isinstance(const, (tuple, frozenset)):
            for item in const:
                if isinstance(item, types.CodeType):
                    yield from _walk_code_consts(item)
                elif isinstance(item, str):
                    yield item
                elif isinstance(item, bytes):
                    yield item.decode("latin-1", errors="replace")


def scan_text_for_leaks(
    text: str,
    id_patterns: Sequence[Tuple[str, re.Pattern[str]]],
) -> List[str]:
    """Check text against generic and runtime-identity leak regex patterns.

    Args:
        text: Text content to scan.
        id_patterns: Sequence of ``(label, compiled_regex)`` runtime patterns.

    Returns:
        List of ``"<label>:<matched_prefix>"`` strings for each triggered rule.
    """
    hits: List[str] = []
    for label, pat in GENERIC_LEAK_PATTERNS:
        match = pat.search(text)
        if match:
            hits.append(f"{label}:{match.group(0)[:48]}")
    for label, pat in id_patterns:
        match = pat.search(text)
        if match:
            hits.append(f"{label}:{match.group(0)[:48]}")
    return hits


def scan_repo_leaks(
    repo_root: pathlib.Path = REPO_ROOT,
) -> Dict[str, List[str]]:
    """Scan all non-binary repository files and Python ``co_consts`` for leaks.

    Args:
        repo_root: Root directory of the repository to scan.

    Returns:
        Mapping from repository-relative file paths to lists of leak matches;
        empty dictionary when clean.
    """
    id_patterns = [
        (
            f"runtime_id_{idx}",
            re.compile(r"\b" + re.escape(tok) + r"\b", re.IGNORECASE),
        )
        for idx, tok in enumerate(runtime_identity_tokens())
    ]
    findings: Dict[str, List[str]] = {}
    for path in iter_repo_files(repo_root):
        rel = str(path.relative_to(repo_root))
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        hits = scan_text_for_leaks(text, id_patterns)
        if hits:
            findings[rel] = hits
        if path.suffix == ".py":
            code = compile(text, rel, "exec")
            const_hits: List[str] = []
            for const_str in _walk_code_consts(code):
                ch = scan_text_for_leaks(const_str, id_patterns)
                const_hits.extend(f"co_consts:{x}" for x in ch)
            if const_hits:
                findings.setdefault(rel, []).extend(const_hits)
    return findings


def verify_sha256sums(repo_root: pathlib.Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify ``SHA256SUMS.txt`` completeness and exact file digest parity.

    Args:
        repo_root: Root directory of the repository.

    Returns:
        Dictionary with ``passed``, file count, ``missing``, ``extra``,
        ``mismatched``, and ``sha256sums_sha256`` fields.
    """
    sums_path = repo_root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return {"passed": False, "error": "Missing SHA256SUMS.txt"}
    listed: Dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    expected_files = {
        str(p.relative_to(repo_root))
        for p in iter_repo_files(repo_root)
        if p.name != "SHA256SUMS.txt"
    }
    missing = sorted(expected_files - set(listed.keys()))
    extra = sorted(set(listed.keys()) - expected_files)
    mismatched: List[str] = []
    for rel, digest in sorted(listed.items()):
        fp = repo_root / rel
        if not fp.is_file() or sha256_file(fp) != digest:
            mismatched.append(rel)
    return {
        "passed": not missing and not extra and not mismatched,
        "count": len(listed),
        "missing": missing,
        "extra": extra,
        "mismatched": mismatched,
        "sha256sums_sha256": sha256_file(sums_path),
    }


def verify_showcase_html(
    repo_root: pathlib.Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Verify offline zero-CDN audio showcase HTML and authorized media files.

    Args:
        repo_root: Root directory of the repository.

    Returns:
        Dictionary containing ``passed`` and per-invariant boolean ``checks``.
    """
    html_p = repo_root / "docs" / "index.html"
    if not html_p.is_file():
        return {"passed": False, "error": "Missing docs/index.html"}
    txt = html_p.read_text(encoding="utf-8")
    reel_webps = (
        "platos_flashlight_typographic_reel.webp",
        "platos_flashlight_01_extract_map_swap.webp",
        "platos_flashlight_02_speech_mosaic_chaining.webp",
        "platos_flashlight_03_sparse_switch_unlock.webp",
    )
    reel_mp4s = (
        "platos_flashlight_typographic_reel.mp4",
        "platos_flashlight_01_extract_map_swap.mp4",
        "platos_flashlight_02_speech_mosaic_chaining.mp4",
        "platos_flashlight_03_sparse_switch_unlock.mp4",
    )
    found_mp4s = sorted(
        str(p.relative_to(repo_root)) for p in repo_root.rglob("*.mp4")
    )
    checks = {
        "vivien_cheng_credit": (
            "Vivien Cheng" in txt and "Stanford Hazy Research" in txt
        ),
        "default_vol_0p45": (
            "DEFAULT_VOL = 0.45" in txt and 'value="45"' in txt
        ),
        "zero_external_cdn": not re.search(
            r"<(?:script|link)\b[^>]+https?://", txt, re.IGNORECASE
        ),
        "has_audio_controls": (
            "<audio " in txt
            and "preview_lufs18/" in txt
            and "raw_24khz/" in txt
        ),
        "authorized_typographic_reel_only": (
            found_mp4s == AUTHORIZED_MP4_FILES
            and all(
                (repo_root / "docs" / "media" / name).is_file()
                for name in reel_webps
            )
            and all(f'src="media/{name}"' in txt for name in reel_mp4s)
        ),
        "has_12p5hz_meter": "meterCanvas" in txt and "arctic_a0096" in txt,
        "epistemic_flag": "certifies_zero_unknowns: false" in txt,
    }
    return {"passed": all(checks.values()), "checks": checks}


def reconcile_experiment_data(
    repo_root: pathlib.Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Cross-check experiment CSV tables against sanitized JSON summaries.

    Args:
        repo_root: Root directory of the repository.

    Returns:
        Dictionary containing ``passed`` and per-experiment boolean ``checks``.
    """
    exp01_dir = repo_root / "experiments" / "01_speech_switch_pullback"
    exp02_dir = repo_root / "experiments" / "02_cross_family_text_pullback"
    exp03_dir = repo_root / "experiments" / "03_write_asymmetry"
    exp04_dir = repo_root / "experiments" / "04_speech_prosody_mosaic_stage0"
    exp05_dir = (
        repo_root / "experiments" / "05_speech_talker_vs_text_tts_part2"
    )
    exp06_dir = (
        repo_root / "experiments" / "06_global_text_manifold_dual_h3_part1"
    )

    exp01_json = json.loads(
        (exp01_dir / "results_summary.json").read_text(encoding="utf-8")
    )
    exp02_json = json.loads(
        (exp02_dir / "results_summary.json").read_text(encoding="utf-8")
    )
    exp03_json = json.loads(
        (exp03_dir / "results_summary.json").read_text(encoding="utf-8")
    )
    exp04_json = json.loads(
        (exp04_dir / "results_summary.json").read_text(encoding="utf-8")
    )
    exp05_json = json.loads(
        (exp05_dir / "results_summary.json").read_text(encoding="utf-8")
    )
    exp06_json = json.loads(
        (exp06_dir / "results_summary.json").read_text(encoding="utf-8")
    )

    with (exp01_dir / "per_neuron_417_spearman.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        n_rows = list(csv.DictReader(fh))
    with (exp01_dir / "per_frame_17traits_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        f_rows = list(csv.DictReader(fh))
    with (exp02_dir / "per_lexeme_ood_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        l_rows = list(csv.DictReader(fh))
    with (exp03_dir / "per_clip_dsp_wer.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        w_rows = list(csv.DictReader(fh))

    unmeasured_arms = (
        "arm_b_sink_fixed_rms_matched",
        "arm_c_host_calibrated_write_head",
        "native_06b",
    )
    unmeasured_bc_dp = [
        r
        for r in w_rows
        if r["arm"] in unmeasured_arms
        and (
            r["down_proj_rms_ratio_raw_mean"] != ""
            or r["down_proj_rms_ratio_raw_token_max"] != ""
        )
    ]
    with (exp04_dir / "pairwise_rigid_alignment.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        s0_rows = {(r["slice"], r["pair_id"]): r for r in csv.DictReader(fh)}
    with (exp05_dir / "part2_pair_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        p2_rows = {r["pair_id"]: r for r in csv.DictReader(fh)}

    l27 = [r for r in n_rows if int(r["layer"]) == 27]
    t17 = [r for r in n_rows if r["group"] != "400"]
    t17_wins = sum(
        float(r["r_dualweight_swiglu"])
        > max(
            float(r["r_direct_ridge"]),
            float(r["r_dualsum"]),
            float(r["r_two_layernorm"]),
        )
        for r in t17
    )
    strict_nl = [r for r in l_rows if int(r["strict_non_latin"]) == 1]

    med_all417 = statistics.median(
        float(r["r_dualweight_swiglu"]) for r in n_rows
    )
    med_17 = statistics.median(float(r["r_dualweight_swiglu"]) for r in t17)
    exp01_med_all = exp01_json["subsets"]["all_417"][
        "dualweight_swiglu_median_r"
    ]
    exp01_med_17 = exp01_json["subsets"]["sparse_17_named_traits"][
        "dualweight_swiglu_median_r"
    ]
    s0_key = (
        "SLICE_UNSEEN_CARRIER",
        "whisper_small_en_L8__vs__qwen3_tts_tok12hz_L8",
    )
    tok12hz_split = exp03_json["reverse_tok12hz_whisper_causal_split"]
    arm_c_bytes = exp03_json["reproduced_arms"][
        "arm_c_61kb_swiglu_write_heads"
    ]["serialized_tensor_bytes"]

    checks = {
        "exp01_n_neurons_417": len(n_rows) == 417,
        "exp01_n_l27_304": len(l27) == 304,
        "exp01_n_17_traits": len(t17) == 17 and t17_wins == 17,
        "exp01_frame_rows_15232": len(f_rows) == 896 * 17,
        "exp01_med_all417_match": abs(med_all417 - exp01_med_all) < 1e-5,
        "exp01_med_17traits_match": abs(med_17 - exp01_med_17) < 1e-5,
        "exp02_lexeme_rows_800": len(l_rows) == 800,
        "exp02_strict_non_latin_167": len(strict_nl) == 167,
        "exp02_gates_falsified": (
            exp02_json["kill_gates"]["G_BYTE"]["verdict"] == "FALSIFIED"
            and exp02_json["kill_gates"]["G_SCRIPT"]["verdict"]
            == "FALSIFIED_CROSSFAMILY_RECOVERY"
        ),
        "exp03_arm_c_61448_bytes": arm_c_bytes == 61448,
        "exp03_csv_528_rows": len(w_rows) == 528,
        "exp03_unmeasured_down_proj_blank": len(unmeasured_bc_dp) == 0,
        "exp03_tok12hz_zero_voicing": (
            tok12hz_split["lpc_whisper_decoded_pyin_voicing"] == 0.0
        ),
        "exp04_stage0_unseen_carrier": (
            abs(float(s0_rows[s0_key]["rigid_ambient_r"]) - 0.3312) < 1e-3
        ),
        "exp04_stage0_survived": (
            exp04_json["kill_gates"]["G_CONSTANT_CARRIER_PURE_PROSODY"][
                "verdict"
            ]
            == "SURVIVED"
        ),
        "exp05_part2_anchor_0p8884": (
            abs(
                float(
                    p2_rows["tts06b_talker_to_tts17b_talker"][
                        "stiefel_ood_pearson_r"
                    ]
                )
                - 0.8884
            )
            < 1e-3
        ),
        "exp05_part2_1hop_falsified": (
            abs(
                float(
                    p2_rows["qwen4b_l19_to_tts06b_talker"][
                        "stiefel_ood_pearson_r"
                    ]
                )
                - 0.1225
            )
            < 1e-3
        ),
        "exp06_part1_dual_h3_null": (
            exp06_json["kill_gates"]["G_H3_DUAL_DECOMPOSITION"]["verdict"]
            == "BOTH_H3_NULL"
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def verify_all(repo_root: pathlib.Path = REPO_ROOT) -> Dict[str, Any]:
    """Run all repository integrity, leak, figure, showcase, and hash checks.

    Args:
        repo_root: Root directory of the repository to verify.

    Returns:
        Aggregated JSON-serializable verification report dictionary.
    """
    lic_path = repo_root / "LICENSE"
    lic_sha = sha256_file(lic_path) if lic_path.is_file() else None
    lic_text = (
        lic_path.read_text(encoding="utf-8") if lic_path.is_file() else ""
    )
    lic_ok = (
        lic_sha == LICENSE_SHA256
        and "Apache License" in lic_text
        and "Version 2.0, January 2004" in lic_text
        and "LicenseRef-Apache-2.0-WITH-MITNC-1.0" in lic_text
    )
    png_reports = [
        inspect_png(p) for p in sorted((repo_root / "figures").glob("*.png"))
    ]
    png_ok = len(png_reports) == 5 and all(
        r["phys"] == [11811, 11811, 1]
        and r["text_chunks"] == 0
        and r["crc_errors"] == 0
        and r["seen_iend"]
        for r in png_reports
    )
    leaks = scan_repo_leaks(repo_root)
    recon = reconcile_experiment_data(repo_root)
    showcase = verify_showcase_html(repo_root)
    sums = verify_sha256sums(repo_root)
    word_counts = {
        name: count_four_word_metrics(
            (repo_root / name).read_text(encoding="utf-8")
        )
        for name in ("TOP_PAGE_SUMMARY.md", "README.md")
    }
    no_pycache = not any(
        p.name == "__pycache__" or p.suffix == ".pyc"
        for p in repo_root.rglob("*")
    )
    no_paper_draft = (
        not (repo_root / "PAPER.md").exists()
        and not (repo_root / "paper").exists()
    )
    passed = (
        lic_ok
        and png_ok
        and not leaks
        and recon["passed"]
        and showcase["passed"]
        and sums["passed"]
        and no_pycache
        and no_paper_draft
        and all(v <= 400 for v in word_counts["TOP_PAGE_SUMMARY.md"].values())
    )
    return {
        "passed": passed,
        "license_ok": lic_ok,
        "license_apache2_ok": lic_ok,
        "png_ok": png_ok,
        "pngs": png_reports,
        "leak_findings": leaks,
        "reconciliation": recon,
        "showcase": showcase,
        "sha256sums": sums,
        "word_counts": word_counts,
        "no_pycache": no_pycache,
        "paper_draft_held_out": no_paper_draft,
        "certifies_zero_unknowns": False,
    }


def main() -> int:
    """Execute full repository verification and print the JSON report.

    Returns:
        ``0`` if every verification invariant passes, otherwise ``1``.
    """
    report = verify_all(REPO_ROOT)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
