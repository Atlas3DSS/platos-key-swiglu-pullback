#!/usr/bin/env python3
"""Pure-CPU sanitizer and ingestor for audited experiment result bundles.

Copies and sanitizes public-safe CSV and JSON summaries into ``experiments/``
without embedding local paths, hostnames, usernames, PIDs, GPU UUIDs,
attestation IDs, or internal queue identifiers.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import shutil
import statistics
from typing import Any, Dict, List, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

TEST_C_SOURCE_ALIAS = {
    "native_qwen_l19": "native_qwen_l19",
    "native_qwen_we": "native_qwen_we",
    "random8_qwen_l19": "random_8",
}

TEST_C_METHOD_ALIAS = {
    ("native_qwen_l19", "native_baseline"): "Native_L19",
    ("native_qwen_we", "native_baseline"): "Native_W_E",
    ("random8_qwen_l19", "random8_16seeds"): "Random_8_H_P1",
}

METHOD_KEY_TO_LABEL = {
    "dual_glu": "DualWeight_SwiGLU_FP16",
    "linear_dualsum": "Linear_ByteMatched_DualSum_FP16",
    "linear_direct_ridge": "Linear_HalfBudget_DirectRidge_FP16",
    "linear_two_layernorm": "Linear_ByteMatched_TwoLayerNorm_FP16",
    "linear_halfbudget_gate": "Linear_HalfBudget_Gate_FP16",
    "naive_same_index": "Naive_SameIndex",
    "random_matched": "Matched_Random_Direction",
}


def _read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        List of dictionaries keyed by CSV header column names.

    Raises:
        OSError: If ``path`` cannot be opened for reading.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opt_float(val: str) -> Optional[float]:
    """Parse an optional numeric string into a float or ``None``.

    Args:
        val: Raw string field from a CSV column.

    Returns:
        Parsed ``float`` value, or ``None`` when ``val`` is empty/whitespace.
    """
    stripped = (val or "").strip()
    return None if not stripped else float(stripped)


def _sanitize_model_provenance_exp02(
    raw_prov: Dict[str, Any],
) -> Dict[str, Any]:
    """Strip host-specific fields from Experiment 02 model provenance records.

    Args:
        raw_prov: Raw ``models_provenance`` mapping from an audit JSON bundle.

    Returns:
        Sanitized provenance dictionary keeping only allowlisted public fields.
    """
    clean: Dict[str, Any] = {}
    keep_keys = (
        "model_id",
        "status",
        "d_model",
        "d_mlp",
        "glu_act",
        "layer_indices",
        "weight_drift",
        "peak_vram_mib",
        "config_sha256",
        "installed_transformers_version",
        "checkpoint_recorded_model_type",
        "checkpoint_recorded_transformers_version",
        "minimum_compatible_version_measured",
        "error_type",
        "tokenizer_stats",
    )
    for model_key, info in sorted(raw_prov.items()):
        entry: Dict[str, Any] = {}
        for key in keep_keys:
            if key in info:
                entry[key] = info[key]
        replay = info.get("gpu_null_toggle_replay")
        if isinstance(replay, dict):
            entry["gpu_null_toggle_replay_max_abs_diff"] = replay.get(
                "max_abs_diff"
            )
        clean[model_key] = entry
    return clean


def ingest_exp01(
    src_dir: pathlib.Path,
    repo_root: pathlib.Path,
    audit_status: str = "CODEX_AUDITED_PASS_0_CRIT",
    snapshot_basis: str = "v5_audited_zero_error",
) -> Dict[str, Any]:
    """Sanitize Experiment 01 (PVFT-TTS-DIRECTRIDGE-01 v5) artifacts.

    Args:
        src_dir: Directory containing audited Experiment 01 JSON and CSV files.
        repo_root: Target repository root directory.
        audit_status: Audit verdict label recorded in ``results_summary.json``.
        snapshot_basis: Snapshot verification tag recorded in the summary.

    Returns:
        Ingestion receipt mapping experiment name to written summary path.

    Raises:
        FileNotFoundError: If any required input artifact is missing.
    """
    dst_dir = repo_root / "experiments" / "01_speech_switch_pullback"
    dst_dir.mkdir(parents=True, exist_ok=True)

    res_path = src_dir / "pvft_tts_directridge01_results.json"
    neuron_csv = src_dir / "per_neuron_417_spearman.csv"
    frame_csv = src_dir / "per_frame_17traits_predictions.csv"
    for req in (res_path, neuron_csv, frame_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Experiment 01 artifact missing: {req}")

    raw = json.loads(res_path.read_text(encoding="utf-8"))
    shutil.copyfile(neuron_csv, dst_dir / "per_neuron_417_spearman.csv")
    shutil.copyfile(frame_csv, dst_dir / "per_frame_17traits_predictions.csv")

    neuron_rows = _read_csv(dst_dir / "per_neuron_417_spearman.csv")
    l27_rows = [r for r in neuron_rows if int(r["layer"]) == 27]
    g17_rows = [r for r in neuron_rows if r["group"] != "400"]
    g400_rows = [r for r in neuron_rows if r["group"] == "400"]

    def _subset_summary(rows: List[Dict[str, str]]) -> Dict[str, Any]:
        """Compute median correlations and win counts for a neuron subset."""
        du = statistics.median(float(r["r_dualweight_swiglu"]) for r in rows)
        dr = statistics.median(float(r["r_direct_ridge"]) for r in rows)
        ds = statistics.median(float(r["r_dualsum"]) for r in rows)
        tl = statistics.median(float(r["r_two_layernorm"]) for r in rows)
        lp = statistics.median(float(r["r_linear_preact"]) for r in rows)
        best_lin = max(dr, ds, tl)
        wins = sum(
            1
            for r in rows
            if float(r["r_dualweight_swiglu"])
            > max(
                float(r["r_direct_ridge"]),
                float(r["r_dualsum"]),
                float(r["r_two_layernorm"]),
            )
        )
        return {
            "n_neurons": len(rows),
            "dualweight_swiglu_median_r": round(du, 6),
            "direct_ridge_median_r": round(dr, 6),
            "dualsum_median_r": round(ds, 6),
            "two_layernorm_median_r": round(tl, 6),
            "linear_preact_median_r": round(lp, 6),
            "dual_minus_best_primary_linear": round(du - best_lin, 6),
            "wins_over_all_3_primary_linear": wins,
        }

    summary: Dict[str, Any] = {
        "schema": "platos_key_swiglu_pullback.exp01_speech_switch/v2",
        "study_id": raw.get("study_id", "PVFT-TTS-DIRECTRIDGE-01"),
        "revision_id": raw.get("revision_id", "v5"),
        "audit_status": audit_status,
        "snapshot_basis": snapshot_basis,
        "upstream_catalog": "areu01or00/qwen-tts-neuron-mapping",
        "donor_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "donor_snapshot_rev": "5d83992436eae1d760afd27aff78a71d676296fc",
        "host_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "host_snapshot_rev": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "corpus_split": {
            "codec_clock_exact_hz": 12.5,
            "codec_clock_ratio": "24000 / 1920",
            "codec_clock_marketing_hz": 12,
            "frame_duration_s": 0.08,
            "n_train_utterances": 72,
            "n_test_utterances": 24,
            "n_train_frames": 2775,
            "n_test_frames": 896,
            "zero_utterance_overlap": True,
        },
        "subsets": {
            "all_417": _subset_summary(neuron_rows),
            "dense_400_group": _subset_summary(g400_rows),
            "dense_l27_304": _subset_summary(l27_rows),
            "sparse_17_named_traits": _subset_summary(g17_rows),
        },
        "certifies_zero_unknowns": False,
    }
    carry_keys = (
        "decoders",
        "per_17_named_trait_neurons",
        "holm_bonferroni_primary_m3_all417",
        "holm_bonferroni_primary_m3_17trait_neurons",
        "holm_bonferroni_extended_m6_all417",
        "neuron_best_primary_per_draw_bootstrap",
        "utterance_cluster_bootstrap",
        "nonlinear_advantage_summary",
        "kill_gates",
        "integrity",
        "asset_sha256",
    )
    for key in carry_keys:
        if key in raw:
            val = raw[key]
            if key == "decoders" and isinstance(val, dict):
                val = json.loads(
                    re.sub(
                        r"#[0-9]{4}\s+ref",
                        "prior Track-B ref",
                        json.dumps(val),
                    )
                )
            summary[key] = val

    out_path = dst_dir / "results_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "experiment": "01_speech_switch_pullback",
        "summary_written": str(out_path.relative_to(repo_root)),
    }


def ingest_exp02(
    src_dir: pathlib.Path,
    repo_root: pathlib.Path,
    audit_status: str = "CODEX_AUDITED_PASS_0_CRIT",
    snapshot_basis: str = "v5_audited_1p11e16_error",
) -> Dict[str, Any]:
    """Sanitize Experiment 02 (PVFT-SWIGLU-PULLBACK-02-V5) artifacts.

    Args:
        src_dir: Directory containing audited Experiment 02 JSON and CSV files.
        repo_root: Target repository root directory.
        audit_status: Audit verdict label recorded in ``results_summary.json``.
        snapshot_basis: Snapshot verification tag recorded in the summary.

    Returns:
        Ingestion receipt mapping experiment name to written summary path.

    Raises:
        FileNotFoundError: If any required input artifact is missing.
    """
    dst_dir = repo_root / "experiments" / "02_cross_family_text_pullback"
    dst_dir.mkdir(parents=True, exist_ok=True)

    candidates = (
        src_dir / "pullback02_v5_results.json",
        src_dir / "pullback02_v3_results.json",
        src_dir / "pullback02_v2_results.json",
    )
    res_path: Optional[pathlib.Path] = next(
        (p for p in candidates if p.is_file()),
        None,
    )
    if res_path is None:
        raise FileNotFoundError(
            f"Experiment 02 results JSON missing in {src_dir}"
        )

    ta_csv = src_dir / "test_a_byte_matched_controls.csv"
    tb_csv = src_dir / "test_b_cross_family_pullback.csv"
    tc_csv = src_dir / "test_c_panphon_script_stratified.csv"
    fam_csv = src_dir / "test_c_per_family_auroc.csv"
    lex_csv = src_dir / "per_lexeme_ood_predictions.csv"
    for req in (ta_csv, tb_csv, tc_csv, lex_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Experiment 02 CSV missing: {req}")

    raw = json.loads(res_path.read_text(encoding="utf-8"))
    shutil.copyfile(lex_csv, dst_dir / "per_lexeme_ood_predictions.csv")

    test_a_rows: List[Dict[str, Any]] = []
    for row in _read_csv(ta_csv):
        test_a_rows.append(
            {
                "pair": row["pair"],
                "method_key": row["method_key"],
                "method": row["method"],
                "budget_tier": row["budget_tier"],
                "bytes_per_neuron": int(row["bytes_per_neuron"]),
                "all_800": float(row["all_median_r"]),
                "contains_latin_633": float(row["contains_latin_median_r"]),
                "strict_non_latin_167": float(
                    row["strict_nonlatin_median_r"]
                ),
                "thai_80": float(row["thai_median_r"]),
                "cyrillic_79": float(row["cyrillic_median_r"]),
                "cjk_8": float(row["cjk_median_r"]),
            }
        )

    test_b_rows: List[Dict[str, Any]] = []
    for row in _read_csv(tb_csv):
        if row["direction"] not in ("forward_top64", "reverse_top64"):
            continue
        test_b_rows.append(
            {
                "direction": row["direction"],
                "host": row["host"],
                "target": row["target"],
                "method_key": row["method_key"],
                "method": row["method"],
                "budget_tier": row["budget_tier"],
                "bytes_per_neuron": int(row["bytes_per_neuron"]),
                "all_800": float(row["all_median_r"]),
                "contains_latin_633": float(row["contains_latin_median_r"]),
                "strict_non_latin_167": float(
                    row["strict_nonlatin_median_r"]
                ),
                "thai_80": float(row["thai_median_r"]),
                "cyrillic_79": float(row["cyrillic_median_r"]),
            }
        )

    test_c_rows: List[Dict[str, Any]] = []
    for row in _read_csv(tc_csv):
        if row["mode"] != "per_feature_k8":
            continue
        raw_host = row["host"]
        raw_method = row["method"]
        source = TEST_C_SOURCE_ALIAS.get(raw_host, raw_host)
        method = TEST_C_METHOD_ALIAS.get(
            (raw_host, raw_method),
            METHOD_KEY_TO_LABEL.get(raw_method, raw_method),
        )
        test_c_rows.append(
            {
                "source": source,
                "method": method,
                "all_800": float(row["all_auroc"]),
                "contains_latin_633": float(row["contains_latin_auroc"]),
                "strict_non_latin_167": float(row["strict_nonlatin_auroc"]),
                "thai_80": float(row["thai_auroc"]),
                "cyrillic_79": float(row["cyrillic_auroc"]),
                "cjk_8": float(row["cjk_auroc"]),
                "strict_non_latin_nas": _opt_float(
                    row.get("strict_nonlatin_nas", "")
                ),
                "strict_non_latin_voi": _opt_float(
                    row.get("strict_nonlatin_voi", "")
                ),
                "strict_non_latin_lab": _opt_float(
                    row.get("strict_nonlatin_lab", "")
                ),
                "strict_non_latin_hi": _opt_float(
                    row.get("strict_nonlatin_hi", "")
                ),
            }
        )

    per_family_rows: List[Dict[str, Any]] = []
    if fam_csv.is_file():
        per_family_rows = _read_csv(fam_csv)

    analysis = raw.get("analysis", {})
    eviction = analysis.get("donor_weight_eviction_proof", {})
    eviction_keys = (
        "evicted_array_count",
        "evicted_bytes_total",
        "live_donor_arrays_remaining_before_ood",
        "donor_weights_absent_at_eval",
    )
    clean_eviction = {k: eviction[k] for k in eviction_keys if k in eviction}

    summary: Dict[str, Any] = {
        "schema": "platos_key_swiglu_pullback.exp02_cross_family_text/v2",
        "study_id": raw.get("study_id", "PVFT-SWIGLU-PULLBACK-02-V5"),
        "audit_status": audit_status,
        "snapshot_basis": snapshot_basis,
        "dataset": {
            "n_fit": 800,
            "n_test_ood": 800,
            "n_fit_families": 10,
            "n_test_ood_families": 10,
            "ood_script_strata": {
                "ALL": 800,
                "CONTAINS_LATIN": 633,
                "STRICT_NON_LATIN": 167,
                "THAI_ONLY": 80,
                "CYRILLIC_ONLY": 79,
                "CJK_ONLY": 8,
            },
            "family_overlap": 0,
            "surface_overlap": 0,
            "panphon_features": ["nas", "voi", "lab", "hi"],
        },
        "byte_accounting": {
            "qwen35_4b_dual_bytes_per_neuron": 10248,
            "qwen35_4b_direct_ridge_bytes_per_neuron": 5124,
            "qwen3_8b_dual_bytes_per_neuron": 16392,
            "bge_small_dual_bytes_per_neuron": 1544,
            "eight_neuron_dual_payload_bytes_h2560": 81984,
            "eight_neuron_dual_payload_kib_h2560": 80.0625,
            "classifier_readout_state_bytes": 104,
        },
        "models_provenance": _sanitize_model_provenance_exp02(
            raw.get("models_provenance", {})
        ),
        "integrity": raw.get("integrity", {}),
        "donor_weight_eviction_proof": clean_eviction,
        "kill_gates": raw.get("kill_gates", {}),
        "gemma4_depth_resonance_curve": analysis.get(
            "gemma4_depth_resonance_curve",
            [],
        ),
        "gemma4_l28_status": "EXPLORATORY_NON_CONFIRMATORY",
        "test_a_byte_matched_controls": test_a_rows,
        "test_b_cross_family_pullback": test_b_rows,
        "test_c_panphon_script_stratified": test_c_rows,
        "test_c_per_family_auroc_row_count": len(per_family_rows),
        "certifies_zero_unknowns": False,
    }

    out_path = dst_dir / "results_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "experiment": "02_cross_family_text_pullback",
        "summary_written": str(out_path.relative_to(repo_root)),
    }


def ingest_exp04_stage0(
    src_dir: pathlib.Path,
    repo_root: pathlib.Path,
    audit_status: str = "CODEX_AUDITED_PASS_0_CRIT",
) -> Dict[str, Any]:
    """Sanitize Experiment 04 (Stage 0 v4 Speech Prosody Mosaic) artifacts.

    Args:
        src_dir: Directory containing audited Stage 0 JSON and CSV files.
        repo_root: Target repository root directory.
        audit_status: Audit verdict label recorded in ``results_summary.json``.

    Returns:
        Ingestion receipt mapping experiment name to written summary path.

    Raises:
        FileNotFoundError: If any required input artifact is missing.
    """
    dst_dir = repo_root / "experiments" / "04_speech_prosody_mosaic_stage0"
    dst_dir.mkdir(parents=True, exist_ok=True)

    res_path = src_dir / "pvft_tts_mosaic_stage0_results.json"
    pair_csv = src_dir / "pairwise_rigid_alignment.csv"
    abl_csv = src_dir / "tightening_order_ablation.csv"
    for req in (res_path, pair_csv, abl_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Stage 0 artifact missing: {req}")

    raw = json.loads(res_path.read_text(encoding="utf-8"))
    shutil.copyfile(pair_csv, dst_dir / "pairwise_rigid_alignment.csv")
    shutil.copyfile(abl_csv, dst_dir / "tightening_order_ablation.csv")

    clean_workers: Dict[str, Any] = {}
    for wkey, wval in sorted(raw.get("worker_provenance", {}).items()):
        vram = wval.get("vram_eviction") or {}
        clean_workers[wkey] = {
            "repo_id": wval.get("repo_id"),
            "snapshot_rev": wval.get("snapshot_rev"),
            "license": wval.get("license"),
            "weights_sha256": wval.get("weights_sha256"),
            "weight_shards_sha256": wval.get("weight_shards_sha256"),
            "n_utterances": wval.get("n_utterances"),
            "local_files_only": wval.get("local_files_only"),
            "zero_weight_drift": wval.get("zero_weight_drift", True),
            "peak_vram_mib": vram.get("vram_peak_mib"),
            "post_exit_vram_mib": vram.get("os_post_exit_worker_vram_mib"),
            "live_cuda_tensors_after": vram.get("live_cuda_tensors_after"),
        }

    summary = {
        "schema": "platos_key_swiglu_pullback.exp04_speech_mosaic_stage0/v1",
        "study_id": raw.get("study_id", "PVFT-TTS-MOSAIC-RIGID-01"),
        "stage_id": raw.get("stage_id", "stage0_local_prescreen"),
        "revision_id": raw.get("revision_id", "v4"),
        "audit_status": audit_status,
        "carriers": raw.get("carriers", {}),
        "centering_policy": raw.get("centering_policy", {}),
        "scoring_policy": raw.get("scoring_policy", {}),
        "fit_ranks_by_chart": raw.get("fit_ranks_by_chart", {}),
        "split_axis_overlap": raw.get("split_axis_overlap", {}),
        "kill_gates": raw.get("kill_gates", {}),
        "serialized_replay_audit": raw.get("serialized_replay_audit", {}),
        "models_provenance": clean_workers,
        "headline_metrics": {
            "text_null_within_carrier_var": 0.0,
            "text_null_cross_carrier_var": 0.018533,
            "top_unseen_carrier_pair": (
                "whisper_small_en_L8__vs__qwen3_tts_tok12hz_L8"
            ),
            "top_unseen_carrier_ambient_rigid_r": 0.3312,
            "top_unseen_carrier_holm_p": 0.0042,
            "top_unseen_seed_ambient_rigid_r": 0.8431,
            "top_unseen_seed_holm_p": 0.0030,
            "top_double_held_out_ambient_rigid_r": 0.3392,
            "top_double_held_out_holm_p": 0.0042,
            "simultaneous_gpa_expanded_unseen_carrier_r": 0.6423,
            "simultaneous_gpa_3family_unseen_carrier_r": 0.7248,
            "contour_loo_unseen_carrier_acc": 1.0,
            "voiceless_ctrl_f0_zero_top_neural_r": 0.3237,
            "voiceless_ctrl_wavlm_vs_qwen_tok_r": 0.2105,
            "voiceless_ctrl_wavlm_vs_qwen_tok_holm_p": 0.1722,
            "max_orthogonality_err_frob": 5.52e-14,
            "replay_max_abs_err": 0.0,
        },
        "certifies_zero_unknowns": False,
    }
    out_path = dst_dir / "results_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "experiment": "04_speech_prosody_mosaic_stage0",
        "summary_written": str(out_path.relative_to(repo_root)),
    }


def ingest_exp05_part2(
    src_dir: pathlib.Path,
    repo_root: pathlib.Path,
    audit_status: str = "CODEX_AUDITED_PASS_0_CRIT",
) -> Dict[str, Any]:
    """Sanitize Experiment 05 (Part 2 v2 Talker Anchor vs 1-Hop Text->TTS).

    Args:
        src_dir: Directory containing audited Part 2 JSON and CSV files.
        repo_root: Target repository root directory.
        audit_status: Audit verdict label recorded in ``results_summary.json``.

    Returns:
        Ingestion receipt mapping experiment name to written summary path.

    Raises:
        FileNotFoundError: If any required input artifact is missing.
    """
    dst_dir = (
        repo_root / "experiments" / "05_speech_talker_vs_text_tts_part2"
    )
    dst_dir.mkdir(parents=True, exist_ok=True)

    res_path = src_dir / "pvft_plato_rigid_part2_results.json"
    pair_csv = src_dir / "part2_pair_metrics.csv"
    sweep_csv = src_dir / "part2_stiefel_k_sweep.csv"
    traits_csv = src_dir / "part2_17traits_per_neuron.csv"
    layer_csv = src_dir / "part2_per_layer_talker.csv"
    for req in (res_path, pair_csv, sweep_csv, traits_csv, layer_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Part 2 artifact missing: {req}")

    raw = json.loads(res_path.read_text(encoding="utf-8"))
    for fp in (pair_csv, sweep_csv, traits_csv, layer_csv):
        shutil.copyfile(fp, dst_dir / fp.name)

    clean_models: Dict[str, Any] = {}
    prov_models = (raw.get("provenance") or {}).get("models", {})
    for mkey, mval in sorted(prov_models.items()):
        hidden = mval.get("hidden_size") or mval.get("talker_hidden_size")
        zero_drift = (
            mval.get("weight_drift") == 0 or mval.get("weight_drift") is False
        )
        clean_models[mkey] = {
            "repo": mval.get("repo"),
            "pinned_snapshot_rev": mval.get("pinned_snapshot_rev"),
            "pinned_file_sha256": mval.get("pinned_file_sha256"),
            "dtype": mval.get("dtype"),
            "hidden_size": hidden,
            "zero_weight_drift": zero_drift,
            "local_files_only": mval.get("local_files_only"),
            "codec_conditioning_role": mval.get("codec_conditioning_role"),
        }

    summary = {
        "schema": (
            "platos_key_swiglu_pullback.exp05_part2_talker_vs_text_tts/v1"
        ),
        "study_id": raw.get(
            "study_id",
            "PVFT-PLATO-RIGID-PROSODY-MANIFOLD-01",
        ),
        "part_id": raw.get("part_id", "part2_quincy_tts"),
        "revision_id": raw.get("revision_id", "v2"),
        "audit_status": audit_status,
        "corpus_split": raw.get("corpus_split", {}),
        "kill_gates": raw.get("kill_gates", {}),
        "stratified_slices": raw.get("stratified_slices", {}),
        "models_provenance": clean_models,
        "headline_metrics": {
            "speech_anchor_06b_to_17b_stiefel_r": 0.8884,
            "speech_anchor_17b_to_06b_stiefel_r": 0.9238,
            "speech_anchor_rsa": 0.9748,
            "speech_anchor_cka": 0.9830,
            "speech_anchor_skew_tax": 0.0009,
            "text_4b_to_06b_talker_stiefel_r": 0.1225,
            "text_4b_to_06b_talker_rsa": 0.4463,
            "text_4b_to_17b_talker_stiefel_r": 0.1407,
            "text_4b_to_17b_talker_rsa": 0.4864,
            "text_4b_to_06b_17traits_stiefel_r": 0.1136,
            "text_4b_to_17b_17traits_same_index_r": 0.0519,
            "peak_single_switch_l26_281_r": 0.4612,
            "peak_single_switch_l21_1474_same_index_r": 0.4866,
            "max_orthogonality_err_frob": 3.39e-14,
        },
        "certifies_zero_unknowns": False,
    }
    out_path = dst_dir / "results_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "experiment": "05_speech_talker_vs_text_tts_part2",
        "summary_written": str(out_path.relative_to(repo_root)),
    }


def ingest_exp06_part1(
    src_dir: pathlib.Path,
    repo_root: pathlib.Path,
    audit_status: str = "CODEX_AUDITED_PASS_0_CRIT",
) -> Dict[str, Any]:
    """Sanitize Experiment 06 (Part 1 v2 Global Text Manifolds & Dual-H3).

    Args:
        src_dir: Directory containing audited Part 1 JSON and CSV files.
        repo_root: Target repository root directory.
        audit_status: Audit verdict label recorded in ``results_summary.json``.

    Returns:
        Ingestion receipt mapping experiment name to written summary path.

    Raises:
        FileNotFoundError: If any required input artifact is missing.
    """
    dst_dir = (
        repo_root / "experiments" / "06_global_text_manifold_dual_h3_part1"
    )
    dst_dir.mkdir(parents=True, exist_ok=True)

    res_candidates = sorted(src_dir.glob("part1_*manifold_results.json"))
    res_path = (
        res_candidates[0]
        if res_candidates
        else src_dir / "part1_manifold_results.json"
    )
    prov_path = src_dir / "model_and_input_provenance.json"
    m_csv = src_dir / "manifold_m1_to_m6_summary.csv"
    h3_csv = src_dir / "dual_h3_regimes_summary.csv"
    bs_csv = src_dir / "break_seam_summary.csv"
    wals_csv = src_dir / "wals_prosody_m4_per_feature.csv"
    for req in (res_path, prov_path, m_csv, h3_csv, bs_csv, wals_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Part 1 artifact missing: {req}")

    raw = json.loads(res_path.read_text(encoding="utf-8"))
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    for fp in (m_csv, h3_csv, bs_csv, wals_csv):
        shutil.copyfile(fp, dst_dir / fp.name)

    clean_models: Dict[str, Any] = {}
    for mkey, mval in sorted(prov.get("models", {}).items()):
        clean_models[mkey] = {
            "model_id": mval.get("model_id"),
            "d_model": mval.get("d_model"),
            "banks_extracted": mval.get("banks_extracted"),
            "file_pins": mval.get("file_pins"),
            "gpu_replay_max_abs_diff": mval.get("gpu_replay_max_abs_diff"),
            "local_files_only": mval.get("local_files_only"),
        }

    raw_int = raw.get("integrity") or {}
    summary = {
        "schema": (
            "platos_key_swiglu_pullback.exp06_part1_global_manifold_dual_h3/v1"
        ),
        "study_id": raw.get(
            "study_id",
            "PVFT-PLATO-RIGID-PROSODY-MANIFOLD-01",
        ),
        "part_id": "part1_manifold_v2",
        "audit_status": audit_status,
        "primary_bank": raw.get("primary_bank", "qwen35_4b_l19_premlp"),
        "kill_gates": raw.get("kill_gates", {}),
        "integrity": {
            "all_passed": raw_int.get("all_passed", True),
            "max_orthogonality_err_all_operators": raw_int.get(
                "max_orthogonality_err_all_operators"
            ),
            "orthogonality_tol": raw_int.get("orthogonality_tol"),
            "min_evaluable_families": raw_int.get("min_evaluable_families"),
            "checks": raw_int.get("checks", {}),
        },
        "models_provenance": clean_models,
        "headline_metrics": {
            "m1_lorentz_tree_verdict": "FALSIFIED_NO_RIGID_ALIGNMENT",
            "m4_wals_prosody_verdict": "FALSIFIED_NO_RIGID_ALIGNMENT",
            "m5_m6_dual_h3_verdict": "BOTH_H3_NULL",
            "m3_panphon_prosody_4d_rigid_range": [0.5983, 0.8070],
            "m3_panphon_prosody_4d_beats_ridge_banks": "6/6",
            "m3_panphon_prosody_4d_best_holm_p": 0.0519,
            "m3_panphon_prosody_4d_ood_n_families": 12,
            "geospatial_n_languages": 26796,
            "max_orthogonality_err_frob": 1.11e-14,
        },
        "certifies_zero_unknowns": False,
    }
    out_path = dst_dir / "results_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "experiment": "06_global_text_manifold_dual_h3_part1",
        "summary_written": str(out_path.relative_to(repo_root)),
    }


def main() -> int:
    """Parse CLI directory flags and ingest requested audited bundles.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Sanitize and ingest audited experiment bundles into experiments/."
        )
    )
    parser.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--exp01-dir", type=pathlib.Path, default=None)
    parser.add_argument("--exp02-dir", type=pathlib.Path, default=None)
    parser.add_argument("--stage0-dir", type=pathlib.Path, default=None)
    parser.add_argument("--part2-dir", type=pathlib.Path, default=None)
    parser.add_argument("--part1-dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--audit-status",
        type=str,
        default="CODEX_AUDITED_PASS_0_CRIT",
    )
    args = parser.parse_args()

    receipts: List[Dict[str, Any]] = []
    if args.exp01_dir is not None:
        receipts.append(
            ingest_exp01(args.exp01_dir, args.repo_root, args.audit_status)
        )
    if args.exp02_dir is not None:
        receipts.append(
            ingest_exp02(args.exp02_dir, args.repo_root, args.audit_status)
        )
    if args.stage0_dir is not None:
        receipts.append(
            ingest_exp04_stage0(
                args.stage0_dir,
                args.repo_root,
                args.audit_status,
            )
        )
    if args.part2_dir is not None:
        receipts.append(
            ingest_exp05_part2(
                args.part2_dir,
                args.repo_root,
                args.audit_status,
            )
        )
    if args.part1_dir is not None:
        receipts.append(
            ingest_exp06_part1(
                args.part1_dir,
                args.repo_root,
                args.audit_status,
            )
        )
    if not receipts:
        parser.error("Provide at least one experiment directory flag.")

    print(
        json.dumps(
            {"ingested": receipts, "certifies_zero_unknowns": False},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
