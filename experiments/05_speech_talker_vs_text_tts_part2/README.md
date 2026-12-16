# Experiment 05: Speech-to-Speech Talker Anchor vs. Falsified 1-Hop `Text -> TTS` (`PVFT-PLATO-RIGID-PROSODY-MANIFOLD-01` Part 2 v2)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this investigation — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026) and `areu01or00/qwen-tts-neuron-mapping` (2026).

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT` (`Part 2 v2`)  
**Pre-Registered Gates:** `G_TEXT_TO_TTS_PROSODY = FALSIFIED_ORTHOGONAL_SPEECH_SUBSPACE`; Speech Anchor `SURVIVED_SPEECH_TO_SPEECH_STIEFEL_ANCHOR`; `G_INTEGRITY = SURVIVED`

## Summary

Tests whether frozen text LLM residual streams (`Qwen/Qwen3.5-4B` `L19`) align in a single zero-skew Stiefel hop to frozen `Qwen3-TTS` talker residual streams (`0.6B-Base` and `1.7B-Base`) across `99` FIT (`72` CMU Arctic + `27` WOLD multilingual) and `33` OOD (`24` Arctic + `9` WOLD) utterances with `0` overlap. Full-space `O(d)` invariance uses RSA/CKA; predictive maps are rank-bounded Stiefel projections (`max Frob(Q^T Q - I) = 3.39e-14`).

| Pair | Dims | Full-Space RSA | Stiefel OOD `r` | Ridge OOD `r` | `Delta_skew` | Skew Class | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| `tts06b_talker -> tts17b_talker` | `1024 -> 2048` | **`+0.9748`** | **`+0.8884`** | `+0.8894` | `+0.0009` | `RIGIDLY_EMBEDDED` | **SURVIVED Anchor** |
| `tts17b_talker -> tts06b_talker` | `2048 -> 1024` | **`+0.9748`** | **`+0.9238`** | `+0.9327` | `+0.0089` | `RIGIDLY_EMBEDDED` | **SURVIVED Anchor** |
| `qwen4b_l19 -> tts06b_talker` | `2560 -> 1024` | `+0.4463` | `+0.1225` | `+0.1261` | `+0.0036` | `BOTH_NULL` | **FALSIFIED (< 0.20)** |
| `qwen4b_l19 -> tts17b_talker` | `2560 -> 2048` | `+0.4864` | `+0.1407` | `+0.1464` | `+0.0057` | `BOTH_NULL` | **FALSIFIED (< 0.20)** |
| `qwen4b_l19 -> tts06b_17traits` | `2560 -> 17` | `+0.2105` | `+0.1136` | `+0.1476` | `+0.0340` | `BOTH_NULL` | **FALSIFIED (< 0.20)** |
| `qwen4b_l19 -> tts17b_17traits` | `2560 -> 17` | `+0.3050` | `+0.0519` | `+0.0853` | `+0.0334` | `BOTH_NULL` | **FALSIFIED (< 0.20)** |

## Exact Failure Shape

1. **Speech-to-Speech Survives Rigidly:** `0.6B <-> 1.7B` talker residuals (conditioned on shared `0.6B`-generated codec trajectories) align rigidly (`+0.8884` / `+0.9238`, RSA `+0.9748`) with negligible skew tax (`+0.0009`).
2. **Direct 1-Hop `Text -> TTS` Falsifies:** Despite moderate full-space RSA (`+0.4463` / `+0.4864` driven by coarse cross-corpus Arctic vs WOLD separation; within English Arctic RSA drops to `+0.1916` / `+0.2023`), predictive Stiefel maps stall at `+0.1225` / `+0.1407` and Ridge yields virtually identical failure (`Delta_skew = +0.0036` / `+0.0057`). Only isolated individual switch neurons show weak text-side hints (`L26#281` Laughing `+0.4612` native `0.6B`; `L21#1474` Natural pauses `+0.4866` same-index `1.7B`).

## Files

- [results_summary.json](results_summary.json) — sanitized Part 2 v2 verdicts, stratified slices, and pinned model provenance.
- [part2_pair_metrics.csv](part2_pair_metrics.csv) — canonical pairwise RSA, CKA, Stiefel, Ridge, and skew-tax table.
- [part2_stiefel_k_sweep.csv](part2_stiefel_k_sweep.csv) — multi-start Stiefel subspace sweep (`k = 4, 16, 32, 64`).
- [part2_17traits_per_neuron.csv](part2_17traits_per_neuron.csv) — per-neuron breakdown across all `17` switch neurons.
- [part2_per_layer_talker.csv](part2_per_layer_talker.csv) — per-layer (`L17, L20..L27`) talker alignment metrics.

## Epistemic Boundary

Evaluates utterance-mean residual streams on `132` utterances (`99` FIT / `33` OOD). The `0.6B <-> 1.7B` anchor shares `0.6B` codec conditioning and does not certify cross-family TTS transfer or write-side steering.

- `certifies_zero_unknowns: false`
