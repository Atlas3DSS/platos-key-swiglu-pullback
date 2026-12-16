# Experiment 06: Global Text Phylogeny, WALS, and Dual-`H3` Falsification (`PVFT-PLATO-RIGID-PROSODY-MANIFOLD-01` Part 1 v2)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this investigation — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026).

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT` (`Part 1 v2`, `GPT-6.3-Astra PASS 0/3/2`)  
**Pre-Registered Gates:** Base `G_RIGID_MANIFOLD (M1..M4) = FALSIFIED_NO_RIGID_ALIGNMENT`; V2 `G_H3_DUAL_DECOMPOSITION = BOTH_H3_NULL`; `G_INTEGRITY = PASS`

## Summary

Offline zero-skew rigid audit across `6` frozen text-LLM representation banks (`gemma4_e4b` `L20`/`L28`, `qwen35_4b` `L19`, `qwen3_8b` `L21`, pre-MLP and residual taps) against six external linguistic manifolds (`M1` Lorentz phylogenetic tree, `M2` PanPhon segmental 20D, `M3` PanPhon prosody 4D, `M4` WALS prosody typology `12A..17A`, `M5` inductive FIT-only hyperbolic `H^3`, and `M6` Goldberg-`S2` geospatial cells across `26,796` languages; `97` FIT / `97` active OOD families with `0` family and `0` lexeme overlap). Max orthogonality error `1.11e-14`.

| Target Manifold | OOD Families | Primary Bank (`qwen35_4b_l19`) Full RSA | Rigid Stiefel RSA (6-Bank Range) | Skewed Ridge RSA (6-Bank Range) | Best Holm `p` | Gate Verdict |
|---|---:|---:|---:|---:|---:|---|
| `M1_LORENTZ_TREE` | `97` | `+0.0823` | `+0.0194 .. +0.1025` | `-0.0128 .. +0.0443` | `0.0559` | **FALSIFIED (`BOTH_NULL`)** |
| `M2_PANPHON_SEGMENTAL_20D` | `12` | `+0.3746` | `+0.1922 .. +0.6407` | `-0.0295 .. +0.2306` | `0.1079` | **FALSIFIED (`BOTH_NULL`)** |
| `M3_PANPHON_PROSODY_4D` | `12` | `+0.5716` | **`+0.5983 .. +0.8070`** | `+0.2982 .. +0.7356` | **`0.0519`** | **Near-Miss (FALSIFIED at alpha=0.05)** |
| `M4_WALS_PROSODY_TYPOLOGY` | `97` | `-0.0670` | `+0.0023 .. +0.0315` | `+0.0344 .. +0.0799` | `0.8042` | **FALSIFIED (`BOTH_NULL`)** |
| `M5_HYPERBOLIC_H3` | `97` | `+0.1696` | `+0.0968 .. +0.1703` | `+0.0408 .. +0.1528` | `0.9730` | **FALSIFIED (`BOTH_H3_NULL`)** |
| `M6_UBER_H3_GEOSPATIAL` | `97` | `+0.0384` | `+0.1018 .. +0.1271` | `+0.1215 .. +0.1413` | `0.9730` | **FALSIFIED (`BOTH_H3_NULL`)** |

## Honest Findings & Near-Miss Boundary

1. **Global Phylogeny, Typology, and Dual-`H3` Falsify Cleanly:** Across all `6` text banks, `M1` Lorentz trees, `M4` WALS prosody typology, and `M5/M6` Dual-`H3` partial Mantel decompositions (`M5 given M6` `p_holm = 1.0000`, `M6 given M5` `p_holm = 1.0000`) fail both rigid and skewed alignment.
2. **Honest `M3_PANPHON_PROSODY_4D` Near-Miss:** Rigid Stiefel (`+0.5983` to `+0.8070`) outperforms family-CV Skewed Ridge (`+0.2982` to `+0.7356`) on **`6/6`** banks (`Delta_skew = -0.4386` to `-0.0614`), driven by active `['tense', 'long']` WOLD axes, yet misses Holm significance on `n = 12` OOD families (`best p_holm = 0.0519 > 0.05`, `qwen3_8b_l21_premlp`). Under strict pre-registration it stays falsified pending a larger family-disjoint sample.

## Files

- [results_summary.json](results_summary.json) — sanitized Part 1 v2 gate verdicts, integrity checks, and pinned model hashes.
- [manifold_m1_to_m6_summary.csv](manifold_m1_to_m6_summary.csv) — full `k`-sweep across all `6` banks and `M1..M6`.
- [dual_h3_regimes_summary.csv](dual_h3_regimes_summary.csv) — four-regime (`APART`/`TOGETHER`/`PARTIAL`) Dual-`H3` table.
- [break_seam_summary.csv](break_seam_summary.csv) — `Model x Depth x Tap x Manifold x Script x Loanword` seam matrix.
- [wals_prosody_m4_per_feature.csv](wals_prosody_m4_per_feature.csv) — WALS `12A..17A` per-feature AUROC breakdown.

## Epistemic Boundary

Evaluates isolated lexemes and language centroids on frozen text LLMs without TTS audio, sentence context, or native `h3` C bindings (`goldberg_icosahedral_hex_s2_fallback` used for `M6`). Strata with `n_fams < 4` remain diagnostic-only.

- `certifies_zero_unknowns: false`
