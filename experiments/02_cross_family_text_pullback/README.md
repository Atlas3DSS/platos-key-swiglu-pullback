# Experiment 02: Cross-Family Text Pullback & Script/Depth Boundaries (`PVFT-SWIGLU-PULLBACK-02-V5`)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this investigation — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026).

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT` (`V5`, `1.11e-16` replay error)  
**Pre-Registered Gates:** `G_BYTE = FALSIFIED`; `G_XFAM = FALSIFIED`; `G_SCRIPT = FALSIFIED_CROSSFAMILY_RECOVERY`; `G_INTEGRITY = SURVIVED`

## Summary

Tests cross-family GLU pullback (`google/gemma-4-E4B-it` GeGLU, `Qwen/Qwen3-8B` SwiGLU, `BAAI/bge-small-en-v1.5` BERT <-> `Qwen/Qwen3.5-4B` SwiGLU) on `800` unseen WOLD lexemes from `10` unseen Glottolog families (`0` family or surface overlap; `633` Latin-bearing, `167` strictly Unicode `Script=Latin`-free: `80` Thai, `79` Cyrillic, `8` CJK). All `14` donor FP16 arrays (`713,031,680 B`) are evicted before OOD evaluation (`0` live arrays, peak RSS `6,908.0 MiB < 9,728.0 MiB`, `0.0` replay diff).

## Exact Measured Results

1. **Dense Text Linear Collapse (`G_BYTE = FALSIFIED`):** `Qwen3.5-4B` `L07 -> L19` Top-`64` `DualWeight_SwiGLU_FP16` (`10,248 B/neuron`) reached `r = +0.7894` vs byte-matched `DualSum` `+0.7674` (`+0.0220 < +0.10`), half-budget `DirectRidge` (`5,124 B/neuron`) `+0.7347`, `TwoLayerNorm` `+0.7337`, `Matched_Random` `+0.0061`, and gate-only `-0.1062`.
2. **Cross-Family Alignment (`G_XFAM = FALSIFIED`):** Pre-registered `Gemma-4 L24 <-> Qwen3.5 L19` Top-`64` cleared `r >= +0.50` in both directions (forward `+0.5048`, reverse `+0.5745`) but missed the `+0.10` nonlinear margin over `DualSum` (`+0.0068` forward, `+0.0181` reverse).
3. **Strict Latin-Free Script Boundary (`G_SCRIPT = FALSIFIED_CROSSFAMILY_RECOVERY`):** On `N = 167` strict non-Latin lexemes (`k = 8`, `80.0625 KiB` + `104 B` readout), native `Qwen3.5 L19` reached `0.7810` macro-AUROC (Thai `0.7572`, Cyrillic `0.8212`, CJK `0.6071`) vs `W_E` `0.6327` and `Random-8` `0.5398`. Pre-registered `Gemma-4 L24` dropped to `0.6386` (`49.3%` recovery above `0.50`, failing `>= 80%`) at `Gemma-4`'s KV-sharing boundary.
4. **Exploratory Depth Rebound (Strictly Non-Confirmatory):** Sweeping `Gemma-4` `L12 -> L16 -> L20 -> L24 -> L28` showed rising recovery through `L20` (`0.7436`), a dip at `L24` (`0.6386`), and an **exploratory** rebound at `L28` (`r = +0.6002`, strict Latin-free AUROC `0.7839`, `101.0%`). Because `L28` was not pre-registered, it does not overturn `G_SCRIPT = FALSIFIED`.

## Files

- [results_summary.json](results_summary.json) — sanitized V5 Test A, Test B, Test C, depth-curve, kill-gate, and provenance tables.
- [per_lexeme_ood_predictions.csv](per_lexeme_ood_predictions.csv) — all `800` unseen OOD lexeme predictions across script strata and models.

## Epistemic Boundary

Isolated WOLD lexemes across `10` unseen Glottolog families do not test sentence-context phonology, causal steering, or `embeddinggemma-2` compatibility (`UNLOADABLE_OFFLINE` under offline `transformers 5.13.0`).

- `certifies_zero_unknowns: false`
