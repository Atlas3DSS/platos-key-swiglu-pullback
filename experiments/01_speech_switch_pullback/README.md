# Experiment 01: Speech SwiGLU Switch-Neuron Pullback (`PVFT-TTS-DIRECTRIDGE-01` v5)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this investigation — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026) and `areu01or00/qwen-tts-neuron-mapping` (2026).

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT` (`v5`, `0.0` replay error)  
**Pre-Registered Gates:** `G_TTS_NONLINEAR = FALSIFIED_COLLAPSES_TO_LINEAR`; `G_INTEGRITY = SURVIVED`

## Summary

This study tests all `417` externally mapped talker MLP neurons from `areu01or00/qwen-tts-neuron-mapping` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base` pulled into frozen `Qwen/Qwen3-TTS-12Hz-1.7B-Base`) against byte-matched and half-budget linear controls on `24` unseen CMU Arctic utterances (`896` codec frames at the exact **`12.5 Hz` = `24,000 / 1,920` = `80 ms/frame`** codec clock; `12Hz` is the model marketing label). Donor weights are evicted from VRAM (`-4,213.0 MiB`, `0` live CUDA tensors) and host RAM before evaluation (`donor_evicted_before_eval: true`, teacher-forcing parity `1.000000`).

| Slice | `N` | `DualWeight_SwiGLU` (`8,200 B`) | `DirectRidge` (`4,100 B`) | `TwoLayerNorm` (`8,200 B`) | `DualSum` (`8,200 B`) | `Linear_PreAct` (`4,100 B`) | `Dual - BestLin` |
|---|---:|---:|---:|---:|---:|---:|---:|
| All mapped neurons | `417` | `+0.8532` | `+0.8398` | `+0.8400` | `+0.8360` | `-0.0064` | `+0.0132` |
| Dense `L27` block | `304` | `+0.8445` | `+0.8358` | `+0.8358` | `+0.8328` | `+0.0016` | `+0.0087` |
| Named acoustic switch traits | `17` | **`+0.9159`** | `+0.6007` | `+0.5910` | `+0.0785` | `-0.1522` | **`+0.3152`** |
| `Whispering` (`L26#1854`) | `1` | **`+0.9200`** | `+0.0763` | `+0.0843` | `-0.5067` | `-0.3683` | **`+0.8358`** |
| `Laughing while talking` (`L26#2805`) | `1` | **`+0.9275`** | `+0.1046` | `+0.1096` | `-0.4715` | `+0.3167` | **`+0.8179`** |

## Mechanism

1. **Why the aggregate gate failed (`+0.0132 < +0.10`):** `304/417` (`72.9%`) mapped units sit in dense `L27` where the SwiGLU gate branch rarely changes sign, so direct linear ridge already captures `+0.8358` rank correlation at half the byte budget.
2. **Why `17/17` named switch traits separate (`Holm p = 4.58e-05`):** Sparse acoustic switches flip sign across `SiLU(x R w_g) * (x R w_u)`. Linear readouts (`DirectRidge`, `TwoLayerNorm`, `DualSum`) flatten the sign-gated product; pulling both `w_g` and `w_u` through the same linear coordinate map `R` preserves the multiplicative switch at `8,200 B/neuron` with zero donor weights retained.

## Files

- [results_summary.json](results_summary.json) — sanitized v5 metrics, bootstrap intervals, Holm-Bonferroni tests, and hygiene checks.
- [per_neuron_417_spearman.csv](per_neuron_417_spearman.csv) — per-neuron unseen Spearman `r` across all decoders.
- [per_frame_17traits_predictions.csv](per_frame_17traits_predictions.csv) — all `15,232` frame-level predictions (`896` frames x `17` named trait neurons).

## Epistemic Boundary

Read-side correlation on `24` unseen English CMU Arctic utterances from one donor-host TTS pair does not establish write-side steering or cross-architecture acoustic transfer.

- `certifies_zero_unknowns: false`
