# Experiment 04: Constant-Carrier Zero-Skew Ambient Rigid `O(d)` Speech Prosody Mosaic (`PVFT-TTS-MOSAIC-RIGID-01` Stage 0 v4)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this investigation — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026).

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT` (`Stage 0 v4`)  
**Pre-Registered Gates:** `G_CONSTANT_CARRIER_PURE_PROSODY = SURVIVED` (`3` distinct families on ambient `O(d_max)`); `G_V2_SEAM_ADMISSION = ADMITTED_VERIFIED_SUBGRAPH_GE3`; `G_INTEGRITY = SURVIVED`

## Summary

To eliminate lexical and semantic confounds completely, Stage 0 clamps spoken text to constant nonsense carriers (`eenah`, `baba`, `mama`, PanPhon rank-1 `googoo` in FIT; unseen carrier `zohzoh` and F0-free voiceless `shfsh` in OOD; `144` clips total: `72` FIT, `24` unseen-seed, `18` unseen-carrier FIT-seed, `6` double-held-out, `24` voiceless physics control). All representations use FIT-only centering and peer-independent FIT-centered Frobenius scoring with zero held-out batch centering.

| Evaluation Slice | Top Neural Pair | Ambient Rigid `O(d)` `r` | Ambient Random Max | Holm `p` | Skewed Ridge `r` | Subspace `O(16)` `r` |
|---|---|---:|---:|---:|---:|---:|
| Text 0-bit Null (`Qwen3.5-4B`) | Within-carrier variance | `0.00e+00` | — | — | — | — |
| `SLICE_UNSEEN_CARRIER` (`n=24`) | `Whisper-L8` vs `Qwen3-TTS-Tok-L8` | **`+0.3312`** | `+0.0329` | `0.0042` | `+0.6557` | `+0.7313` |
| `SLICE_UNSEEN_SEED` (`n=24`) | `Whisper-L8` vs `Qwen3-TTS-Tok-L8` | **`+0.8431`** | `+0.0317` | `0.0030` | `+0.9240` | `+0.8928` |
| `SLICE_DOUBLE_HELD_OUT` (`n=6`) | `Whisper-L8` vs `Qwen3-TTS-Tok-L8` | **`+0.3392`** | `+0.0363` | `0.0042` | `+0.6665` | `+0.7282` |
| `SLICE_VOICELESS_CTRL` (`F0=0`, `n=24`) | `Whisper-L8` vs `WavLM-L8` | `+0.3237` | `+0.0353` | `0.0083` | `+0.5878` | `+0.8177` |
| `SLICE_VOICELESS_CTRL` (`F0=0`, seam) | `WavLM-L8` vs `Qwen3-TTS-Tok-L8` | `+0.2105` | `+0.0453` | `0.1722` | `+0.4448` | `+0.4993` |

## Multi-Family Simultaneous-GPA & Voiceless Physics Seam

- **Tightening-Order Ablation (Unseen Carrier):** `Simultaneous_GPA` reached `+0.6423` on the expanded multilayer neural mosaic (`+0.7248` on the 3-family neural mosaic) with `100.0%` (`1.0000`) contour leave-one-out accuracy and order invariance verified to `1.90e-14`.
- **Voiceless `F0=0` Whisper-Physics Seam:** Removing periodic glottal excitation (`shfsh`) drops `WavLM-L8` vs `Qwen3-TTS-Tok-L8` below the `+0.25` ambient gate (`+0.2105`, Holm `p = 0.1722`) while `Whisper-L8` vs `WavLM-L8` retains envelope/formant alignment (`+0.3237`), pinning the exact acoustic boundary where pitch-driven alignment hands off to unvoiced spectral envelope physics.
- **Orthogonality & Replay:** Max orthogonality error `5.52e-14` (`< 1e-6`), lossless NPZ replay error `0.00e+00`, `0.0 MiB` post-exit VRAM across all isolated GPU workers.

## Files

- [results_summary.json](results_summary.json) — sanitized Stage 0 v4 gate verdicts, headline metrics, and pinned upstream model provenance.
- [pairwise_rigid_alignment.csv](pairwise_rigid_alignment.csv) — all `30` slice x pair ambient and subspace alignment rows.
- [tightening_order_ablation.csv](tightening_order_ablation.csv) — `Simultaneous_GPA` vs chain orders across all mosaic sets and slices.

## Epistemic Boundary

Stage 0 tests three cached speech/codec encoder families (`openai/whisper-small.en`, `microsoft/wavlm-base-plus-sv`, `Qwen/Qwen3-TTS-Tokenizer-12Hz`) on Piper VITS DSP-modulated constant carriers with FIT rank `<= 71` inside `768`-D ambient spaces. It does not cover multi-architecture generative TTS synthesis or write-side steering.

- `certifies_zero_unknowns: false`
