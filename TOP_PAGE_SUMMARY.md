# Plato's Flashlight & SwiGLU Pullback: Top-Page Summary

## L0

We thank Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré at Stanford Hazy Research for [Plato's Key](https://github.com/HazyResearch/platos-key) and areu01or00 for the catalog.

- At `12.5 Hz` on 417 neurons, SwiGLU beat the best linear median by `0.0132`. The gate required `0.10`. The 17 named speech switches all favored SwiGLU.
- Arm C met `3/5` preregistered write directions. A lower word error rate still left whispering voiced.
- The constant-carrier study measured three speech encoders. Direct one-hop text to speech failed. The adjusted `p = 0.0519` for M3 missed `0.05`.

**Backing links:** [README](README.md) | [Status](STATUS.json) | [Architecture](figures/fig_architecture_speech_mosaic_and_pullback.png) | [Showcase](docs/index.html)

## Layer 1: Integrity

### Categories

- **Audited Scope:** Experiments `01`–`06` hold Codex-audited (`0` critical) sanitized data, no model weights ship here.

### Facts

- **CPU Checks:** Five `300 DPI` figures pass zero PNG text chunks, zero leaks, orth error `<= 5.52e-14`, and `SHA256SUMS.txt`.

**Backing links:** [Exp 01](experiments/01_speech_switch_pullback/README.md) | [Exp 02](experiments/02_cross_family_text_pullback/README.md) | [Exp 03](experiments/03_write_asymmetry/README.md) | [Exp 04](experiments/04_speech_prosody_mosaic_stage0/README.md) | [Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md) | [Exp 06](experiments/06_global_text_manifold_dual_h3_part1/README.md)

## What We Cannot Say

Intermediate checkpoint: Stage 0 tests three cached speech encoders, `Gemma-4 L28` is exploratory, `M3` fails at `alpha=0.05`, and local checks cannot exclude unmodeled confounds.

- `certifies_zero_unknowns: false`
