# Plato's Flashlight & SwiGLU Pullback: Top-Page Summary

## Executive Summary

### Categories

- **Survived (Speech):** Extending **Vivien Cheng** et al. (Stanford Hazy Research) *Plato's Key*, constant-carrier rigid `O(d)` prosody survives across `Whisper`, `WavLM`, and `Qwen3-TTS-Tok`, `0.6B <-> 1.7B` talkers align rigidly, and `17/17` sparse switches survive SwiGLU pullback (`8.2 KB/neuron`, donor evicted).
- **Falsified:** Dense `L27` speech (`+0.0087`) and text (`+0.0220`) collapse to ridge, `Gemma-4 L24` fails Latin-free recovery (`0.6386`), text manifolds (`M1/M4/M5/M6`) yield `BOTH_H3_NULL`, 1-hop `Text->TTS` stalls (`+0.12/+0.14`), and text write fails `15/15`.

### Facts

- **Speech Mosaic & Anchor:** Text null hit `0.0`, `Whisper` vs `Qwen-Tok` hit `+0.3312` carrier (`p=0.0042`), `+0.8431` seed, `GPA +0.64/+0.72`, `100%` LOO, voiceless `F0=0` seam pinned, and `0.6B <-> 1.7B` hit `+0.8884/+0.9238` (RSA `+0.9748`).
- **Switches & Write-Diag (`12.5 Hz`):** On `417` `areu01or00` neurons (`896` unseen frames), `17/17` switches beat linear baselines (`+0.9159` vs `+0.6007`, Holm `p=4.58e-05`); `61.4 KB` Arm C cut WER to `0.0091` (`4/5` native) yet failed `Whispering` (`3/5` prereg).
- **Falsified Text & 1-Hop:** `M1/M4/M5/M6` failed (`26,796` langs; `M3` near-miss `+0.60..+0.81`, `p=0.0519`, `n=12`), `4B->TTS` failed (`+0.1225/+0.1407`), and `Gemma-4 L24` hit `0.6386` (exploratory `L28` `0.7839`).

### Candidate Universals

- Frozen speech models share rigid `O(d)` prosody and sparse switch inner products, while global text manifolds, 1-hop `Text->TTS`, and dense nonlinear pullbacks falsify.
  - **Kill condition:** Falsified if linear probes land within `+0.05` on switches, speech pairs miss `r >= +0.25` (`p < 0.05`), or writes clear `>= 0.015` nats.

**Backing links:** [README](README.md) | [Status](STATUS.json) | [Architecture](figures/fig_architecture_speech_mosaic_and_pullback.png) | [Showcase](docs/index.html)

## Layer 1: Integrity

### Categories

- **Audited Scope:** Experiments `01`–`06` hold Codex-audited (`0` critical) sanitized data, zero stock weights; paper stays local for review.

### Facts

- **CPU Checks:** Five `300 DPI` figures pass zero PNG text chunks, zero leaks, orth error `<= 5.52e-14`, and `SHA256SUMS.txt`.

**Backing links:** [Exp 01](experiments/01_speech_switch_pullback/README.md) | [Exp 02](experiments/02_cross_family_text_pullback/README.md) | [Exp 03](experiments/03_write_asymmetry/README.md) | [Exp 04](experiments/04_speech_prosody_mosaic_stage0/README.md) | [Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md) | [Exp 06](experiments/06_global_text_manifold_dual_h3_part1/README.md)

## What We Cannot Say

Intermediate checkpoint: Stage 0 tests three cached speech encoders, `Gemma-4 L28` is exploratory, `M3` fails at `alpha=0.05`, and local checks cannot exclude unmodeled confounds.

- `certifies_zero_unknowns: false`
