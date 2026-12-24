# Experiment 03: Write-Side Asymmetry & `PVFT-TTS-WRITE-DIAG-01` v2

> We thank Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré at Stanford Hazy Research for [Plato's Key](https://github.com/HazyResearch/platos-key) and [areu01or00](https://github.com/areu01or00/qwen-tts-neuron-mapping) for the speech catalog.

**Audit Status:** `CODEX_AUDITED_PASS_0_CRIT_0_MOD_0_MIN` (Re-Audit #2c `PASS` with `0 CRIT / 0 MOD / 0 MIN`; all three pre-registered arm verdicts, `384/384` WAVs, and `528/528` flat rows independently reproduced, with all audit disclosures applied verbatim in both JSON and CSV.)

## 1. Audited `PVFT-TTS-WRITE-DIAG-01` v2 Results (`Qwen3-TTS 0.6B -> 1.7B`)

All three arms ran with donor `0.6B-Base` evicted before host loading (`4,417,711,616 -> 0 B`, separate OS PIDs, `0 B` original donor weights in eval, `24` paired clips/family, `0` train/eval overlap).

| Arm | Serialized Payload | Active Edit400 FP32 | Prereg Dir | Native Agree | Overall WER | Max Family WER | Max Clip WER | Edit400 Delta (s) | Edit400 RMS Ratio | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Unedited `1.7B` Control | `0 B` | `0 B` | — | — | `0.0074` | — | `0.0400` | `0.00` | `1.00x` | `CONTROL` |
| Native `0.6B` Reference | — | — | `4/5` | `5/5` | `0.0090` | `0.0131` | `0.1200` | `+0.44` | — | `REFERENCE` |
| Arm A (Naive linear pushforward) | `3,453,632 B` | `6,623,936 B` | `2/5` | `1/5` | `0.0345` | `0.1360` | `0.5263` | `+7.80` | `3.45x` | **FAIL** |
| Arm B (Centered/norm-guarded linear) | `3,453,632 B` | `6,623,936 B` | `2/5` | `3/5` | `0.0277` | `0.1107` | `0.4138` | `+7.27` | `3.57x` | **FAIL** |
| **Arm C (`61.4 KB` SwiGLU heads)** | **`61,448 B`** (`67,192 B` NPZ) | **`32,784 B`** (`122,896 B` all) | **`3/5`** | **`4/5`** | **`0.0091`** | **`0.0113`** | **`0.0690`** | **`+0.20`** | **`0.973x`** | **PASS WER / FAIL PREREG DIR** |

### Exact Mechanism: Why Arm C Fixes the Blowup Yet Still Honestly Fails `Whispering`

1. **Eliminates the Naive Blowup (`12x–15x` Lower Edit400 WER):** Replacing `3.45 MB` (`6.62 MB` active FP32) linear residual pushforwards (Arms A/B, which exploded Edit400 duration by `+7.80 s / +7.27 s`, RMS `3.45x / 3.57x`, and max clip WER `0.526 / 0.414`) with **`61,448 B`** FP16 host write heads (`0 B` donor weights) restores clean Edit400 stability (`+0.20 s`, RMS `0.973x`, overall WER `0.0091` vs unedited `0.0074`, passing both WER gates) and matches `4/5` native directions (`Laughing +0.0020`, `Natural pauses -0.0583`, `Someone else +1.8502`, `Edit400 +0.2000 s`).
2. **Honest `Whispering` Failure & 1980s LPC Physics Collar:** Arm C fails `Whispering` (`-0.0042` vs native `+0.0075`), leaving the demo clip **`87.5%` pYIN voiced** (`82.9%` DSP voiced, raw `-33.10 LUFS`, `HNR = +5.27 dB`) and failing the pre-registered `4/5` direction gate (`3/5` prereg). Applying a deterministic **1980s order-28 Burg LPC Whisper Collar** (pure white-noise excitation, `0% F0`) to the unedited baseline produces **`0.0%` pYIN voicing**, `HNR = -4.94 dB`, `dsp_noisy = 0.673`, and **`0.0` WER**.
3. **Reverse Tokenizer-12Hz Causal Split (`no LM loaded`):** Passing that pure `0% F0` LPC whisper through `Qwen/Qwen3-TTS-Tokenizer-12Hz` (`encode -> decode` alone) preserves **`0.0% -> 0.0%` pYIN voicing**, `HNR = -4.64 dB`, `log_mel_corr = 0.9625`, and **`0.0` WER**. The codec vocoder CAN represent intelligible unvoiced whisper; the failure sits inside the talker LM's voiced prior.
4. **Independent Audit Disclosures Applied:** Arm B/C `down_proj` RMS ratios were not directly instrumented (residual observers only; `native_06b` ran no host `1.7B` hooks), so their `down_proj_rms_ratio_raw_*` cells are blank (`""`) in [per_clip_dsp_wer.csv](per_clip_dsp_wer.csv) rather than placeholder `1.0`; Arm A/B active Edit400 FP32 parameters are `6,623,936 B`; Arm A uncentered source `kappa1 = 0.6159` vs Arm B centered deployed output `kappa1 = 0.093038` compare different quantities (Arm A centered output was `0.093019`); and internal Arm A row labels were sanitized to `arm_a_raw_rback_naive` without modifying any numeric value.

## 2. Prior Write-Asymmetry Boundaries

- **Prior Text Write Cartridges (`405B_NO_GO_READ_ONLY`, archived pre-`<=4B`-cap historical read-only negative):** `0/15` cells cleared `>= 0.015` nats on frozen `Qwen3.5-27B` post-`L31` (`H=5120`; corrected from prior typo label `Qwen3.8-27B`; `S4 = -0.0021`, `S5 = -0.0050` vs native `R2-2a = -0.4013` nats; waking leak `3.93e-15..6.16e-14`, `0` regressions). All `>= 27B` models remain strictly frozen with zero active write interventions; active write diagnostics (`Arm C`, `1.7B`) stay `<= 4B` and require explicit `Toggle-OFF = 0.0` verification for any active deployment (the upstream Priority-2 bundle evaluated unedited `1.7B` control separately without logging a dedicated tensor-level `Toggle-OFF` diff).
- **Prior Track-B Speech Write Pilot (`H_P3_WRITE_FAIL`):** `2/5 = 40.0%` direction match (`beta_nudge = 3.0`, `alpha_400 = 6.0`, `n = 6`); `Edit400` `+7.7067 s`, WER `0.0057 -> 0.1437`.
- **`GMT M2` Local Needle Field (`SCOPED_HOME_ONLY_KILLED_GENERAL`):** Beat global ridge on home glide `R1` (`NRMSE 0.0182/0.0207` vs `0.1933`) yet failed rank-starved (`R2`: `0.7487/0.6893` vs `0.3035`), orientation-cut (`R3`), and OOD (`R4`) regimes.

## Files

- [results_summary.json](results_summary.json) — sanitized Priority 2 v2 arm verdicts, parameter accounting, paired deltas, and audit disclosures.
- [per_clip_dsp_wer.csv](per_clip_dsp_wer.csv) — all `528` flat per-clip DSP and WER rows.
- [reverse_tok12hz_whisper_split.json](reverse_tok12hz_whisper_split.json) — reverse `Qwen3-TTS-Tokenizer-12Hz` causal vocoder test.
- [boundary_summary.json](boundary_summary.json) — prior write-asymmetry boundary records.

## Epistemic Boundary

Arm C eliminates the naive duration/WER blowup at `61.4 KB` with zero donor weights, yet still fails the pre-registered `4/5` direction gate (`3/5`) because `Whispering` stays voiced. General zero-backprop write transfer remains falsified.

- `certifies_zero_unknowns: false`
