# Demo: 12.5 Hz Speech Trait Meter (Read-PASS vs Linear-FAIL)

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research) — whose public post on X/Twitter announcing *Plato's Key* initiated this line of work — alongside Jerry Liu, Morris Yau, and Chris Ré (Cheng et al., 2026) and `areu01or00/qwen-tts-neuron-mapping` (2026).

**Status:** Read-side frame traces are finalized from Codex-audited `PVFT-TTS-DIRECTRIDGE-01` (`v5`, `0` critical findings, `0.0` replay error). Paired audible comparison WAV clips from Codex-audited `PVFT-TTS-WRITE-DIAG-01` v2 (`PASS`, `0 CRIT / 0 MOD / 0 MIN`) and the live browser `12.5 Hz` trait meter are live in [docs/index.html](../../docs/index.html).

## What This Demo Shows

On unseen CMU Arctic utterances processed by frozen `Qwen3-TTS-12Hz-1.7B-Base` (marketing label `12Hz`; exact codec frame rate **`12.5 Hz` = `24,000 / 1,920` = `80 ms/frame`**) with `0.6B-Base` donor weights evicted before evaluation, sparse multiplicative switch neurons fail under linear probes yet track donor ground truth tightly under dual-weight SwiGLU pullback (`8,200 B/neuron`):

- `Whispering` (`L26#1854`): `DualWeight_SwiGLU r = +0.9200` vs `TwoLayerNorm +0.0843`, `DirectRidge +0.0763`, `DualSum -0.5067` across all `896` unseen frames.
- `Laughing while talking` (`L26#2805`): `DualWeight_SwiGLU r = +0.9275` vs `TwoLayerNorm +0.1096`, `DirectRidge +0.1046`, `DualSum -0.4715` across all `896` unseen frames.

## Pure-CPU Usage

Inspect unseen utterance statistics and optionally render a clean single-utterance meter PNG directly from `experiments/01_speech_switch_pullback/per_frame_17traits_predictions.csv`:

```bash
CUDA_VISIBLE_DEVICES= python3 -B demos/audio_trait_meter/render_trait_meter.py --cid arctic_a0096
CUDA_VISIBLE_DEVICES= python3 -B demos/audio_trait_meter/render_trait_meter.py --cid arctic_a0096 --out /tmp/meter_arctic_a0096.png
```

## Audible Comparison Showcase

Loudness-matched preview WAVs (`-18.4 to -18.0 LUFS`, `<= -3.0 dBTP`, `0` clipped samples, default `45%` browser volume slider) plus raw `24 kHz` scientific WAVs and an embedded interactive `12.5 Hz` meter are served zero-CDN from [docs/index.html](../../docs/index.html).

- `certifies_zero_unknowns: false`
