# SwiGLU pullback and speech prosody

## L0

We thank Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré at Stanford Hazy Research. They coined [Plato's Key](https://github.com/HazyResearch/platos-key) and published the [November 2026 protocol](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). We owe the 417-unit catalog to [areu01or00](https://github.com/areu01or00/qwen-tts-neuron-mapping).

Our largest apparent advantage depended on a weak control. Across all 417 units the gain over the strongest linear median was `0.0132`, short of `0.10`. All 17 named switches favored the gated readout. We could read whispering in the second talker and still fail to make it whisper.


<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

[Listen to the recordings](docs/index.html) · [Check the 417 rows](experiments/01_speech_switch_pullback/per_neuron_417_spearman.csv) · [Compare the controls](https://github.com/Atlas3DSS/platos-toolkit#can-we-read-a-switch-and-write-it-back)

[![Plato's Flashlight: Rigid O(d) Speech Prosody Alignment & Falsified Boundaries (Click to Open Playable 1080p 60fps Video on GitHub Pages)](docs/media/platos_flashlight_typographic_reel.webp)](https://atlas3dss.github.io/platos-key-swiglu-pullback/#reel)

> **Playable 1080p 60fps Series (4 Silent Loops Extending *Plato's Key*):** [Watch all 4 inline on GitHub Pages (`#reel`)](https://atlas3dss.github.io/platos-key-swiglu-pullback/#reel) · Direct MP4s: [Overview (`#ss`)](docs/media/platos_flashlight_typographic_reel.mp4) · [1. Talker Transfer & Write Asymmetry (`#mx`)](docs/media/platos_flashlight_01_extract_map_swap.mp4) · [2. 3-Family Speech Mosaic (`#cx`)](docs/media/platos_flashlight_02_speech_mosaic_chaining.mp4) · [3. Sparse SwiGLU Switch Unlock (`#fig6`)](docs/media/platos_flashlight_03_sparse_switch_unlock.mp4). Visual extensions crediting **Vivien Cheng, Jerry Liu, Morris Yau & Chris Ré** (Stanford Hazy Research, *Plato's Key*).

### Companion Beat-for-Beat Visual Extensions (Auto-Playing Previews; Click Any to Open 1080p 60fps Player)

**1. Speech Talker Transfer & Write Asymmetry** (extends *Plato's Key* Fig. 1 `#mx` · [1080p MP4](docs/media/platos_flashlight_01_extract_map_swap.mp4))
[![Speech Talker Transfer & Write Asymmetry (Click for 1080p 60fps player)](docs/media/platos_flashlight_01_extract_map_swap.webp)](https://atlas3dss.github.io/platos-key-swiglu-pullback/#reel-1)

**2. 3-Family Constant-Carrier Speech Mosaic** (extends *Plato's Key* Fig. 3 `#cx` · [1080p MP4](docs/media/platos_flashlight_02_speech_mosaic_chaining.mp4))
[![3-Family Constant-Carrier Speech Mosaic (Click for 1080p 60fps player)](docs/media/platos_flashlight_02_speech_mosaic_chaining.webp)](https://atlas3dss.github.io/platos-key-swiglu-pullback/#reel-2)

**3. Sparse SwiGLU Switch Pullback & Codec Split** (extends *Plato's Key* Fig. 5 `#fig6` · [1080p MP4](docs/media/platos_flashlight_03_sparse_switch_unlock.mp4))
[![Sparse SwiGLU Switch Pullback & Codec Split (Click for 1080p 60fps player)](docs/media/platos_flashlight_03_sparse_switch_unlock.webp)](https://atlas3dss.github.io/platos-key-swiglu-pullback/#reel-3)

### Plato's Flashlight & Plato's Phonograph Walkthrough Reels (1440x1080 MP4 + GIF)

Interactive zero-CDN lab companion: [Plato's Flashlight Interactive Lab](https://atlas3dss.github.io/platos-phonograph/flashlight/) · Full 8-beat acoustic + ancient-voice walkthrough & Apache-2.0 code: [Atlas3DSS/platos-phonograph](https://github.com/Atlas3DSS/platos-phonograph).

| Beat | Topic | Animated Preview (Click for 1440x1080 MP4) |
|---|---|---|
| **0/7** | Overview: Frozen Speech Geometry to 102 Languages & Exact Failure Seams | [![Beat 0 Overview](docs/media/beat_0_intro.gif)](docs/media/beat_0_intro.mp4) |
| **1/7** | Stage 0 Speech Mosaic: Nonsense `eenah/zohzoh` vs Voiceless `shfsh` (`F0=0`) | [![Beat 1 Speech Mosaic](docs/media/beat_1_nonsense_sphere.gif)](docs/media/beat_1_nonsense_sphere.mp4) |
| **2/7** | Pre-Registered Falsification Wall (Exact `r` Passes vs `F0=0`, `Text->TTS`, & Separate `p_holm` Gate) | [![Beat 2 Falsification Wall](docs/media/beat_2_falsification_wall.gif)](docs/media/beat_2_falsification_wall.mp4) |
| **3/7** | 17/17 Sparse SwiGLU Switches (`8.2 KB`, real `L#` IDs) & Write Asymmetry + 1980s LPC Collar | [![Beat 3 Switches & Write](docs/media/beat_3_switches_write.gif)](docs/media/beat_3_switches_write.mp4) |

---

## Reading and writing

1. [Readout](experiments/01_speech_switch_pullback/README.md). We scored 896 frames from 24 unseen English utterances. `Linear_PreAct` gave median Spearman `r = -0.0064`. Direct Ridge gave `0.8398` at half the storage. The best primary linear control, `TwoLayerNorm`, gave `0.8400` against `0.8532` for SwiGLU. The aggregate nonlinear gate failed. The 17 named traits had a median advantage of `0.3152` over the best linear median.
2. [Intervention](experiments/03_write_asymmetry/README.md). Arm C reduced overall word error rate to `0.0091`. It met three of five preregistered directions. Whispering remained voiced. We invite a test against uniform scaling on the same carriers, following [Gupta & Gupta](https://www.lesswrong.com/posts/xvHHwMxDmXDFxFQab/can-one-hidden-state-make-a-reasoning-model-safer-putting-1).
3. [Outside the fitted anchors](experiments/03_write_asymmetry/boundary_summary.json). The tangent RBF and dual-Gram fits both failed their out-of-distribution conditioning check. Their low error near the fitted examples supplies no evidence of general transfer.

## Engineering Specification & Reproducibility

### Target System & Hardware

- **Local Verification, Figure Generation & Trait Meter (This Repository):**
  - **Hardware:** Standard CPU-only workstation or CI runner (`x86_64` or `arm64`), `>= 512 MB` RAM, zero GPU required (`CUDA_VISIBLE_DEVICES=`), zero internet or CDN access required. Verified locally on `AMD Ryzen 9 5900XT 16-Core` (`62 GiB` RAM, Ubuntu 24.04, Python `3.12.3`).
  - **Operating System:** Linux (tested on Ubuntu 24.04), macOS, or Windows with standard POSIX `sha256sum` (or Python's `hashlib` via `scripts/verify_repo.py`).
  - **Runtime & Packages:** Python `>= 3.10` (verified on Python `3.12.3`), `numpy>=1.26.0,<3.0.0` (tested `2.4.3`), `matplotlib>=3.8.0,<4.0.0` (tested `3.10.8`), and `Pillow>=10.0.0,<13.0.0` (tested `12.1.1`), declared in [pyproject.toml](pyproject.toml) and [requirements.txt](requirements.txt).
  - **Wall-Clock Budget:** Under `15 s` on a single CPU core (`~1.5 s` for `scripts/verify_repo.py` + `8`-test `unittest` suite on Ryzen 9 5900XT) for deterministic `300 DPI` figure rebuilds, full integrity verification, `unittest` execution, and `SHA256SUMS.txt` checking.
- **Upstream Activation Extraction & Audio Synthesis (Audit Provenance & Recorded Compute):**
  - Upstream GPU runs that produced the audited CSV/JSON tables and `24 kHz` WAV clips evaluated frozen `Qwen3-TTS-12Hz-0.6B-Base`, `Qwen3-TTS-12Hz-1.7B-Base`, `Qwen3-TTS-Tokenizer-12Hz`, `Whisper-small.en`, `WavLM-base-plus-sv`, `Qwen3.5-4B`, and `Gemma-4` text models under CUDA inference with donor weights evicted prior to cross-model scoring. No stock model weights are distributed in this repository.
  - **Recorded upstream VRAM & wall-clock measurements (exact values logged in bundled JSONs; unlogged fields marked explicitly rather than estimated):**
    - `Exp 02` ([results_summary.json](experiments/02_cross_family_text_pullback/results_summary.json)): Peak VRAM `161.92 MiB` (embedding baseline), `8,865.82 MiB` (`Qwen3.5-4B`), `15,322.77 MiB` (`gemma-4-E4B-it`), `15,785.04 MiB` (`Qwen3-8B`), with `gpu_null_toggle_replay_max_abs_diff = 0.0`.
    - `Exp 03` ([results_summary.json](experiments/03_write_asymmetry/results_summary.json), [reverse_tok12hz_whisper_split.json](experiments/03_write_asymmetry/reverse_tok12hz_whisper_split.json)): Reverse Tokenizer-12Hz causal split wall-clock `58.436 s` (`0.1108..0.1834 s` per clip encode/decode, `14.69 MiB` VRAM pre-tokenizer); Arm C serialized payload `61,448 B` FP16 (`67,192 B` NPZ, `32,784 B` active Edit400 FP32). Exact GPU SKU and total wall-clock/peak-VRAM for the main 384-WAV synthesis run were not logged in the upstream bundle.
    - `Exp 04` ([results_summary.json](experiments/04_speech_prosody_mosaic_stage0/results_summary.json)): Peak VRAM `408.93 MiB`, `424.06 MiB`, `538.92 MiB`, `8,668.14 MiB` across the four workers (`post_exit_vram_mib = 0.0` verified after every subprocess).
    - `Exp 01` & `Exp 05`: Exact GPU SKU, peak VRAM, and wall-clock runtimes were not logged inside those two upstream summary JSONs (`not_logged_in_upstream_bundle`); `separate_subprocesses_vram_zero = true` and `zero_weight_drift = true` were verified.
  - **Active `<= 4B` Intervention Cap & `>= 27B` Freeze Policy:** Active write diagnostics (`Arm C`, `Qwen3-TTS-1.7B`) remain strictly `<= 4B` and require explicit `Toggle-OFF = 0.0` parity for any active deployment; the historical `Qwen3.5-27B` negative boundary in [experiments/03_write_asymmetry/boundary_summary.json](experiments/03_write_asymmetry/boundary_summary.json) is archived read-only (`0/15`, `405B_NO_GO_READ_ONLY`, zero active writes). See [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for full prior-art attribution.

### Data Provenance & Known Limitations

- **Audited Bundles (`experiments/01` through `06`):** Every shipped CSV and JSON artifact comes from Codex-audited (`0` critical) sanitized runs listed in [STATUS.json](STATUS.json), cross-reconciled row-for-row by [scripts/verify_repo.py](scripts/verify_repo.py) and [tests/test_repo_integrity.py](tests/test_repo_integrity.py).
- **External Attribution & Derived Artifacts:**
  - *Plato's Key* method and baseline framing: **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré** (Stanford Hazy Research, 2026).
  - `417`-neuron speech catalog (`400` broad + `17` named sparse switches): `areu01or00/qwen-tts-neuron-mapping` (2026).
  - Derived rigid orthogonal `Q_ambient` and Simultaneous-GPA consensus keys (zero stock weights, Apache-2.0): `https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys`.
  - Audited showcase audio clips: 11 raw `24 kHz` WAV files (`docs/audio/raw_24khz/`) paired with 11 loudness-matched preview WAVs (`docs/audio/preview_lufs18/`, `-18.4 to -18.0 LUFS`, `<= -3.0 dBTP`, `0` clipped samples) indexed by [docs/audio/audio_manifest.json](docs/audio/audio_manifest.json) and [docs/audio/audio_cards.json](docs/audio/audio_cards.json).
- **Known Limitations (What We Cannot Say):**
  - Stage 0 evaluates three cached speech encoders on DSP-modulated constant carriers (`FIT rank <= 71` in `768`-D space), with an explicit failure at the voiceless `F0 = 0` (`shfsh`) whisper-physics seam (`+0.2105`, `p = 0.1722`).
  - Exp 01 tests one TTS pair (`Qwen3-TTS 0.6B -> 1.7B`) on `24` English CMU Arctic utterances (`896` unseen `12.5 Hz` frames); Part 2's speech anchor shares `0.6B` codec trajectories.
  - Exp 03 Arm C (`61,448 B` FP16 write heads) fixes `Edit400` blowup (`0.0091` overall WER, `4/5` native directions) yet fails the pre-registered `4/5` direction gate (`3/5`) because neural `Whispering` remains `87.5%` voiced without an external LPC collar.
  - `Gemma-4 L28` (`0.7839` AUROC) is strictly exploratory; pre-registered `L24` fails (`0.6386`).
  - `M3_PANPHON_PROSODY_4D` (`p_holm = 0.0519` on `n = 12` OOD families) missed the threshold at `alpha = 0.05`.
  - Local pure-CPU checks verify bundle consistency, numeric reconciliation, PNG metadata hygiene, and SHA-256 parity only; they cannot exclude unmodeled confounds (`certifies_zero_unknowns: false`).

### Step-by-Step How to Install & Reproduce

1. **Clone the repository:**

```bash
git clone https://github.com/Atlas3DSS/platos-key-swiglu-pullback.git
cd platos-key-swiglu-pullback
```

2. **Create a clean Python `>= 3.10` environment and install pure-CPU dependencies:**

```bash
python3 -m venv ../pullback-env
source ../pullback-env/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

3. **Verify SHA-256 integrity across all `96` tracked files:**

```bash
sha256sum --strict -c SHA256SUMS.txt
```

4. **Run the pure-CPU repository verifier and unit test suite (always pass `-B` to prevent `__pycache__` writes):**

```bash
CUDA_VISIBLE_DEVICES= python3 -B scripts/verify_repo.py
CUDA_VISIBLE_DEVICES= python3 -B -W error -m unittest discover -s tests -p "test_*.py" -v
```

5. **Deterministically rebuild all five `300 DPI` zero-metadata figures from local sanitized CSVs:**

```bash
CUDA_VISIBLE_DEVICES= python3 -B scripts/build_figures.py
```

6. **Inspect the `12.5 Hz` trait meter CLI or open the offline zero-CDN audio showcase:**

```bash
CUDA_VISIBLE_DEVICES= python3 -B demos/audio_trait_meter/render_trait_meter.py --cid arctic_a0096
CUDA_VISIBLE_DEVICES= python3 -B demos/audio_trait_meter/render_trait_meter.py --cid arctic_a0096 --out /tmp/meter_arctic_a0096.png
```

To inspect the interactive audio showcase and live `12.5 Hz` trace scrubber offline, open [docs/index.html](docs/index.html) directly in a local browser (or serve `docs/` with `python3 -m http.server`).

---

## Technical Reference

### Executive Summary

#### Categories

- **Surviving Speech Geometry (`Exp 01`, `Exp 04`, `Exp 05`):** Zero-skew ambient rigid `O(d)` prosody alignment survives across three speech/codec families (`Whisper`, `WavLM`, `Qwen3-TTS-Tok`), `0.6B <-> 1.7B` talker residuals align rigidly (`+0.8884/+0.9238`, RSA `+0.9748`), and `17/17` sparse speech switches favored SwiGLU over the three primary linear controls (`+0.9159` vs `+0.6007`, Holm `p = 4.58e-05`).
- **Falsified Boundaries (`Exp 01..03`, `Exp 05`, `Exp 06`):** Dense `L27` speech (`+0.0087`) and dense text (`+0.0220`) showed small gains over linear controls; `Gemma-4 L24` fails strict Latin-free script recovery (`0.6386` AUROC); global text phylogeny/WALS/Dual-`H3` yield `BOTH_H3_NULL`; direct 1-hop `Text -> TTS` stalls at `+0.1225/+0.1407`; and zero-backprop text write fails `15/15` cells.

#### Facts

- **Stage 0 v4 Speech Mosaic (`144` clips, FIT-centered, `0` peer leakage):** `Qwen3.5-4B` within-carrier variance hit exact `0.00e+00`, while `Whisper-L8` vs `Qwen3-TTS-Tok-L8` hit ambient rigid `O(d)` `+0.3312` unseen carrier (`p = 0.0042`), `+0.8431` unseen seed (`p = 0.0030`), `+0.3392` double-OOD (`p = 0.0042`), `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO, max orth err `5.52e-14`, with the voiceless `F0=0` (`shfsh`) seam pinned at `+0.2105` (`p = 0.1722`).
- **Exp 01 v5 Sparse Switches (`896` unseen `12.5 Hz` frames, donor evicted):** the 17 named switches gained `+0.3152` in median correlation over the best linear median (`Whispering L26#1854` `+0.9200` vs `+0.0843`, `Laughing L26#2805` `+0.9275` vs `+0.1096`), whereas `304` dense `L27` units differed by only `+0.0087`.
- **Part 1 v2 & Part 2 v2 Falsifications:** Global text manifolds `M1/M4/M5/M6` failed across `6` banks (`26,796` langs; `M3_PANPHON_PROSODY_4D` near-missed at `p_holm = 0.0519`, `n = 12` OOD families despite Rigid `+0.60..+0.81` beating Ridge `6/6` banks), and 1-hop `Qwen3.5-4B -> TTS 0.6B/1.7B` failed (`+0.1225/+0.1407`, `BOTH_NULL`, isolated switch hints `L26#281 +0.4612`, `L21#1474 +0.4866`).

#### A proposed replication

Hold out a speaker and the carrier together. Can a byte-matched linear probe come within `0.05` of the gated median on the same named traits? Report the dense block separately.

#### Spoken-Language Scope

For spoken languages, this repository verifies rigid `O(d)` voiced-prosody alignment across `Whisper-small.en`, `WavLM-base-plus-sv`, and `Qwen3-TTS-Tokenizer-12Hz` on constant carriers ([Stage 0](experiments/04_speech_prosody_mosaic_stage0/README.md), [HF derived keys](https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys): `eenah`/`zohzoh`, `0.00e+00` text-LLM variance; `Whisper-L8`/`Qwen3-TTS-Tok-L8` `+0.3312` unseen carrier, `p = 0.0042`; `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO), an explicit break at the voiceless `F0 = 0` (`shfsh`) seam (`+0.2105`, `p = 0.1722`), and an order-28 LPC plus `Qwen3-TTS-Tokenizer-12Hz` check ([Exp 03](experiments/03_write_asymmetry/README.md), [Audio Showcase](https://atlas3dss.github.io/platos-key-swiglu-pullback/): `0.0%` voicing, `0.0` WER) that pins the `Whispering` write failure (`87.5%` voiced) to the talker LM voiced prior. Plausibly, this might mean that independently trained speech encoders and talkers share a local coordinate frame for voiced prosodic and paralinguistic acoustics in spoken language, letting orthogonal maps and dual-weight SwiGLU pullbacks (`8,200 B/neuron`, zero donor weights) read or compare contours and sparse switches ([Exp 01](experiments/01_speech_switch_pullback/README.md): `17/17` at `+0.9159` at `12.5 Hz`; [Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md): `0.6B <-> 1.7B` talker residuals `+0.8884/+0.9238`) across frozen speech models without retraining, with follow-on unrun protocols pre-registered in [Atlas3DSS/atlas-maker-preregistration](https://github.com/Atlas3DSS/atlas-maker-preregistration). Because 1-hop `Text -> TTS` ([Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md): `+0.1225/+0.1407`), global text manifolds ([Exp 06](experiments/06_global_text_manifold_dual_h3_part1/README.md): `M1`, `M4`, and Dual-`H3` `M5/M6` across `26,796` languages; `M3_PANPHON_PROSODY_4D` `p_holm = 0.0519`; companion [lorentz-phonology-falsification](https://github.com/Atlas3DSS/lorentz-phonology-falsification)), and uncollared `Whispering` writes all falsify under pre-registered controls, any plausible spoken-language implication stays bounded to local voiced acoustic geometry and does not establish cross-modal convergence, general write steering, or coverage beyond the three cached speech encoders and `24` English utterances measured here.

**Backing links:** [Top-Page Summary (<= 400 words)](TOP_PAGE_SUMMARY.md) | [Audio Showcase (Zero-CDN Pages)](docs/index.html) | [Status JSON](STATUS.json) | [Figure 4](figures/fig4_speech_mosaic_and_manifold_falsifications.png)

### Companion Releases and Drill-Down Index

- **Derived Keys & Links Registry:** Derived square `Q_ambient` rigid orthogonal maps and Simultaneous-GPA consensus bases ship on Hugging Face (`Atlas3D/platos-flashlight-speech-stage0-keys`, Apache-2.0, zero stock weights), and the thin links-only falsification ledger ships in `Atlas3DSS/frm-falsified-maybes`.
- **Pure-CPU Reproducibility & Packaging:** All five `300 DPI` figures rebuild deterministically from local sanitized CSVs with zero PNG text chunks, Apache-2.0 + Axiom-0 / MITNC-1.0 [LICENSE](LICENSE), [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md), packaging manifests ([pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt), [.gitignore](.gitignore)), and [SHA256SUMS.txt](SHA256SUMS.txt) parity across all `96` tracked files (`docs/media/beat_{0..3}_*.{gif,mp4}` included).

**Backing links:** [Exp 01](experiments/01_speech_switch_pullback/README.md) | [Exp 02](experiments/02_cross_family_text_pullback/README.md) | [Exp 03](experiments/03_write_asymmetry/README.md) | [Exp 04](experiments/04_speech_prosody_mosaic_stage0/README.md) | [Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md) | [Exp 06](experiments/06_global_text_manifold_dual_h3_part1/README.md) | [Verify Script](scripts/verify_repo.py)

### Key Quantitative Figures

![Stage 0 Rigid Speech Mosaic vs Part 2 1-Hop Text->TTS & Part 1 Global Text Manifolds](figures/fig4_speech_mosaic_and_manifold_falsifications.png)

![Mechanistic split across dense linear collapse and 17/17 sparse switch neurons](figures/fig1_mechanistic_split.png)

### Companion Links

- **Interactive Audio Showcase (GitHub Pages):** `https://atlas3dss.github.io/platos-key-swiglu-pullback/` ([local zero-CDN entry](docs/index.html))
- **Hugging Face Derived Rigid Keys (Zero Stock Weights, Apache-2.0):** `https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys`
- **Thin Links-Only Falsified-Maybes Registry:** `https://github.com/Atlas3DSS/frm-falsified-maybes`
- **Literal Dialect, Speech Pathology (Incl. Australian/IPA), & Translation Examples (Plain View Above, Live 3-Tokenizer Splits Below):** [docs/slp_dialect_and_translation_examples.md](docs/slp_dialect_and_translation_examples.md)
- **Pure-CPU `12.5 Hz` Trait Meter CLI:** [demos/audio_trait_meter/README.md](demos/audio_trait_meter/README.md)

## What We Cannot Say

Local checks verify bundle consistency, numeric reconciliation, and SHA-256 parity only and cannot exclude unmodeled confounds.

- `certifies_zero_unknowns: false`
