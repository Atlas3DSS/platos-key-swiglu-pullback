# Plato's Key Dual-Weight SwiGLU Pullback & Speech Prosody Flashlight

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

> **Credit First:** First and foremost, we thank **Vivien Cheng** (Stanford Hazy Research), whose public post on X/Twitter announcing *Plato's Key* set this entire investigation in motion, alongside co-authors **Jerry Liu, Morris Yau, and Chris Ré** (Cheng, Liu, Yau, & Ré, 2026) and `areu01or00/qwen-tts-neuron-mapping` (2026) for the `417`-neuron speech catalog.

> **Intermediate Checkpoint (Active Investigation Ongoing):** All shipped experiments hold Codex-audited (`0` critical) sanitized CSV/JSON bundles, reproducible figures, and derived orthogonal maps (**zero stock model weights redistributed**). The full unified intermediate paper draft is held locally for owner review before publication.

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

## Plain-English Overview

Moving a voice-control switch from a small speech model (`0.6B`) into a larger frozen speech model (`1.7B`) without retraining produces four distinct empirical outcomes:

1. **Normal baseline vs. Naive blowup vs. `61.4 KB` Fix vs. Whispering Honest Failure + 1980s LPC Collar (`PVFT-TTS-WRITE-DIAG-01` v2):** Pushing `3.45 MB` (`6.62 MB` active FP32) linear steering maps blindly into frozen `1.7B` blew up `Edit400` duration by `+7.80 s` (`3.45x` RMS, overall WER `0.0345`, max clip WER `0.526`). Replacing them with Arm C's **`61,448 B` (`61.4 KB`) FP16 write heads** (`0 B` donor weights) cut Edit400 WER `12x` to `15x` (overall WER `0.0091` vs unedited `0.0074`, `+0.20 s`, `0.973x` RMS, `4/5` native directions), yet still honestly failed `Whispering` (`87.5%` voiced, failing the `4/5` pre-registered gate at `3/5`). A **1980s order-28 LPC Whisper Collar** hits `0.0%` voicing at `0.0` WER, and passing it through `Qwen3-TTS-Tokenizer-12Hz` alone keeps `0.0%` voicing and `0.0` WER, isolating the failure to the talker LM's voiced prior rather than the vocoder.
2. **The read-side sparse switch fix (`8,200 B/neuron`, vs. write-side `61.4 KB` Arm C above) and where linear collapses:** Dense speech (`L27`) and dense text units act almost linearly, so plain ridge regression already matches gated pullback (`+0.0087` speech, `+0.0220` text). By contrast, all **`17/17` sparse paralinguistic switches** (`Whispering`, `Laughing while talking`, `Natural pauses`, `Someone else joins in`) behave like 1-bit multiplicative gates (`SiLU(g) * u`). Pulling both `w_g` and `w_u` through one linear *Plato's Key* map `R` (`8,200 B/neuron` read-side payload in `Exp 01`, zero donor weights kept; distinct from `Exp 03`'s `61,448 B` write-side `Arm C` heads) recovers `+0.9159` median correlation at exact `12.5 Hz` (`24,000 / 1,920`) where linear probes flatten (`Whispering L26#1854`: `+0.9200` vs `+0.0843`).
3. **Speech-to-speech survives rigidly; global text manifolds and 1-hop `Text -> TTS` falsify:** When words are removed completely (`0.0` text-LLM variance on constant nonsense carriers like `eenah` / `zohzoh`), `Whisper-small.en`, `WavLM-base-plus-sv`, and `Qwen3-TTS-Tokenizer-12Hz` share a **zero-skew rigid `O(d)` prosody orientation** (`+0.3312` unseen carrier `p=0.0042`, `+0.8431` unseen seed, `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO), breaking honestly at the **voiceless `F0 = 0` (`shfsh`) whisper-physics seam**. Meanwhile, direct 1-hop `Text -> TTS` (`+0.1225/+0.1407`), global text phylogeny (`M1`), WALS (`M4`), and Dual-`H3` (`M5/M6`, `26,796` languages) all falsify cleanly.
4. **Hear it yourself (default `45%` browser volume slider, loudness-matched `-18.4 to -18.0 LUFS` / `<= -3.0 dBTP` previews + raw `24 kHz` WAVs):** Open the [Interactive Zero-CDN Audio Showcase & Live 12.5 Hz Trait Meter](docs/index.html) (GitHub Pages: `https://atlas3dss.github.io/platos-key-swiglu-pullback/`; check your own device/headphone volume before listening).

### Opt-In Integration Hooks

All figures, CSV/JSON bundles, orthogonal keys, and pure-CPU verification tools run standalone with zero vendor lock-in:

- **Standalone local verification:** Run `sha256sum --strict -c SHA256SUMS.txt` (`95` tracked files) and inspect CSV/JSON bundles or run the pure-CPU `12.5 Hz` trait meter CLI in [demos/audio_trait_meter/README.md](demos/audio_trait_meter/README.md).
- **Optional local inference (`atlas-ingine`):** Users running local speech or multimodal serving workflows with `Plato's Key` adapters or Verified-Ledger collars can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0 native C++/CUDA server); optional and independent of this repository.
- **Optional omni-modal decision and verification tools (`omni`):** Users building local multimodal audit or custody pipelines can inspect [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966) (omni-modal local decision cartridge and audio/text verifiers) and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet) (stateful hash-based authorization verification suite); standalone and opt-in with zero forced workflow.

![Plato's Flashlight: Surviving Speech-to-Speech Rigid O(d) Mosaic & SwiGLU Pullback vs Falsified Boundaries](figures/fig_architecture_speech_mosaic_and_pullback.png)

---

## Engineering Specification & Reproducibility

### Target System & Hardware

- **Local Verification, Figure Generation & Trait Meter (This Repository):**
  - **Hardware:** Standard CPU-only workstation or CI runner (`x86_64` or `arm64`), `>= 512 MB` RAM, zero GPU required (`CUDA_VISIBLE_DEVICES=`), zero internet or CDN access required.
  - **Operating System:** Linux (tested on Ubuntu 24.04), macOS, or Windows with standard POSIX `sha256sum` (or Python's `hashlib` via `scripts/verify_repo.py`).
  - **Runtime & Packages:** Python `>= 3.10` (verified on Python `3.12.3`), `numpy>=1.26.0,<3.0.0` (tested `2.4.3`), `matplotlib>=3.8.0,<4.0.0` (tested `3.10.8`), and `Pillow>=10.0.0,<13.0.0` (tested `12.1.1`), declared in [pyproject.toml](pyproject.toml) and [requirements.txt](requirements.txt).
  - **Wall-Clock Budget:** Under `15 s` on a single CPU core for deterministic `300 DPI` figure rebuilds, full integrity verification, `unittest` execution, and `SHA256SUMS.txt` checking.
- **Upstream Activation Extraction & Audio Synthesis (Audit Provenance Only):**
  - Upstream GPU runs that produced the audited CSV/JSON tables and `24 kHz` WAV clips evaluated frozen `Qwen3-TTS-12Hz-0.6B-Base`, `Qwen3-TTS-12Hz-1.7B-Base`, `Qwen3-TTS-Tokenizer-12Hz`, `Whisper-small.en`, `WavLM-base-plus-sv`, `Qwen3.5-4B`, and `Gemma-4` text models under CUDA inference with donor weights evicted prior to cross-model scoring. No stock model weights are distributed in this repository.

### Data Provenance & Known Limitations

- **Audited Bundles (`experiments/01` through `06`):** Every shipped CSV and JSON artifact comes from Codex-audited (`0` critical) sanitized runs listed in [STATUS.json](STATUS.json), cross-reconciled row-for-row by [scripts/verify_repo.py](scripts/verify_repo.py) and [tests/test_repo_integrity.py](tests/test_repo_integrity.py).
- **External Attribution & Derived Artifacts:**
  - *Plato's Key* method and baseline framing: **Vivien Cheng, Jerry Liu, Morris Yau, and Chris Ré** (Stanford Hazy Research, 2026).
  - `417`-neuron speech catalog (`400` broad + `17` named sparse switches): `areu01or00/qwen-tts-neuron-mapping` (2026).
  - Derived rigid orthogonal `Q_ambient` and Simultaneous-GPA consensus keys (zero stock weights, Apache-2.0): `https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys`.
  - Audited showcase audio clips: 11 raw `24 kHz` WAV files (`docs/audio/raw_24khz/`) paired with 11 loudness-matched preview WAVs (`docs/audio/preview_lufs18/`, `-18.4 to -18.0 LUFS`, `<= -3.0 dBTP`, `0` clipped samples) indexed by [docs/audio/audio_manifest.json](docs/audio/audio_manifest.json) and [docs/audio/audio_cards.json](docs/audio/audio_cards.json).
- **Known Limitations (What We Cannot Say):**
  - This intermediate checkpoint reflects active investigation rather than a terminal exit; the unified paper draft remains held locally for owner review (`PAPER.md` is intentionally absent).
  - Stage 0 evaluates three cached speech encoders on DSP-modulated constant carriers (`FIT rank <= 71` in `768`-D space), with an explicit failure at the voiceless `F0 = 0` (`shfsh`) whisper-physics seam (`+0.2105`, `p = 0.1722`).
  - Exp 01 tests one TTS pair (`Qwen3-TTS 0.6B -> 1.7B`) on `24` English CMU Arctic utterances (`896` unseen `12.5 Hz` frames); Part 2's speech anchor shares `0.6B` codec trajectories.
  - Exp 03 Arm C (`61,448 B` FP16 write heads) fixes `Edit400` blowup (`0.0091` overall WER, `4/5` native directions) yet fails the pre-registered `4/5` direction gate (`3/5`) because neural `Whispering` remains `87.5%` voiced without an external LPC collar.
  - `Gemma-4 L28` (`0.7839` AUROC) is strictly exploratory; pre-registered `L24` fails (`0.6386`).
  - `M3_PANPHON_PROSODY_4D` (`p_holm = 0.0519` on `n = 12` OOD families) remains falsified at `alpha = 0.05`.
  - Local pure-CPU checks verify bundle consistency, numeric reconciliation, PNG metadata hygiene, and SHA-256 parity only; they cannot exclude unmodeled confounds (`certifies_zero_unknowns: false`).

### Step-by-Step How to Install & Reproduce

1. **Clone the repository:**

```bash
git clone https://github.com/Atlas3DSS/platos-key-swiglu-pullback.git
cd platos-key-swiglu-pullback
```

2. **Create a clean Python `>= 3.10` environment and install pure-CPU dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

3. **Verify SHA-256 integrity across all `95` tracked files:**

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

- **Surviving Speech Geometry (`Exp 01`, `Exp 04`, `Exp 05`):** Zero-skew ambient rigid `O(d)` prosody alignment survives across three speech/codec families (`Whisper`, `WavLM`, `Qwen3-TTS-Tok`), `0.6B <-> 1.7B` talker residuals align rigidly (`+0.8884/+0.9238`, RSA `+0.9748`), and `17/17` sparse speech switches require multiplicative SwiGLU pullback (`+0.9159` vs `+0.6007`, Holm `p = 4.58e-05`).
- **Falsified Boundaries (`Exp 01..03`, `Exp 05`, `Exp 06`):** Dense `L27` speech (`+0.0087`) and dense text (`+0.0220`) collapse to linear ridge; `Gemma-4 L24` fails strict Latin-free script recovery (`0.6386` AUROC); global text phylogeny/WALS/Dual-`H3` yield `BOTH_H3_NULL`; direct 1-hop `Text -> TTS` stalls at `+0.1225/+0.1407`; and zero-backprop text write fails `15/15` cells.

#### Facts

- **Stage 0 v4 Speech Mosaic (`144` clips, FIT-centered, `0` peer leakage):** `Qwen3.5-4B` within-carrier variance hit exact `0.00e+00`, while `Whisper-L8` vs `Qwen3-TTS-Tok-L8` hit ambient rigid `O(d)` `+0.3312` unseen carrier (`p = 0.0042`), `+0.8431` unseen seed (`p = 0.0030`), `+0.3392` double-OOD (`p = 0.0042`), `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO, max orth err `5.52e-14`, with the voiceless `F0=0` (`shfsh`) seam pinned at `+0.2105` (`p = 0.1722`).
- **Exp 01 v5 Sparse Switches (`896` unseen `12.5 Hz` frames, donor evicted):** `17/17` named switches jumped `+0.3152` over best linear (`Whispering L26#1854` `+0.9200` vs `+0.0843`, `Laughing L26#2805` `+0.9275` vs `+0.1096`), whereas `304` dense `L27` units differed by only `+0.0087`.
- **Part 1 v2 & Part 2 v2 Falsifications:** Global text manifolds `M1/M4/M5/M6` failed across `6` banks (`26,796` langs; `M3_PANPHON_PROSODY_4D` near-missed at `p_holm = 0.0519`, `n = 12` OOD families despite Rigid `+0.60..+0.81` beating Ridge `6/6` banks), and 1-hop `Qwen3.5-4B -> TTS 0.6B/1.7B` failed (`+0.1225/+0.1407`, `BOTH_NULL`, isolated switch hints `L26#281 +0.4612`, `L21#1474 +0.4866`).

#### Candidate Universals

- Frozen speech encoders and talkers share zero-skew rigid `O(d)` prosody orientation and sparse multiplicative switch inner products, while global text manifolds, 1-hop `Text -> TTS`, and dense-unit nonlinear pullbacks falsify under pre-registered controls.
  - **Kill condition:** Falsified if byte-matched linear probes match `DualWeight_SwiGLU` within `+0.05` on sparse switches, if unseen-carrier speech pairs drop below ambient rigid `r = +0.25` (Holm `p < 0.05`), or if zero-backprop writes clear `>= 0.015` nats.

#### Spoken-Language Scope

For spoken languages, this repository verifies rigid `O(d)` voiced-prosody alignment across `Whisper-small.en`, `WavLM-base-plus-sv`, and `Qwen3-TTS-Tokenizer-12Hz` on constant carriers ([Stage 0](experiments/04_speech_prosody_mosaic_stage0/README.md), [HF derived keys](https://huggingface.co/Atlas3D/platos-flashlight-speech-stage0-keys): `eenah`/`zohzoh`, `0.00e+00` text-LLM variance; `Whisper-L8`/`Qwen3-TTS-Tok-L8` `+0.3312` unseen carrier, `p = 0.0042`; `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO), an explicit break at the voiceless `F0 = 0` (`shfsh`) seam (`+0.2105`, `p = 0.1722`), and an order-28 LPC plus `Qwen3-TTS-Tokenizer-12Hz` check ([Exp 03](experiments/03_write_asymmetry/README.md), [Audio Showcase](https://atlas3dss.github.io/platos-key-swiglu-pullback/): `0.0%` voicing, `0.0` WER) that pins the `Whispering` write failure (`87.5%` voiced) to the talker LM voiced prior. Plausibly, this might mean that independently trained speech encoders and talkers share a local coordinate frame for voiced prosodic and paralinguistic acoustics in spoken language, letting orthogonal maps and dual-weight SwiGLU pullbacks (`8,200 B/neuron`, zero donor weights) read or compare contours and sparse switches ([Exp 01](experiments/01_speech_switch_pullback/README.md): `17/17` at `+0.9159` at `12.5 Hz`; [Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md): `0.6B <-> 1.7B` talker residuals `+0.8884/+0.9238`) across frozen speech models without retraining, with follow-on unrun protocols pre-registered in [Atlas3DSS/atlas-maker-preregistration](https://github.com/Atlas3DSS/atlas-maker-preregistration). Because 1-hop `Text -> TTS` ([Exp 05](experiments/05_speech_talker_vs_text_tts_part2/README.md): `+0.1225/+0.1407`), global text manifolds ([Exp 06](experiments/06_global_text_manifold_dual_h3_part1/README.md): `M1`, `M4`, and Dual-`H3` `M5/M6` across `26,796` languages; `M3_PANPHON_PROSODY_4D` `p_holm = 0.0519`; companion [lorentz-phonology-falsification](https://github.com/Atlas3DSS/lorentz-phonology-falsification)), and uncollared `Whispering` writes all falsify under pre-registered controls, any plausible spoken-language implication stays bounded to local voiced acoustic geometry and does not establish cross-modal convergence, general write steering, or coverage beyond the three cached speech encoders and `24` English utterances measured here.

**Backing links:** [Top-Page Summary (<= 400 words)](TOP_PAGE_SUMMARY.md) | [Audio Showcase (Zero-CDN Pages)](docs/index.html) | [Status JSON](STATUS.json) | [Figure 4](figures/fig4_speech_mosaic_and_manifold_falsifications.png)

### Companion Releases and Drill-Down Index

- **Derived Keys & Links Registry:** Derived square `Q_ambient` rigid orthogonal maps and Simultaneous-GPA consensus bases ship on Hugging Face (`Atlas3D/platos-flashlight-speech-stage0-keys`, Apache-2.0, zero stock weights), and the thin links-only falsification ledger ships in `Atlas3DSS/frm-falsified-maybes`.
- **Pure-CPU Reproducibility & Packaging:** All five `300 DPI` figures rebuild deterministically from local sanitized CSVs with zero PNG text chunks, Apache-2.0 + Axiom-0 / MITNC-1.0 [LICENSE](LICENSE), packaging manifests ([pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt), [.gitignore](.gitignore)), and [SHA256SUMS.txt](SHA256SUMS.txt) parity across all `95` tracked files (`docs/media/beat_{0..3}_*.{gif,mp4}` included).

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

### Epistemic Boundary

Local checks verify bundle consistency, numeric reconciliation, and SHA-256 parity only and cannot exclude unmodeled confounds.

- `certifies_zero_unknowns: false`
