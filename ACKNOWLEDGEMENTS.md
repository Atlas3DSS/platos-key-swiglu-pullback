# Acknowledgements

This repository builds directly on upstream open research, open-weight checkpoints, and public linguistic/speech datasets. We credit the original authors first:

- **Stanford Hazy Research — *Plato's Key* (2026):** **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré** coined *Plato's Key* and published the [November 2026 protocol](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) and [reference repository](https://github.com/HazyResearch/platos-key). All cross-model pullback comparisons, visual walkthrough extensions, and falsification boundaries in this repository extend and test their framing.
- **417-Neuron Speech Switch Catalog (2026):** [`areu01or00/qwen-tts-neuron-mapping`](https://github.com/areu01or00/qwen-tts-neuron-mapping) provided the `400` broad + `17` named sparse speech switch neuron catalog evaluated in Experiments 01, 03, and 05.
- **Upstream Open-Weight Models (Frozen; Zero Stock Weights Redistributed Here):**
  - Alibaba Qwen Team: `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `Qwen/Qwen3-TTS-Tokenizer-12Hz`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3-8B` (and archived read-only negative reference `Qwen/Qwen3.5-27B`).
  - OpenAI: `openai/whisper-small.en`.
  - Microsoft: `microsoft/wavlm-base-plus-sv`.
  - Google DeepMind: `google/gemma-4-E4B-it`.
- **Public Speech & Linguistic Datasets / Tools:** CMU Arctic, WOLD (World Loanword Database), Glottolog, WALS, PanPhon, and classical linear predictive coding (Burg order-28 LPC).

## Epistemic Tag

- `certifies_zero_unknowns: false`
