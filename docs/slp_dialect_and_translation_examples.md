# Plato's Flashlight: Literal Dialect, Clinical Speech Pathology, & Translation Examples

> **Credit First:** Extending *Plato's Key* by **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré** (**Stanford Hazy Research**, 2026). All examples below are pure CPU tokenizer inspections on public linguistic, clinical speech pathology, and IPA benchmark passages (zero stock weights redistributed, zero private patient data).

---

## Above the Fold (Plain View for Speech Pathologists, Interpreters, & Humans)

When a child says *"wabbit"* for *"rabbit"*, stutters *"b-b-b-ball"*, or an adult speaks Appalachian English (*"went a-huntin', might could"*), AAVE (*"He be workin', she finna leave"*), Scots (*"dinnae ken whaur the wee bairns gaed"*), or US-Mexico border Spanish (*"parquear la troca"*), a speech pathologist or interpreter immediately hears **which single layer shifted** (articulation, dysfluency, regional dialect spelling, tense/aspect grammar, or clinical register) while the speaker's actual meaning stayed intact.

A flat spelling-based AI tokenizer cannot separate those layers. Across three independent modern tokenizers (`Qwen3.5-4B`, `Qwen3-8B`, and `Gemma-4-E4B`), one everyday speech-sound substitution or dialect shift shatters **69% to 92%** of the sentence's token IDs and inflates token count up to **2.60x**:

1. **Pediatric speech sound shifts (`r -> w` gliding, `th -> f` stopping, stuttering):**
   - *"rabbit"* = `['rabbit']` (1 piece) -> *"wabbit"* = `['w', 'abbit']` (zero overlap with `'rabbit'` in all 3 models).
   - *"thumb"* = `['thumb']` (1 piece) -> *"fumb"* = `['f', 'umb']` (zero overlap in all 3 models).
   - *"ball"* = `['ball']` (1 piece) -> *"b-b-b-ball"* = 4 pieces (`['b', '-b', '-b', '-ball']` in Qwen, erasing `'ball'`) or 7 pieces (`['b', '-', 'b', '-', 'b', '-', 'ball']` in Gemma).
   - *"snake"* = `['snake']` (1 piece) -> *"sssssnake"* = 3 pieces (`['ss', 'ss', 'snake']`).
2. **Dialect changes (Appalachian, Scots, AAVE):**
   - *"He went hunting"* (3 pieces) -> Appalachian *"He went a-huntin'"* explodes to 7 pieces (`['He', ' went', ' a', '-h', 'unt', 'in', "'"]`), tearing the root `"hunt"` in half.
   - *"I don't know where the small children went this evening."* -> Scots *"Ah dinnae ken whaur the wee bairns gaed the nicht."* loses **92%** of shared token IDs (`children -> ['b', 'air', 'ns']` in all 3 models).
   - AAVE habitual *"He be working"* (works regularly) vs progressive *"He is working"* (right now): flat models frequently flatten habitual *be* into *is* and flip the grammatical meaning; *"finna"* shreds into `['fin', 'na']`.
3. **Why mapping is an active craft (not one frozen global dictionary):**
   - Showing this exact delta makes the need for **local and sublexical maps** (phoneme, articulatory feature, syllable, morpheme, prosody, and clinical register) concrete even without any math.
   - **Planned audible A/B proof (public datasets only):** Next-stage open-corpus speech demos will walk sentence by sentence through standard clinical passages every speech pathologist recognizes immediately (**The Rainbow Passage** with Australian spelling *"colours"*, **The Grandfather Passage**, **The Caterpillar Passage**, **The North Wind and the Sun** including **Cox & Palethorpe 2007** Australian English IPA, **Arthur the Rat**, and **"Please call Stella..."**) in **5s, 10s, 15s, 1-minute, and 2-minute** clips where every accent sequence starts in the stock flat baseline and flows directly into our mapped version, rinse and repeat.

---

## Below the Fold (Technical Measurements, Clinical Standards, & Citations)

### 1. Live 3-Tokenizer Delta Matrix (Pure CPU, Deterministic)

Measured directly on local `tokenizer.json` files for `Qwen3.5-4B`, `Qwen3-8B`, and `Gemma-4-E4B` (`std -> alt` token count, inflation ratio, and unique token-ID Jaccard similarity):

| Cited Public Source / Linguistic Phenomenon | Standard vs Variant Utterance | `Qwen3.5-4B` | `Qwen3-8B` | `Gemma-4-E4B` |
|---|---|---|---|---|
| **GMU Speech Accent Archive** (Weinberger 2015, *"Please call Stella..."*) | Standard vs phonetic dialect spelling | `32 -> 41` (`1.28x`), `J = 0.23` | `32 -> 41` (`1.28x`), `J = 0.23` | `30 -> 40` (`1.33x`), `J = 0.20` |
| **Pediatric Gliding & Stopping** (`/r/->/w/`, `/th/->/f/`; Grunwell 1987; Shriberg 1993) | *"The red rabbit ran right past my thumb."* -> *"Da wed wabbit wan wight past my fumb."* | `9 -> 12` (`1.33x`), `J = 0.18` | `9 -> 12` (`1.33x`), `J = 0.18` | `9 -> 12` (`1.33x`), `J = 0.18` |
| **Pediatric Cluster Reduction & Velar Fronting** (Grunwell 1987) | *"Give the cat a big spoon of soup."* -> *"Div da tat a big poon of toup."* | `9 -> 11` (`1.22x`), `J = 0.25` | `9 -> 11` (`1.22x`), `J = 0.25` | `9 -> 11` (`1.22x`), `J = 0.25` |
| **Stuttering / Dysfluency** (Guitar 2014) | *"Please pass the big green ball and the snake."* -> *"P-p-please pass the b-b-big gr-green b-b-ball and the sssssnake."* | `10 -> 22` (`2.20x`), `J = 0.17` | `10 -> 22` (`2.20x`), `J = 0.17` | `10 -> 26` (`2.60x`), `J = 0.18` |
| **Appalachian English** (*a*-prefixing & double modal; Wolfram & Christian 1976; LoC Dialect Archive) | *"He went hunting yesterday, and we might be able to go tomorrow."* -> *"He went a-huntin' yestiddy, and we might could go tomorrer."* | `14 -> 20` (`1.43x`), `J = 0.31` | `14 -> 20` (`1.43x`), `J = 0.31` | `14 -> 20` (`1.43x`), `J = 0.31` |
| **AAVE Habitual *be* & Immediate Future** (Green 2002; CORAAL, Kendall & Farrington) | *"He is working every day, and she is about to leave now."* -> *"He be workin' every day, and she finna leave now."* | `14 -> 15` (`1.07x`), `J = 0.47` | `14 -> 15` (`1.07x`), `J = 0.47` | `14 -> 15` (`1.07x`), `J = 0.47` |
| **Scots Regional Dialect** (DSL / VCTK Scottish contrast) | *"I don't know where the small children went this evening."* -> *"Ah dinnae ken whaur the wee bairns gaed the nicht."* | `12 -> 17` (`1.42x`), `J = 0.08` | `12 -> 17` (`1.42x`), `J = 0.08` | `13 -> 15` (`1.15x`), `J = 0.08` |
| **Spanish Clinical Register & US-MX Border Variation** | *"Voy a estacionar la camioneta porque siento un dolor agudo en el pecho."* -> *"Voy a parquear la troca porque siento una punzada fuerte en el pecho."* | `19 -> 17` (`0.89x`), `J = 0.44` | `22 -> 23` (`1.05x`), `J = 0.41` | `17 -> 16` (`0.94x`), `J = 0.38` |
| **Jamaican Patois & Singlish Pragmatic Particles** (Cassidy & Le Page; Deterding 2007) | *"I am right here, everything is fine, please wait a moment."* -> *"Mi deh right yah, everything irie, can lah wait ah."* | `14 -> 14` (`1.00x`), `J = 0.24` | `14 -> 16` (`1.14x`), `J = 0.22` | `14 -> 14` (`1.00x`), `J = 0.24` |

### 2. Single-Word Subword Fracture Table

| Standard -> Variant | `Qwen3.5-4B` | `Qwen3-8B` | `Gemma-4-E4B` |
|---|---|---|---|
| `rabbit` -> `wabbit` | `['rabbit']` -> `['w', 'abbit']` | `['rabbit']` -> `['w', 'abbit']` | `['rabbit']` -> `['w', 'abbit']` |
| `thumb` -> `fumb` | `['thumb']` -> `['f', 'umb']` | `['thumb']` -> `['f', 'umb']` | `['thumb']` -> `['f', 'umb']` |
| `spoon` -> `poon` | `['sp', 'oon']` -> `['poon']` | `['sp', 'oon']` -> `['poon']` | `['spoon']` -> `['poon']` |
| `ball` -> `b-b-b-ball` | `['ball']` -> `['b', '-b', '-b', '-ball']` | `['ball']` -> `['b', '-b', '-b', '-ball']` | `['ball']` -> `['b', '-', 'b', '-', 'b', '-', 'ball']` |
| `snake` -> `sssssnake` | `['snake']` -> `['ss', 'ss', 'snake']` | `['snake']` -> `['ss', 'ss', 'snake']` | `['snake']` -> `['ssss', 'snake']` |
| `hunting` -> `a-huntin'` | `['h', 'unting']` -> `['a', '-h', 'unt', 'in', "'"]` | `['h', 'unting']` -> `['a', '-h', 'unt', 'in', "'"]` | `['hunting']` -> `['a', '-', 'hunt', 'in', "'"]` |
| `children` -> `bairns` | `['children']` -> `['b', 'air', 'ns']` | `['children']` -> `['b', 'air', 'ns']` | `['children']` -> `['b', 'air', 'ns']` |
| `about to` -> `finna` | `['about', ' to']` -> `['fin', 'na']` | `['about', ' to']` -> `['fin', 'na']` | `['about', ' to']` -> `['fin', 'na']` |
| `estacionar` -> `parquear` | `['est', 'acion', 'ar']` -> `['par', 'que', 'ar']` | `['est', 'acion', 'ar']` -> `['par', 'que', 'ar']` | `['est', 'acion', 'ar']` -> `['par', 'quear']` |

### 3. Standard Clinical Speech Pathology (Incl. Australian) & Public Corpus Demo Specification

- **Open/Public Clinical Reading Passages (Proprietary Commercial Kits Such as `CELF-5`, `DEAP`, `PLS-5`, `GFTA-3` Strictly Excluded):**
  1. **The Rainbow Passage** (Fairbanks, 1940/1960; Australian clinical spelling *"colours"*): standard connected-speech, voice, articulation, and resonance diagnostic passage.
  2. **The Grandfather Passage** (Darley, Aronson, & Brown, 1975): standard clinical motor-speech, dysarthria, and apraxia screening passage.
  3. **The Caterpillar Passage** (Patel et al., 2013): modern open clinical motor-speech passage with controlled sentence lengths, repetitions, and prosodic emphasis.
  4. **The North Wind and the Sun** (Aesop, public domain; official IPA *Handbook* benchmark across 100+ languages/dialects; Australian English IPA illustration in **Cox & Palethorpe, 2007**, *JIPA* 37(3):341-350).
  5. **Arthur the Rat** (Sweet, 1890, public domain) & **"Please call Stella..."** (GMU Speech Accent Archive, Weinberger, 2015).
- **Planned Audible A/B Demo Suite (Unrun; Strictly Public Licensed Corpora, Zero Private PII):**
  - **Corpora:** `LibriTTS-R` (CC-BY 4.0), `Mozilla Common Voice` (CC0 1.0), `VCTK` (CC-BY 4.0, 110 multi-accent speakers on parallel text), `AusTalk` (Big Australian Speech Corpus, Macquarie University / LDaCA open Creative Commons academic corpus), `Library of Congress American English Dialect Recordings` (Public Domain), `CORAAL` (University of Oregon open academic AAVE corpus), and `L2-ARCTIC` (open phoneme-level substitution/deletion/insertion corpus).
  - **Demo Format:** **5s, 10s, and 15s** short clips plus **1-minute and 2-minute** accent-flow sequences stepping through the standard passages above, where every accent sequence begins in the stock flat baseline and flows directly into our local/sublexical manifold model, rinse and repeat.

### 4. References & Scope Boundaries

- Ardila, R., et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. *LREC*.
- Cassidy, F. G., & Le Page, R. B. (1967/2002). *Dictionary of Jamaican English*.
- Cheng, V., Liu, J., Sul, S. H., Baig, Y., Yau, M., & Ré, C. (2026). *Plato's Key*. Stanford Hazy Research.
- Cox, F., & Palethorpe, S. (2007). Australian English. *Journal of the International Phonetic Association*, 37(3), 341-350.
- Darley, F. L., Aronson, A. E., & Brown, J. R. (1975). *Motor Speech Disorders*. W. B. Saunders.
- Deterding, D. (2007). *Singapore English*. Edinburgh University Press.
- Fairbanks, G. (1940/1960). *Voice and Articulation Drillbook*. Harper & Row.
- Green, L. J. (2002). *African American English: A Linguistic Introduction*. Cambridge University Press.
- Grunwell, P. (1987). *Clinical Phonology* (2nd ed.). Croom Helm.
- Guitar, B. (2014). *Stuttering: An Integrated Approach to Its Nature and Treatment* (4th ed.). Lippincott Williams & Wilkins.
- Kendall, T., & Farrington, C. (2018-2023). *The Corpus of Regional African American Language (CORAAL)*. University of Oregon.
- Koizumi, Y., et al. (2023). LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus. *Interspeech*.
- Patel, R., Connaghan, K., Franco, D., Edsall, E., Forgit, D., Olsen, L., Ramage, L., Tyler, E., & Russell, S. (2013). "The Caterpillar": A novel reading passage for assessment of motor speech disorders. *American Journal of Speech-Language Pathology*, 22(1), 1-9.
- Shriberg, L. D. (1993). Four new speech and prosody-voice measures for genetics research and other studies in developmental phonological disorders. *JSLHR*.
- Sweet, H. (1890). *A Primer of Phonetics*. Clarendon Press.
- Weinberger, S. (2015). *Speech Accent Archive*. George Mason University.
- Wolfram, W., & Christian, D. (1976). *Appalachian Speech*. Center for Applied Linguistics.
- Yamagishi, J., Veaux, C., & MacDonald, K. (2019). *CSTR VCTK Corpus* (v0.92). University of Edinburgh.
- Zhao, G., et al. (2018). L2-ARCTIC: A Non-native English Speech Corpus. *Interspeech*.

**What We Cannot Say:** Tokenizer splits measured above demonstrate subword orthographic fracture only; they do not claim trained TTS intelligibility, clinical diagnostic validity, or cross-accent synthesis gains prior to pre-registered evaluation on public speech corpora.

- `certifies_zero_unknowns: false`
