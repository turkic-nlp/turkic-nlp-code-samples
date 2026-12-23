# TurkicNLP Code Samples

Companion Jupyter notebooks for the paper
**"TurkicNLP: An Open-Source NLP Toolkit for Turkic Languages"**

All notebooks are self-contained and installable with a single `pip` command.

---

## Installation

```bash
pip install -U "turkicnlp>=0.6.2" "torch<2.16"    # all components, speech recognition included
pip install jupyter ipykernel ipywidgets
pip install scikit-learn matplotlib               # notebooks 26–29
```

or `pip install -r requirements.txt` in a copy of this repository.

- **Python 3.11 or later** on Linux, macOS or Windows. The former extras (`turkicnlp[stanza]`, `[nllb]`, `[all]`, `[asr]`)
  are no longer needed, and speech recognition no longer needs a separate environment.
- **PyTorch below 2.16:** version 2.16 (December 2026) cannot load the Stanza models for POS tagging, lemmas, parsing
  and NER.
- Models and data are downloaded on first use into `~/.turkicnlp/models/`. The NLLB-200 (embeddings, translation) and
  speech models take several gigabytes.
- Speech recognition does not work on Macs with Intel processors.

The notebooks are written for **TurkicNLP 0.6.2** and TurkicLex data of 23 December 2026.

---

## Part 1 — Per-language Notebooks (24 notebooks)

One notebook per Turkic language, demonstrating the main processing components
available for that language. Every notebook has a section on the TurkicLex dictionary.

| # | Notebook | ISO | Script(s) | Branch | Components |
|---|----------|-----|-----------|--------|------------|
| 01 | [Turkish](notebooks/01_turkish.ipynb) | `tur` | Latin | Oghuz | tok · morph · pos · lemma · dep · NER · lex · emb · trans |
| 02 | [Kazakh](notebooks/02_kazakh.ipynb) | `kaz` | Cyrillic / Latin | Kipchak | tok · translit · morph · pos · lemma · dep · NER · lex · emb · trans |
| 03 | [Kyrgyz](notebooks/03_kyrgyz.ipynb) | `kir` | Cyrillic | Kipchak | tok · translit · morph · pos · lemma · dep · lex · trans |
| 04 | [Uyghur](notebooks/04_uyghur.ipynb) | `uig` | Arabic / Latin (ULY) | Karluk | tok · translit · morph · pos · lemma · dep · lex · trans |
| 05 | [Uzbek](notebooks/05_uzbek.ipynb) | `uzb` | Latin / Cyrillic | Karluk | tok · translit · morph · pos · lemma · dep · lex · trans |
| 06 | [Azerbaijani](notebooks/06_azerbaijani.ipynb) | `aze` | Latin / Cyrillic | Oghuz | tok · translit · morph · pos · lemma · dep · lex · trans |
| 07 | [Tatar](notebooks/07_tatar.ipynb) | `tat` | Cyrillic / Zamanälif | Kipchak | tok · translit · morph · pos · lemma · dep · lex · trans |
| 08 | [Ottoman Turkish](notebooks/08_ottoman_turkish.ipynb) | `ota` | Arabic / Latin transcription | Historical | tok · translit · pos · lemma · dep · lex |
| 09 | [Bashkir](notebooks/09_bashkir.ipynb) | `bak` | Cyrillic | Kipchak | tok · translit · morph · pos · lemma · dep · lex · trans |
| 10 | [Turkmen](notebooks/10_turkmen.ipynb) | `tuk` | Latin / Cyrillic | Oghuz | tok · translit · morph · pos · lemma · dep · lex · trans |
| 11 | [Crimean Tatar](notebooks/11_crimean_tatar.ipynb) | `crh` | Latin / Cyrillic | Kipchak | tok · translit · morph · lex · trans |
| 12 | [Karakalpak](notebooks/12_karakalpak.ipynb) | `kaa` | Latin / Cyrillic | Kipchak | tok · translit · morph · lex |
| 13 | [Nogai](notebooks/13_nogai.ipynb) | `nog` | Cyrillic | Kipchak | tok · translit · morph · lex |
| 14 | [Kumyk](notebooks/14_kumyk.ipynb) | `kum` | Cyrillic | Kipchak | tok · translit · morph · lex |
| 15 | [Karachay-Balkar](notebooks/15_karachay_balkar.ipynb) | `krc` | Cyrillic | Kipchak | tok · translit · morph · lex |
| 16 | [Sakha (Yakut)](notebooks/16_sakha.ipynb) | `sah` | Cyrillic | Siberian | tok · translit · morph · lex |
| 17 | [Chuvash](notebooks/17_chuvash.ipynb) | `chv` | Cyrillic | Oghur | tok · translit · morph · lex |
| 18 | [Altai](notebooks/18_altai.ipynb) | `alt` | Cyrillic | Siberian | tok · translit · morph · lex |
| 19 | [Tuvan](notebooks/19_tuvan.ipynb) | `tyv` | Cyrillic | Siberian | tok · translit · morph · lex |
| 20 | [Khakas](notebooks/20_khakas.ipynb) | `kjh` | Cyrillic | Siberian | tok · translit · morph · lex |
| 21 | [Gagauz](notebooks/21_gagauz.ipynb) | `gag` | Latin | Oghuz | tok · morph · lex |
| 22 | [Iranian Azerbaijani](notebooks/22_iranian_azerbaijani.ipynb) | `azb` | Arabic | Oghuz | tok · translit · lemma · lex · trans |
| 23 | [Old Turkic](notebooks/23_old_turkish.ipynb) | `otk` | Old Turkic Runic / Latin | Historical | tok · translit · lemma · lex |
| 24 | [Khalaj](notebooks/24_khalaj.ipynb) | `klj` | Latin (transcription) | Arghu | tok · translit · neural morph · lex |

**Key:** tok = tokenise, morph = morphological analysis (Apertium FST),
pos = POS tagging, lemma = lemmatisation, dep = dependency parsing,
NER = named entity recognition, translit = script transliteration,
lex = dictionary look-up in TurkicLex, emb = NLLB-200 sentence embeddings, trans = machine translation (NLLB-200).

NLLB-200 covers 11 of the languages (`tur`, `aze`, `azb`, `tuk`, `kaz`, `kir`, `tat`, `bak`, `crh`, `uzb`, `uig`). For the
others, TurkicNLP can translate with a large language model
([guide](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/llm.md)). Neural tagging of the languages without a
Stanza model is shown in [notebook 30](notebooks/30_multilingual_models.ipynb).

---

## Part 2 — Text Preprocessing & Script Engineering (1 notebook)

Essential preprocessing techniques for handling Turkic text in diverse scripts and formats.

| # | Notebook | Task | Methods |
|---|----------|------|---------|
| 32 | [Script Transliteration Pipeline](notebooks/32_transliteration_pipeline.ipynb) | Cross-script text normalization & bidirectional transliteration | Script detection, Cyrillic ↔ Latin, Arabic ↔ Latin, Common Turkic Alphabet, Unicode normalization, Turkish İ/I handling, homoglyph detection, mixed-script corpus processing |

**Chapter reference:** Chapter 3 (Scripts, Encoding, and Orthographic Engineering)

---

## Part 3 — Lexicon (1 notebook)

| # | Notebook | Task | Methods |
|---|----------|------|---------|
| 34 | [TurkicLex Lexicon](notebooks/34_lexicon.ipynb) | Dictionary look-up for all 24 languages | `Lexicon` look-up of inflected forms, any script, evidence for readings and translations, meanings, cognates, one word in all languages, dictionary lemmatizer, `lexicon` processor (word-by-word glosses), effect on Apertium, vocabulary coverage, layers and licences |

Needs no neural model and no GPU.

**Chapter reference:** Chapter 8 (Lexicons and Dictionary-Based Morphology)

---

## Part 4 — Thematic Notebooks (8 notebooks)

Advanced use cases built on TurkicNLP's neural models and embeddings.

| # | Notebook | Task | Methods |
|---|----------|------|---------|
| 25 | [Monolingual Similarity](notebooks/25_embeddings_monolingual.ipynb) | Semantic similarity within one language | Cosine similarity, nearest-neighbour search, pairwise matrix |
| 26 | [Cross-lingual Similarity](notebooks/26_embeddings_crosslingual.ipynb) | Semantic similarity across Turkic languages | MT-based alignment, 9-language similarity matrix, heatmap, cross-lingual retrieval |
| 27 | [Text Classification](notebooks/27_embeddings_classifier.ipynb) | Sentiment analysis + spam/ham detection | Embeddings as features, logistic regression, inline Turkish datasets |
| 28 | [Multilingual Transfer](notebooks/28_embeddings_multilingual_transfer.ipynb) | Zero-shot cross-lingual classification | Turkish-trained classifier tested on Uzbek/Azerbaijani/Kyrgyz; MT-augmented multilingual training |
| 29 | [Toxicity Detection](notebooks/29_toxicity_detection.ipynb) | Safe/toxic text classification | Token-based keyword matching; embedding-based per-language classifier; unified multilingual model for 8 FLORES-200 Turkic languages |
| 30 | [Multilingual Neural Models](notebooks/30_multilingual_models.ipynb) | Multilingual POS/DepParse/Morph with Glot500 | Shared Glot500 backbone, zero-shot parsing for unseen languages, Stanza vs Glot500 comparison |
| 31 | [Morpheme Tokenizer](notebooks/31_morpheme_tokenizer.ipynb) | Hybrid FST + neural + dictionary morpheme segmentation | Surface morpheme segmentation with labeled boundaries, vowel harmony, cross-language comparison |
| 33 | [Speech Recognition](notebooks/33_speech_recognition.ipynb) | Speech-to-text for 20 Turkic languages (Omnilingual ASR) | `SpeechRecognizer`, model choice (LLM/CTC, 300M–7B), batch transcription, segments, output scripts & transliteration, input types, long audio, `Pipeline.from_audio` (speech → POS/parsing), LID/CTS/morphemes/translation on transcripts |

**Chapter references:** Chapters 5–7 (31), 9 (30), 12 (33), 13–14 (25–29)


---

## Special Setup Requirements

### Toxicity Detection (Notebook 29)

Notebook 29 uses the [FLORES-200 Toxicity-200 word lists](https://github.com/facebookresearch/flores/tree/main/toxicity) published by Meta Research. The word lists for each language are distributed as password-protected ZIP archives.

**Download URL:** `https://tinyurl.com/NLLB200TWL`
**Extraction password:** `tL4nLLb`
**File naming:** `<BCP47-code>_twl.zip`

FLORES-200 Turkic languages covered by notebook 29:

| TurkicNLP ISO | FLORES BCP-47 | Language |
|:---:|:---:|:---|
| tur | tur_Latn | Turkish |
| aze | azj_Latn | Azerbaijani |
| kaz | kaz_Cyrl | Kazakh |
| kir | kir_Cyrl | Kyrgyz |
| tat | tat_Cyrl | Tatar |
| tuk | tuk_Latn | Turkmen |
| uig | uig_Arab | Uyghur |
| uzb | uzn_Latn | Uzbek |

> **Note:** The word lists contain toxic and offensive language. Treat them as sensitive data and do not display their contents in shared or public environments.

---

## Citation

```bibtex
@misc{hakimov2026turkicnlpnlptoolkit,
      title={TurkicNLP: An NLP Toolkit for Turkic Languages}, 
      author={Sherzod Hakimov},
      year={2026},
      eprint={2602.19174},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.19174}, 
}
```

## Links

- **Library:** [https://turkic-nlp.github.io](https://turkic-nlp.github.io)
- **pip:** `pip install turkicnlp`
- **Documentation:** [docs](https://github.com/turkic-nlp/turkicnlp/blob/main/docs/README.md)
- **Lexicon:** [TurkicLex](https://github.com/turkic-nlp/turkic-lex)
- **Paper:** TurkicNLP: An Open-Source NLP Toolkit for Turkic Languages
