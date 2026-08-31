# Token counters for NLLB-200 and IndicTrans2

Two TypeScript CLIs. Each takes a sentence and prints the number of tokens, nothing else.

## Install

```bash
npm install @huggingface/transformers @sctg/sentencepiece-js
npm install -D tsx typescript @types/node
```

If `npm install` fails on `onnxruntime-node`'s postinstall (it downloads a native binary), use
`npm install --ignore-scripts`. The tokenizer path never touches ONNX.

Set `"type": "module"` in your `package.json` — both files are ESM.

---

## 1. NLLB — `nllb-count.ts`

```bash
npx tsx nllb-count.ts "UN Chief says there is no military solution in Syria"
npx tsx nllb-count.ts --src-lang hin_Deva "जब मैं छोटा था"
```

Nothing to download by hand. `AutoTokenizer.from_pretrained` pulls `tokenizer.json` (~17 MB) and
`tokenizer_config.json` from `facebook/nllb-200-distilled-600M` on first run and caches them in
`./.cache`.

NLLB wraps the sentencepiece pieces with a source-language code and `</s>`, so the count is always
`pieces + 2`. `--src-lang` changes *which* language token is used but never the count.

## 2. IndicTrans2 — `indictrans2-count.ts`

```bash
npx tsx indictrans2-count.ts eng_Latn hin_Deva "This is a test sentence."
npx tsx indictrans2-count.ts hin_Deva eng_Latn "जब मैं छोटा था।"
```

Download `model.SRC` from the HF repo matching your **source** side — the two directions use
different sentencepiece models:

| Source side | Repo | File | Size |
|---|---|---|---|
| English | `prajdabre/rotary-indictrans2-en-indic-dist-200M` | `model.SRC` | ~760 KB |
| Indic | `prajdabre/rotary-indictrans2-indic-en-dist-200M` | `model.SRC` | ~3.2 MB |

Put them at `./en-indic/model.SRC` and `./indic-en/model.SRC`, or point `IT2_SPM_EN_INDIC` /
`IT2_SPM_INDIC_EN` at them.

`indic-preprocess.ts` and `nonbreaking_prefixes_en.json` must sit next to the CLI. They are a port
of `IndicProcessor.preprocess_batch()`, which IndicTrans2 requires and which materially changes the
count (Moses tokenization inserts spaces around punctuation; Indic text is transliterated to
Devanagari; URLs, emails and numbers become `<ID1>` placeholders).

If you already ran the real Python `IndicProcessor`, pass `--raw` and the tagged string to skip the
port and tokenize the text as-is.

---

## How this was verified

**IndicTrans2 — exact.** AI4Bharat's `setu-translate` repo vendors the real `model.SRC` /
`dict.SRC.json` artifacts, so the JS could be diffed against Python `sentencepiece` directly:

| Check | Result |
|---|---|
| `@sctg/sentencepiece-js` vs Python spm, 30 realistic multilingual sentences | 0 mismatches |
| Same, 3,000 fuzzed random strings | 0 mismatches |
| Same, sweep of 15,364 individual codepoints | 0 mismatches |
| Preprocessing port vs Python `IndicProcessor`, 35 sentences across 12 scripts | 34/35 identical strings |
| **End-to-end token counts, same 35 sentences** | **0 mismatches** |

The one non-identical string is only placeholder *numbering* — Python iterates a `set` when
assigning `<ID1>`/`<ID2>`, so that order is hash-dependent and arbitrary there. The token count is
unaffected.

I also tested `kitoken`, which is easier to install but approximates sentencepiece's `nmt_nfkc`
normalizer with NFKC + a generic NMT pass. It matched on all realistic sentences but diverged on
~200/3000 fuzzed strings and 8 codepoints (NUL, TAB, ZWJ, `U+A7F1`–`A7F4`, `U+FF5E`). ZWJ is real in
Malayalam chillu and Devanagari eyelash-ra, so I went with the WASM build of actual sentencepiece.

**NLLB — verified offline, not against the real vocab.** `huggingface.co` was blocked from my
sandbox, so I built a tokenizer in the exact NLLB format instead — Unigram model, the genuine
`nmt_nfkc` precompiled charsmap, fairseq token layout, language-code special tokens, and the
`TemplateProcessing` post-processor — and ran it through both Python `tokenizers` and
Transformers.js. Transformers.js selected `NllbTokenizer`, found the language codes, and matched the
Python reference on **0/29 realistic sentences mismatched**; `_build_translation_inputs` swapped the
language token without changing the length; `pieces + 2` confirmed. 17/500 fuzzed strings diverged
on Precompiled-normalizer edge cases (ZWJ, tabs, exotic codepoints).

So: the NLLB *code path* is verified, but I could not run it against the real 256k vocab. Sanity-check
one sentence against Python `transformers` before you rely on it.

## Known limitations

- **IndicNLP normalizers are only partially ported.** `indic-preprocess.ts` implements the visarga
  correction but not nukta composition, chandrabindu handling, or the script-specific spelling
  fixes. These rarely change token counts (they didn't on any of the 35 test sentences) but could on
  text with unusual encoding.
- **Urdu** (`urd_Arab`, `kas_Arab`, `snd_Arab`) maps to IndicNLP's `UrduNormalizer`, which needs the
  `urduhack` package. Neither the Python original nor this port handles it without that dependency.
- Both counters diverge from Python on adversarial input containing control characters, ZWJ, or rare
  compatibility codepoints. Normal text is exact.
