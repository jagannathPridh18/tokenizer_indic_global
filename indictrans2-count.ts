#!/usr/bin/env -S npx tsx
/**
 * Token counter for the rotary IndicTrans2 distilled 200M models:
 *   prajdabre/rotary-indictrans2-en-indic-dist-200M   (English source)
 *   prajdabre/rotary-indictrans2-indic-en-dist-200M   (Indic source)
 *
 *   npx tsx indictrans2-count.ts eng_Latn hin_Deva "This is a test sentence."
 *   npx tsx indictrans2-count.ts hin_Deva eng_Latn "जब मैं छोटा था।"
 *   npx tsx indictrans2-count.ts --raw eng_Latn hin_Deva "eng_Latn hin_Deva already tokenised"
 *
 * Prints the number of tokens and nothing else.
 *
 * Pipeline (mirrors IndicProcessor.preprocess_batch + IndicTransTokenizer):
 *   1. preprocess()        -> "{src_lang} {tgt_lang} {normalised sentence}"
 *   2. strip the two language tags
 *   3. sentencepiece-encode the remainder
 *   4. count = 2 (tags) + pieces + 1 (</s>)
 *
 * Download model.SRC from the relevant HF repo first. The two directions use
 * different sentencepiece models, so pick the one matching your source side:
 *   en-indic/model.SRC  ~760 KB  (English vocab)
 *   indic-en/model.SRC  ~3.2 MB  (Indic vocab)
 *
 * Set IT2_SPM_EN_INDIC / IT2_SPM_INDIC_EN, or edit the defaults below.
 */
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";
import { preprocess } from "./indic-preprocess.ts";

const require = createRequire(import.meta.url);
const { SentencePieceProcessor } = require("@sctg/sentencepiece-js");

const HERE = dirname(fileURLToPath(import.meta.url));

const SPM_PATHS = {
  "en-indic": process.env.IT2_SPM_EN_INDIC ?? join(HERE, "en-indic", "model.SRC"),
  "indic-en": process.env.IT2_SPM_INDIC_EN ?? join(HERE, "indic-en", "model.SRC"),
};

const processorCache = new Map<string, any>();

async function getProcessor(direction: keyof typeof SPM_PATHS) {
  let spp = processorCache.get(direction);
  if (!spp) {
    spp = new SentencePieceProcessor();
    await spp.load(SPM_PATHS[direction]);
    processorCache.set(direction, spp);
  }
  return spp;
}

export async function countTokens(
  sentence: string,
  srcLang: string,
  tgtLang: string,
  opts: { alreadyPreprocessed?: boolean } = {},
): Promise<number> {
  const direction = srcLang === "eng_Latn" ? "en-indic" : "indic-en";
  const spp = await getProcessor(direction);

  const tagged = opts.alreadyPreprocessed
    ? sentence
    : preprocess(sentence, srcLang, tgtLang);

  // IndicTransTokenizer._tokenize() peels the first two whitespace-separated
  // fields off as language tags and sentencepiece-encodes only the rest.
  const body = tagged.split(" ").slice(2).join(" ");
  const pieces = spp.encodePieces(body);

  return 2 + pieces.length + 1;
}

async function main() {
  const argv = process.argv.slice(2);
  let alreadyPreprocessed = false;

  const flag = argv.indexOf("--raw");
  if (flag !== -1) {
    alreadyPreprocessed = true;
    argv.splice(flag, 1);
  }

  const [srcLang, tgtLang, ...rest] = argv;
  const sentence = rest.join(" ");
  if (!srcLang || !tgtLang || !sentence) {
    console.error(
      'usage: npx tsx indictrans2-count.ts [--raw] <src_lang> <tgt_lang> "<sentence>"',
    );
    process.exit(1);
  }

  console.log(await countTokens(sentence, srcLang, tgtLang, { alreadyPreprocessed }));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((err) => {
    console.error(err.message ?? err);
    process.exit(1);
  });
}