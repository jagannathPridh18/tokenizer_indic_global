#!/usr/bin/env -S npx tsx
/**
 * Token counter for facebook/nllb-200-distilled-600M.
 *
 *   npx tsx nllb-count.ts "UN Chief says there is no military solution in Syria"
 *   npx tsx nllb-count.ts --src-lang hin_Deva "जब मैं छोटा था"
 *
 * Prints the number of tokens and nothing else.
 *
 * NLLB wraps the sentencepiece pieces with a source-language code and </s>,
 * so the count is always (pieces + 2). Changing --src-lang changes which
 * language token is used but never the count.
 *
 * The tokenizer files (~17 MB tokenizer.json) are downloaded from the Hub on
 * first run and cached in ./.cache afterwards.
 */
import { AutoTokenizer } from "@huggingface/transformers";

const MODEL_ID = "facebook/nllb-200-distilled-600M";

function encodedLength(encoding: any): number {
  const ids = encoding.input_ids;
  if (Array.isArray(ids)) return ids.length;
  if (ids?.dims) return ids.dims[ids.dims.length - 1];
  return ids.data.length;
}

export async function countTokens(text: string, srcLang?: string): Promise<number> {
  const tokenizer: any = await AutoTokenizer.from_pretrained(MODEL_ID);

  if (srcLang) {
    // Swaps the language token baked into the post-processor template.
    // tgt_lang only sets forced_bos_token_id, which does not affect the input.
    const encoding = tokenizer._build_translation_inputs(
      text,
      {},
      { src_lang: srcLang, tgt_lang: srcLang },
    );
    return encodedLength(encoding);
  }

  return encodedLength(tokenizer(text));
}

async function main() {
  const argv = process.argv.slice(2);
  let srcLang: string | undefined;

  const flag = argv.indexOf("--src-lang");
  if (flag !== -1) {
    srcLang = argv[flag + 1];
    argv.splice(flag, 2);
  }

  const text = argv.join(" ");
  if (!text) {
    console.error('usage: npx tsx nllb-count.ts [--src-lang eng_Latn] "<sentence>"');
    process.exit(1);
  }

  console.log(await countTokens(text, srcLang));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((err) => {
    console.error(err.message ?? err);
    process.exit(1);
  });
}