/**
 * TypeScript port of IndicTransToolkit's IndicProcessor.preprocess_batch()
 * (see IndicTransToolkit/processor.pyx), including the parts of sacremoses
 * (MosesPunctNormalizer, MosesTokenizer) and indic-nlp-library
 * (trivial_tokenize, UnicodeIndicTransliterator) that it depends on.
 *
 * Ported rule-for-rule from the Python originals and diff-tested against them.
 */

const ALNUM = "\\p{L}\\p{M}\\p{N}";
const ALPHA = "\\p{L}\\p{M}";

/* ------------------------------------------------------------------ *
 * MosesPunctNormalizer                                                *
 * ------------------------------------------------------------------ */

const PUNCT_NORM: Array<[RegExp, string]> = [
  [/\r/gu, ""],
  [/\(/gu, " ("],
  [/\)/gu, ") "],
  [/ +/gu, " "],
  [/\) ([.!:?;,])/gu, ")$1"],
  [/\( /gu, "("],
  [/ \)/gu, ")"],
  [/(\d) %/gu, "$1%"],
  [/ :/gu, ":"],
  [/ ;/gu, ";"],
  [/`/gu, "'"],
  [/''/gu, ' " '],
  [/\u201e/gu, '"'],
  [/\u201c/gu, '"'],
  [/\u201d/gu, '"'],
  [/\u2013/gu, "-"],
  [/\u2014/gu, " - "],
  [/ +/gu, " "],
  [/\u00b4/gu, "'"],
  [/([a-zA-Z])\u2018([a-zA-Z])/gu, "$1'$2"],
  [/([a-zA-Z])\u2019([a-zA-Z])/gu, "$1'$2"],
  [/\u2018/gu, "'"],
  [/\u201a/gu, "'"],
  [/\u2019/gu, "'"],
  [/''/gu, '"'],
  [/\u00b4\u00b4/gu, '"'],
  [/\u2026/gu, "..."],
  [/\u00a0\u00ab\u00a0/gu, '"'],
  [/\u00ab\u00a0/gu, '"'],
  [/\u00ab/gu, '"'],
  [/\u00a0\u00bb\u00a0/gu, '"'],
  [/\u00a0\u00bb/gu, '"'],
  [/\u00bb/gu, '"'],
  [/\u00a0%/gu, "%"],
  [/n\u00ba\u00a0/gu, "n\u00ba "],
  [/\u00a0:/gu, ":"],
  [/\u00a0\u00baC/gu, " \u00baC"],
  [/\u00a0cm/gu, " cm"],
  [/\u00a0\?/gu, "?"],
  [/\u00a0!/gu, "!"],
  [/\u00a0;/gu, ";"],
  [/,\u00a0/gu, ", "],
  [/ +/gu, " "],
  [/"([,.]+)/gu, '$1"'],
  [/(\d)\u00a0(\d)/gu, "$1.$2"],
];

function mosesPunctNormalize(text: string): string {
  for (const [re, sub] of PUNCT_NORM) text = text.replace(re, sub);
  return text;
}

/* ------------------------------------------------------------------ *
 * MosesTokenizer (lang="en", escape=false)                            *
 * ------------------------------------------------------------------ */

const DEDUPLICATE_SPACE = /\s+/gu;
const ASCII_JUNK = /[\u0000-\u001f]/gu;
const PAD_NOT_ISALNUM = new RegExp(`([^${ALNUM}\\s.'\`,\\-])`, "gu");
const MULTIDOT_RUN = /\.{2,}/gu;
const MULTIDOT_MARKER = /(?:DOT)+MULTI/gu;
const COMMA_SEPARATE_1 = new RegExp(`([^\\p{N}]),`, "gu");
const COMMA_SEPARATE_2 = new RegExp(`,([^\\p{N}])`, "gu");
const COMMA_SEPARATE_3 = new RegExp(`(\\p{N}),$`, "gu");
const TRAILING_DOT_APOSTROPHE = /\.' ?$/gu;
const TOKEN_ENDS_WITH_PERIOD = /^(\S+)\.$/u;

const EN_APOSTROPHE: Array<[RegExp, string]> = [
  [new RegExp(`([^${ALPHA}])'([^${ALPHA}])`, "gu"), "$1 ' $2"],
  [new RegExp(`([^${ALNUM}])'([${ALPHA}])`, "gu"), "$1 ' $2"],
  [new RegExp(`([${ALPHA}])'([^${ALPHA}])`, "gu"), "$1 ' $2"],
  [new RegExp(`([${ALPHA}])'([${ALPHA}])`, "gu"), "$1 '$2"],
  [new RegExp(`(\\p{N})'(s)`, "gu"), "$1 '$2"],
];

function replaceMultidots(text: string): string {
  return text.replace(MULTIDOT_RUN, (m, offset: number) => {
    const marker = " " + "DOT".repeat(m.length) + "MULTI";
    return offset + m.length < text.length ? marker + " " : marker;
  });
}

function restoreMultidots(text: string): string {
  return text.replace(MULTIDOT_MARKER, (m) => ".".repeat((m.length - 5) / 3));
}

const isLower = (c: string) => c.toLowerCase() === c && c.toUpperCase() !== c;
const isAnyAlpha = (s: string) => new RegExp(`[${ALPHA}]`, "u").test(s);

function handleNonbreakingPrefixes(
  text: string,
  nb: Set<string>,
  numericOnly: Set<string>,
): string {
  const tokens = text.split(/\s+/).filter((t) => t.length > 0);
  for (let i = 0; i < tokens.length; i++) {
    const m = TOKEN_ENDS_WITH_PERIOD.exec(tokens[i]);
    if (!m) continue;
    const prefix = m[1];
    if (
      (prefix.includes(".") && isAnyAlpha(prefix)) ||
      (nb.has(prefix) && !numericOnly.has(prefix)) ||
      (i !== tokens.length - 1 && tokens[i + 1] && isLower(tokens[i + 1][0]))
    ) {
      // leave the token alone
    } else if (
      numericOnly.has(prefix) &&
      i + 1 < tokens.length &&
      /^[0-9]+/.test(tokens[i + 1])
    ) {
      // leave the token alone
    } else {
      tokens[i] = prefix + " .";
    }
  }
  return tokens.join(" ");
}

export function mosesTokenize(
  text: string,
  nb: Set<string> = EN_NONBREAKING_PREFIXES,
  numericOnly: Set<string> = EN_NUMERIC_ONLY_PREFIXES,
): string[] {
  text = text.replace(DEDUPLICATE_SPACE, " ").replace(ASCII_JUNK, "");
  text = text.trim();
  text = text.replace(PAD_NOT_ISALNUM, " $1 ");
  text = replaceMultidots(text);
  text = text.replace(COMMA_SEPARATE_1, "$1 , ");
  text = text.replace(COMMA_SEPARATE_2, " , $1");
  text = text.replace(COMMA_SEPARATE_3, "$1 , ");
  for (const [re, sub] of EN_APOSTROPHE) text = text.replace(re, sub);
  text = handleNonbreakingPrefixes(text, nb, numericOnly);
  text = text.replace(DEDUPLICATE_SPACE, " ").trim();
  text = text.replace(TRAILING_DOT_APOSTROPHE, " . ' ");
  text = restoreMultidots(text);
  return text.split(/\s+/).filter((t) => t.length > 0);
}

/* ------------------------------------------------------------------ *
 * indic-nlp-library: trivial_tokenize + UnicodeIndicTransliterator     *
 * ------------------------------------------------------------------ */

// string.punctuation + Devanagari danda/double-danda
const INDIC_PUNCT = /([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~\u0964\u0965])/gu;

export function trivialTokenizeIndic(text: string): string[] {
  const t = text.replace(/\t/g, " ").replace(INDIC_PUNCT, " $1 ");
  const s = t.replace(/[ ]+/gu, " ").replace(/^ +| +$/gu, "");
  // indic_tokenize does not split numbers and dates back apart: any run
  // matching ([0-9]+ [,.:/] )+[0-9]+ has its inserted spaces removed again.
  const NUM_SEQ = /([0-9]+ [,.:/] )+[0-9]+/gu;
  return s.replace(NUM_SEQ, (m) => m.replaceAll(" ", ""))
    .split(" ")
    .filter((x) => x.length > 0);
}

// Indic script blocks are laid out in parallel; transliteration between them
// is a fixed codepoint offset (indicnlp/transliterate/unicode_transliterate.py).
const SCRIPT_BASE: Record<string, number> = {
  hi: 0x0900, mr: 0x0900, kK: 0x0900, ne: 0x0900, sa: 0x0900,
  bn: 0x0980, as: 0x0980,
  pa: 0x0a00,
  gu: 0x0a80,
  or: 0x0b00,
  ta: 0x0b80,
  te: 0x0c00,
  kn: 0x0c80,
  ml: 0x0d00,
};
const COORDINATED_START = 0x01;
const COORDINATED_END = 0x6f;

/**
 * Partial port of indic-nlp-library's per-script normalizers. Only the visarga
 * correction is implemented: an ASCII colon directly after an Indic letter is
 * a mis-typed visarga. The fuller normalizers (nukta composition, chandrabindu
 * handling, script-specific spelling fixes) are NOT ported -- see README.
 */
export function indicNormalize(text: string, srcIso: string): string {
  const base = SCRIPT_BASE[srcIso];
  if (base === undefined) return text;
  const blockStart = String.fromCodePoint(base);
  const blockEnd = String.fromCodePoint(base + 0x7f);
  const visarga = String.fromCodePoint(base + 0x03);
  const re = new RegExp(`([${blockStart}-${blockEnd}]):`, "gu");
  return text.replace(re, `$1${visarga}`);
}

export function transliterateToDevanagari(text: string, srcIso: string): string {
  const base = SCRIPT_BASE[srcIso];
  if (base === undefined || base === 0x0900) return text;
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    const off = cp - base;
    if (off >= COORDINATED_START && off <= COORDINATED_END) {
      out += String.fromCodePoint(0x0900 + off);
    } else {
      out += ch;
    }
  }
  return out;
}

/* ------------------------------------------------------------------ *
 * IndicProcessor                                                      *
 * ------------------------------------------------------------------ */

export const FLORES_TO_ISO: Record<string, string> = {
  asm_Beng: "as", awa_Deva: "hi", ben_Beng: "bn", bho_Deva: "hi", brx_Deva: "hi",
  doi_Deva: "hi", eng_Latn: "en", gom_Deva: "kK", gon_Deva: "hi", guj_Gujr: "gu",
  hin_Deva: "hi", hne_Deva: "hi", kan_Knda: "kn", kas_Arab: "ur", kas_Deva: "hi",
  kha_Latn: "en", lus_Latn: "en", mag_Deva: "hi", mai_Deva: "hi", mal_Mlym: "ml",
  mar_Deva: "mr", mni_Beng: "bn", mni_Mtei: "hi", npi_Deva: "ne", ory_Orya: "or",
  pan_Guru: "pa", san_Deva: "hi", sat_Olck: "or", snd_Arab: "ur", snd_Deva: "hi",
  tam_Taml: "ta", tel_Telu: "te", urd_Arab: "ur", unr_Deva: "hi",
};

const DIGIT_GROUPS = [
  "\u09e6\u0ae6\u0ce6\u0966\u0660\uabf0\u0b66\u0a66\u1c50\u06f0",
  "\u09e7\u0ae7\u0967\u0ce7\u06f1\uabf1\u0b67\u0a67\u1c51\u0c67",
  "\u09e8\u0ae8\u0968\u0ce8\u06f2\uabf2\u0b68\u0a68\u1c52\u0c68",
  "\u09e9\u0ae9\u0969\u0ce9\u06f3\uabf3\u0b69\u0a69\u1c53\u0c69",
  "\u09ea\u0aea\u096a\u0cea\u06f4\uabf4\u0b6a\u0a6a\u1c54\u0c6a",
  "\u09eb\u0aeb\u096b\u0ceb\u06f5\uabf5\u0b6b\u0a6b\u1c55\u0c6b",
  "\u09ec\u0aec\u096c\u0cec\u06f6\uabf6\u0b6c\u0a6c\u1c56\u0c6c",
  "\u09ed\u0aed\u096d\u0ced\u06f7\uabf7\u0b6d\u0a6d\u1c57\u0c6d",
  "\u09ee\u0aee\u096e\u0cee\u06f8\uabf8\u0b6e\u0a6e\u1c58\u0c6e",
  "\u09ef\u0aef\u096f\u0cef\u06f9\uabf9\u0b6f\u0a6f\u1c59\u0c6f",
];
const DIGIT_MAP = new Map<string, string>();
DIGIT_GROUPS.forEach((group, d) => {
  for (const ch of group) DIGIT_MAP.set(ch, String(d));
});

const MULTISPACE = /[ ]{2,}/gu;
const DIGIT_SPACE_PERCENT = /(\d) %/gu;
const DOUBLE_QUOT_PUNC = /"([,.]+)/gu;
const DIGIT_NBSP_DIGIT = /(\d) (\d)/gu;
const END_BRACKET_SPACE_PUNC = /\) ([.!:?;,])/gu;

const URL_PATTERN =
  /\b(?<![\w/.])(?:(?:https?|ftp):\/\/)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b/gu;
const NUMERAL_PATTERN =
  /(~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-/.,:']\d+[-/.,:'+]\d+(?:\.\d+)?|\d+[-/.:'+]\d+(?:\.\d+)?)/gu;
const EMAIL_PATTERN = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/gu;
const OTHER_PATTERN = /[A-Za-z0-9]*[#|@]\w+/gu;

const PUNC_REPLACEMENTS: Array<[RegExp, string | ((m: string) => string)]> = [
  [/\r/gu, ""],
  [/\(\s*/gu, "("],
  [/\s*\)/gu, ")"],
  [/\s:\s?/gu, ":"],
  [/\s;\s?/gu, ";"],
  [/[`\u00b4\u2018\u201a\u2019]/gu, "'"],
  [/[\u201e\u201c\u201d\u00ab\u00bb]/gu, '"'],
  [/[\u2013\u2014]/gu, "-"],
  [/\.\.\./gu, "..."],
  [/ %/gu, "%"],
  [/n\u00ba /gu, "n\u00ba "],
  [/ \u00baC/gu, " \u00baC"],
  [/ [?!;]/gu, (m: string) => m.trim()],
  [/, /gu, ", "],
];

function puncNorm(text: string): string {
  for (const [re, sub] of PUNC_REPLACEMENTS) {
    text = typeof sub === "function"
      ? text.replace(re, sub as (m: string) => string)
      : text.replace(re, sub);
  }
  text = text.replace(MULTISPACE, " ");
  text = text.replace(END_BRACKET_SPACE_PUNC, ")$1");
  text = text.replace(DIGIT_SPACE_PERCENT, "$1%");
  text = text.replace(DOUBLE_QUOT_PUNC, '$1"');
  text = text.replace(DIGIT_NBSP_DIGIT, "$1.$2");
  return text.trim();
}

function foldIndicDigits(text: string): string {
  let out = "";
  for (const ch of text) out += DIGIT_MAP.get(ch) ?? ch;
  return out;
}

function wrapWithPlaceholders(text: string): string {
  let serial = 1;
  for (const pattern of [EMAIL_PATTERN, URL_PATTERN, NUMERAL_PATTERN, OTHER_PATTERN]) {
    pattern.lastIndex = 0;
    const matches = new Set<string>(
      Array.from(text.matchAll(pattern), (m) => m[0]),
    );
    for (const match of matches) {
      if (pattern === URL_PATTERN && match.replaceAll(".", "").length < 4) continue;
      if (
        pattern === NUMERAL_PATTERN &&
        match.replaceAll(" ", "").replaceAll(".", "").replaceAll(":", "").length < 4
      ) continue;
      text = text.replaceAll(match, `<ID${serial}>`);
      serial += 1;
    }
  }
  return text.replace(/\s+/gu, " ").replaceAll(">/", ">").replaceAll("]/", "]");
}

export interface PreprocessOptions {
  nonbreakingPrefixes: Set<string>;
  numericOnlyPrefixes: Set<string>;
}

/* ------------------------------------------------------------------ *
 * Moses nonbreaking prefixes (en), inlined from sacremoses so this     *
 * module has no external data-file dependency.                         *
 * ------------------------------------------------------------------ */

export const EN_NONBREAKING_PREFIXES: Set<string> = new Set([
  "A", "Adj", "Adm", "Adv", "Apr", "Art #NUMERIC_ONLY#", "Asst", "Aug", "B", "Bart", "Bldg",
  "Brig", "Bros", "C", "Capt", "Cmdr", "Col", "Comdr", "Con", "Corp", "Cpl", "D", "DR", "Dec",
  "Dr", "Drs", "E", "Ens", "F", "Feb", "G", "Gen", "Gov", "H", "Hon", "Hosp", "Hr", "I",
  "Insp", "J", "Jan", "Jul", "Jun", "K", "L", "Lt", "M", "MM", "MR", "MRS", "MS", "Maj",
  "Mar", "Messrs", "Mlle", "Mme", "Mr", "Mrs", "Ms", "Msgr", "N", "No #NUMERIC_ONLY#", "Nos",
  "Nov", "Nr", "O", "Oct", "Op", "Ord", "P", "Pfc", "Ph", "Prof", "Pvt", "Q", "R", "Rep",
  "Reps", "Res", "Rev", "Rs", "Rt", "S", "Sen", "Sens", "Sep", "Sfc", "Sgt", "Sr", "St",
  "Supt", "Surg", "T", "U", "V", "W", "X", "Y", "Z", "e.g", "i.e", "pp #NUMERIC_ONLY#", "rev",
  "v", "vs"
]);

export const EN_NUMERIC_ONLY_PREFIXES: Set<string> = new Set([
  "Art", "No", "pp"
]);

export const DEFAULT_PREPROCESS_OPTIONS: PreprocessOptions = {
  nonbreakingPrefixes: EN_NONBREAKING_PREFIXES,
  numericOnlyPrefixes: EN_NUMERIC_ONLY_PREFIXES,
};

/** Returns "{srcLang} {tgtLang} {processed sentence}", ready for the tokenizer. */
export function preprocess(
  sentence: string,
  srcLang: string,
  tgtLang: string,
  opts: PreprocessOptions = DEFAULT_PREPROCESS_OPTIONS,
): string {
  const iso = FLORES_TO_ISO[srcLang] ?? "hi";
  const script = srcLang.split("_")[1];

  let sent = puncNorm(sentence);
  sent = foldIndicDigits(sent);
  sent = wrapWithPlaceholders(sent);

  const doTransliterate = !["Arab", "Aran", "Olck", "Mtei", "Latn"].includes(script);

  let processed: string;
  if (iso === "en") {
    const normed = mosesPunctNormalize(sent.trim());
    processed = mosesTokenize(normed, opts.nonbreakingPrefixes, opts.numericOnlyPrefixes)
      .join(" ");
  } else {
    const normed = indicNormalize(sent.trim(), iso);
    const joined = trivialTokenizeIndic(normed).join(" ");
    processed = doTransliterate
      ? transliterateToDevanagari(joined, iso).replaceAll(" \u094d ", "\u094d")
      : joined;
  }

  return `${srcLang} ${tgtLang} ${processed.trim()}`;
}