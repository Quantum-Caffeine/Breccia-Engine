//! GPT-2 style byte-level BPE built from GGUF tokenizer metadata.

use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail};
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior};

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer regex.
const QWEN35_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pre-tokenizer regex (qwen3, qwen3moe, qwen3next).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` (`tekken-num3`): case-aware words and right-aligned digit groups of 3.
const TEKKEN_NUM3_RE: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_CHATGLM4` (GLM-4/5): digits in groups of up to 3.
const GLM4_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 first isolates groups of up to three digits, then applies the model's word split.
const MINICPM5_RE: [&str; 2] = [r"\p{N}{1,3}", r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM` (DeepSeek-V4): three splits applied one after another.
const JOYAI_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_FLINT`: digits in groups of three, CJK runs, then Llama-3-style words.
/// GPT-4o (o200k), used by Inkling 2: case-aware words with an optional contraction, digits in groups of three.
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const FLINT_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON` (KRAFTON Raon-1 mini): CJK runs, space-joined words, 3-digit groups, NFC normalized.
const RAON_RE: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    eos: Vec<u32>,
    /// The BOS id when the GGUF asks for one at the start (`tokenizer.ggml.add_bos_token`).
    bos: Option<u32>,
    /// Control and user-defined tokens (types 3 and 4).
    special: Vec<bool>,
    /// Gemma 4 vocabulary: U+2581 for a space, `<0xXX>` for a byte.
    spm: bool,
    bytes: std::sync::OnceLock<Vec<Vec<u8>>>,
    gbytes: std::sync::OnceLock<std::sync::Arc<Vec<Vec<u8>>>>,
}

/// The BOS id when the GGUF asks for one at the start of a prompt. `default_on` is llama.cpp's default before
/// `tokenizer.ggml.add_bos_token` overrides it (true for `tekken-num3`, false otherwise).
fn add_bos(g: &Gguf, default_on: bool) -> Option<u32> {
    let on = match g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) {
        Some(v) => v == 1,
        None => default_on,
    };
    on.then(|| g.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32)).flatten()
}

/// GPT-2 byte-level BPE writes byte `b` as one printable char: itself for the printable ones, 256 + n for the n-th
/// other byte. This is its inverse.
fn gpt2_byte(c: char) -> Option<u8> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let c = c as u32;
    if printable(c) { return Some(c as u8); }
    (0..256u32).filter(|&b| !printable(b)).nth(c.checked_sub(256)? as usize).map(|b| b as u8)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Tokenizer> {
        let model = g.get("tokenizer.ggml.model")?.as_str().unwrap_or("");
        if model == "gemma4" { return Self::gemma4(g); }
        if model != "gpt2" { bail!("unsupported tokenizer model '{model}'"); }
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or("");
        let res: &[&str] = match pre {
            "qwen35" | "qwen4" => &[QWEN35_RE], "qwen2" => &[QWEN2_RE], "joyai-llm" | "hy_v4" => &JOYAI_RE,
            "tekken-num3" => &[TEKKEN_NUM3_RE],
            "flint" => &FLINT_RE,
            "minicpm5" => &MINICPM5_RE, // tokenizer.ggml.pre, independent of general.architecture = minicpm5_moe
            "glm4" | "glm5" | "chatglm-bpe" => &[GLM4_RE],
            "inkling2" | "gigachat4" => &[GPT4O_RE],
            "raon" => &[RAON_RE],
            _ => bail!("unsupported pre-tokenizer '{pre}'"),
        };
        let strs = |k: &str| -> anyhow::Result<Vec<String>> {
            g.get(k)?.as_arr().with_context(|| format!("{k}: not an array"))?
                .iter().map(|v| v.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect()
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        // llama.cpp `qwen4`: the QWEN35 split, and a piece already in the vocabulary is one token (`ignore_merges`).
        // `tekken-num3` also sets `ignore_merges` (and `clean_spaces=false`, already the ByteLevel default here).
        let ignore_merges = matches!(pre, "qwen4" | "tekken-num3");
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(ignore_merges).build().map_err(|e| anyhow!("{e}"))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        if pre == "raon" {
            inner.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
        }
        let mut pre_tok = Vec::new();
        for re in res {
            let split = Split::new(SplitPattern::Regex((*re).into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| anyhow!("{e}"))?;
            pre_tok.push(PreTokenizerWrapper::Split(split));
        }
        pre_tok.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)));
        inner.with_pre_tokenizer(Some(Sequence::new(pre_tok)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));

        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        if pre == "inkling2" && let Some(id) = inner.token_to_id("<|content_model_end_sampling|>") && !eos.contains(&id) { eos.push(id); }
        // A GigaChat 4 reply ends with the turn separator.
        if pre == "gigachat4" && let Some(id) = inner.token_to_id("<|message_sep|>") && !eos.contains(&id) { eos.push(id); }
        if pre == "flint" {
            // llama.cpp treats these turn markers as end of generation for Flint.
            for t in ["<|user|>", "<|observation|>"] {
                if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
            }
        }
        Ok(Tokenizer { inner, eos, bos: add_bos(g, pre == "tekken-num3"), special, spm: false, bytes: Default::default(), gbytes: Default::default() })
    }

    /// Gemma 4: SPM-style BPE. Spaces become U+2581, merges run over each newline-free run of raw UTF-8, unknown bytes fall back to <0xXX>.
    fn gemma4(g: &Gguf) -> anyhow::Result<Tokenizer> {
        use tokenizers::decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DSeq, DecoderWrapper};
        use tokenizers::normalizers::Replace;
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let merges = g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter()
            .map(|v| v.as_str().and_then(|m| m.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).byte_fallback(true).unk_token("<unk>".into()).build().map_err(|e| anyhow!("{e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_normalizer(Some(Replace::new(" ", "\u{2581}").map_err(|e| anyhow!("{e}"))?));
        let split = Split::new(SplitPattern::Regex("[^\\n]+|[\\n]+".into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        inner.with_pre_tokenizer(Some(split));
        inner.with_decoder(Some(DSeq::new(vec![
            DecoderWrapper::Replace(tokenizers::normalizers::replace::Replace::new("\u{2581}", " ").map_err(|e| anyhow!("{e}"))?),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        for t in ["<turn|>", "<eos>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer { inner, eos, bos: add_bos(g, false), special, spm: true, bytes: Default::default(), gbytes: Default::default() })
    }

    pub fn token_id(&self, t: &str) -> Option<u32> { self.inner.token_to_id(t) }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.inner.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    /// `encode` with the BOS token in front when `add_special` and the model asks for one (llama.cpp `/tokenize`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if add_special && let Some(b) = self.bos { ids.insert(0, b); }
        Ok(ids)
    }

    /// Whether `id` is a control or user-defined token (`<|im_end|>`, `<think>`).
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// The bytes token `id` stands for: its text for a special token, nothing for an id outside the vocabulary.
    /// A token may hold part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let all = self.bytes.get_or_init(|| (0..self.vocab_size() as u32).map(|i| self.bytes_of(i)).collect());
        all.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// The bytes of each token for a grammar: none for a special token, which a grammar never takes.
    pub fn grammar_bytes(&self) -> std::sync::Arc<Vec<Vec<u8>>> {
        self.gbytes.get_or_init(|| std::sync::Arc::new((0..self.vocab_size() as u32)
            .map(|i| if self.is_special(i) { vec![] } else { self.token_bytes(i).to_vec() }).collect())).clone()
    }

    fn bytes_of(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.inner.id_to_token(id) else { return vec![] };
        if self.is_special(id) { return t.into_bytes(); }
        if self.spm {
            if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) && let Ok(b) = u8::from_str_radix(h, 16) { return vec![b]; }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        // A char outside the byte map (an added non-special token) stands for itself.
        let mut out = vec![];
        for c in t.chars() {
            match gpt2_byte(c) { Some(b) => out.push(b), None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()) }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("{e}"))
    }

    pub fn eos_ids(&self) -> Vec<u32> { self.eos.clone() }

    pub fn vocab_size(&self) -> usize { self.inner.get_vocab_size(true) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_byte_map_is_the_inverse() {
        assert_eq!(super::gpt2_byte('a'), Some(b'a'));
        assert_eq!(super::gpt2_byte('\u{120}'), Some(b' '));  // Ġ
        assert_eq!(super::gpt2_byte('\u{10a}'), Some(b'\n'));  // Ċ
        assert_eq!(super::gpt2_byte('\u{100}'), Some(0));
        assert_eq!(super::gpt2_byte('\u{143}'), Some(173));  // the last of the 68 remapped bytes
        assert_eq!(super::gpt2_byte('\u{144}'), None);
    }

    fn push_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    fn kv_key(b: &mut Vec<u8>, k: &str, ty: u32) {
        push_str(b, k);
        b.extend(ty.to_le_bytes());
    }
    fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
        kv_key(b, k, 8);
        push_str(b, v);
    }
    fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
        kv_key(b, k, 4);
        b.extend(v.to_le_bytes());
    }
    fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool) {
        kv_key(b, k, 7);
        b.push(u8::from(v));
    }
    fn kv_str_arr(b: &mut Vec<u8>, k: &str, vals: &[String]) {
        kv_key(b, k, 9);
        b.extend(8u32.to_le_bytes());
        b.extend((vals.len() as u64).to_le_bytes());
        for v in vals { push_str(b, v); }
    }
    fn kv_i32_arr(b: &mut Vec<u8>, k: &str, vals: &[i32]) {
        kv_key(b, k, 9);
        b.extend(5u32.to_le_bytes());
        b.extend((vals.len() as u64).to_le_bytes());
        for v in vals { b.extend(v.to_le_bytes()); }
    }

    /// Build a synthetic `tekken-num3` GGUF (no tensors) with every expected piece in the vocabulary, so
    /// `ignore_merges` maps each pre-tokenized piece to one token and the test observes the regex split directly.
    fn tekken_tokenizer(add_bos_meta: Option<bool>) -> Tokenizer {
        let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        let mut seen: std::collections::HashSet<String> = tokens.iter().cloned().collect();
        let mut add = |t: &str| {
            if seen.insert(t.to_string()) { tokens.push(t.to_string()); }
        };
        for c in 33u8..=126 { add(&(c as char).to_string()); }
        add("Ġ");
        for p in ["Hello", "Ġworld", "camel", "Case", "HELLO", "123", "234", "567", "12", "345", "456", "1", "23", "45", "789", "ĠHello", "HelloWorld", "1234", "12345"] {
            add(p);
        }
        let mut types = vec![2i32, 3, 3];
        types.resize(tokens.len(), 1);
        let mut kvs = Vec::new();
        kv_str(&mut kvs, "general.architecture", "nemochonk");
        kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
        kv_str(&mut kvs, "tokenizer.ggml.pre", "tekken-num3");
        kv_str_arr(&mut kvs, "tokenizer.ggml.tokens", &tokens);
        kv_str_arr(&mut kvs, "tokenizer.ggml.merges", &[]);
        kv_i32_arr(&mut kvs, "tokenizer.ggml.token_type", &types);
        kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 2);
        if let Some(b) = add_bos_meta { kv_bool(&mut kvs, "tokenizer.ggml.add_bos_token", b); }
        let n_kv = if add_bos_meta.is_some() { 9u64 } else { 8u64 };
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(0u64.to_le_bytes()); // tensors
        gg.extend(n_kv.to_le_bytes());
        gg.extend(&kvs);
        while gg.len() % 32 != 0 { gg.push(0); }
        let path = std::env::temp_dir().join(format!("strata-tekken-num3-{}-{}.gguf", std::process::id(), n_kv));
        std::fs::write(&path, &gg).unwrap();
        let g = Gguf::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let _ = std::fs::remove_file(&path);
        tok
    }

    #[test]
    fn tekken_num3_splits_numbers_right_aligned_in_groups_of_three() {
        let tok = tekken_tokenizer(None);
        let p = |s: &str| tok.token_id(s).unwrap();
        assert_eq!(tok.encode("1234567").unwrap(), vec![p("1"), p("234"), p("567")]);
        assert_eq!(tok.encode("12345").unwrap(), vec![p("12"), p("345")]);
        assert_eq!(tok.encode("1234").unwrap(), vec![p("1"), p("234")]);
        assert_eq!(tok.encode("123456").unwrap(), vec![p("123"), p("456")]);
    }

    #[test]
    fn tekken_num3_splits_words_and_punctuation() {
        let tok = tekken_tokenizer(None);
        let p = |s: &str| tok.token_id(s).unwrap();
        assert_eq!(tok.encode("Hello, world!").unwrap(), vec![p("Hello"), p(","), p("Ġworld"), p("!")]);
        assert_eq!(tok.encode("camelCase").unwrap(), vec![p("camel"), p("Case")]);
        assert_eq!(tok.encode("HELLO").unwrap(), vec![p("HELLO")]);
    }

    #[test]
    fn tekken_num3_mixed_text_splits_digits_and_case() {
        let tok = tekken_tokenizer(None);
        let p = |s: &str| tok.token_id(s).unwrap();
        assert_eq!(tok.encode("camelCase1234567!").unwrap(), vec![p("camel"), p("Case"), p("1"), p("234"), p("567"), p("!")]);
    }

    #[test]
    fn tekken_num3_defaults_to_bos_unless_metadata_disables_it() {
        let tok = tekken_tokenizer(None);
        let bos = tok.token_id("<s>").unwrap();
        assert_eq!(tok.encode_special("123", true).unwrap().first(), Some(&bos));
        let tok = tekken_tokenizer(Some(false));
        let bos = tok.token_id("<s>").unwrap();
        assert_ne!(tok.encode_special("123", true).unwrap().first(), Some(&bos));
    }
}
