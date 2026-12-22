//! Port of `pymorphy3.opencorpora_dict.{storage,wrapper}` — the compiled
//! OpenCorpora dictionary:
//!   meta.json, gramtab-opencorpora-int.json, suffixes.json, paradigms.array
//!   (u16 LE lengths + native u16s), words.dawg (RecordDAWG '>HH'),
//!   prediction-suffixes-N.dawg (RecordDAWG '>IHH'), one per paradigm prefix.
//!
//! gramtab_format is 'opencorpora-int' — pymorphy3's `load_dict` default and
//! therefore what the spaCy wrapper uses.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use crate::dawg::{CompletionDawg, CompiledReplaces, DawgDictionary, PAYLOAD_SEPARATOR};
use crate::lang::LangConfig;
use crate::tag::Tag;
use crate::{Error, Result};

/// The loaded dictionary (`opencorpora_dict.wrapper.Dictionary`).
pub struct OpenCorporaDict {
    pub lang: Option<String>,
    pub gramtab: Vec<Arc<Tag>>,
    pub suffixes: Vec<Vec<char>>,
    pub paradigms: Vec<Vec<u16>>,
    pub paradigm_prefixes: Vec<Vec<char>>,
    pub words: CompletionDawg,
    pub prediction_suffixes_dawgs: Vec<CompletionDawg>,
    pub max_suffix_length: usize,
    pub path: PathBuf,
}

/// `storage._load_paradigms`: u16 LE paradigm count, then per paradigm a u16
/// LE length followed by that many native u16s.
fn load_paradigms(bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
    if bytes.len() < 2 {
        return Err(Error::BadDictionary("empty paradigms.array".into()));
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let mut pos = 2usize;
    let mut paradigms = Vec::with_capacity(count);
    for _ in 0..count {
        if bytes.len() < pos + 2 {
            return Err(Error::BadDictionary("truncated paradigms.array".into()));
        }
        let len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        let end = pos + len * 2;
        if bytes.len() < end {
            return Err(Error::BadDictionary("truncated paradigms.array".into()));
        }
        let para = bytes[pos..end]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        paradigms.push(para);
        pos = end;
    }
    Ok(paradigms)
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(Error::Io)?;
    serde_json::from_str(&text).map_err(|e| Error::BadDictionary(format!("{}: {e}", path.display())))
}

/// `load_meta`: pymorphy3 dumps meta.json as a LIST of [key, value] pairs
/// (loaded into an OrderedDict in Python). Normalize to a JSON object.
pub fn meta_object(value: &Value) -> Value {
    meta_to_object(value.clone())
}

/// `load_meta`: pymorphy3 dumps meta.json as a LIST of [key, value] pairs
/// (loaded into an OrderedDict in Python). Normalize to a JSON object.
fn meta_to_object(value: Value) -> Value {
    match value {
        Value::Array(pairs) => {
            let mut map = serde_json::Map::new();
            for pair in pairs {
                if let Value::Array(mut kv) = pair {
                    if kv.len() == 2 {
                        let value = kv.pop().unwrap();
                        let key = match kv.pop().unwrap() {
                            Value::String(s) => s,
                            other => other.to_string(),
                        };
                        map.insert(key, value);
                    }
                }
            }
            Value::Object(map)
        }
        Value::Object(_) => value,
        _ => value,
    }
}

impl OpenCorporaDict {
    /// `storage.load_dict(path)`.
    pub fn load(path: &Path) -> Result<OpenCorporaDict> {
        let meta = meta_to_object(read_json(&path.join("meta.json"))?);

        let format_version = meta
            .get("format_version")
            .and_then(Value::as_str)
            .unwrap_or("0.0");
        if !format_version.starts_with("2.") {
            return Err(Error::BadDictionary(format!(
                "unsupported dictionary format_version {format_version} at {} (required 2.x)",
                path.display()
            )));
        }

        let lang = meta
            .get("language_code")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let gramtab_file = meta
            .get("gramtab_formats")
            .and_then(|gf| gf.get("opencorpora-int"))
            .and_then(Value::as_str)
            .unwrap_or("gramtab-opencorpora-int.json");
        let gramtab_raw: Vec<String> = serde_json::from_value(read_json(&path.join(gramtab_file))?)
            .map_err(|e| Error::BadDictionary(format!("gramtab: {e}")))?;
        let gramtab: Vec<Arc<Tag>> = gramtab_raw.iter().map(|s| Arc::new(Tag::parse(s))).collect();

        let suffixes_raw: Vec<String> =
            serde_json::from_value(read_json(&path.join("suffixes.json"))?)
                .map_err(|e| Error::BadDictionary(format!("suffixes: {e}")))?;
        let suffixes: Vec<Vec<char>> = suffixes_raw.iter().map(|s| s.chars().collect()).collect();

        let paradigms = load_paradigms(&std::fs::read(path.join("paradigms.array")).map_err(Error::Io)?)?;

        let words_bytes = std::fs::read(path.join("words.dawg")).map_err(Error::Io)?;
        let mut pos = 0usize;
        let dic = DawgDictionary::read(&words_bytes, &mut pos)?;
        let guide = crate::dawg::DawgGuide::read(&words_bytes, &mut pos)?;
        let words = CompletionDawg { dic, guide };

        let compile_options = meta.get("compile_options").cloned().unwrap_or(Value::Null);
        let paradigm_prefixes: Vec<Vec<char>> = match compile_options
            .get("paradigm_prefixes")
            .and_then(|pp| pp.as_array())
        {
            Some(list) => list
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.chars().collect())
                .collect(),
            None => {
                // dicts v2.4 fallback: paradigm-prefixes.json
                let raw: Vec<String> = serde_json::from_value(read_json(&path.join("paradigm-prefixes.json"))?)
                    .map_err(|e| Error::BadDictionary(format!("paradigm-prefixes: {e}")))?;
                raw.iter().map(|s| s.chars().collect()).collect()
            }
        };

        let mut prediction_suffixes_dawgs = Vec::new();
        for prefix_id in 0..paradigm_prefixes.len() {
            let file = path.join(format!("prediction-suffixes-{prefix_id}.dawg"));
            if !file.exists() {
                return Err(Error::BadDictionary(format!(
                    "missing {}",
                    file.display()
                )));
            }
            prediction_suffixes_dawgs.push(CompletionDawg::load(&file)?);
        }

        let max_suffix_length = compile_options
            .get("max_suffix_length")
            .and_then(Value::as_u64)
            .or_else(|| {
                meta.get("prediction_options")
                    .and_then(|po| po.get("max_suffix_length"))
                    .and_then(Value::as_u64)
            })
            .ok_or_else(|| Error::BadDictionary("meta lacks max_suffix_length".into()))?
            as usize;

        Ok(OpenCorporaDict {
            lang,
            gramtab,
            suffixes,
            paradigms,
            paradigm_prefixes,
            words,
            prediction_suffixes_dawgs,
            max_suffix_length,
            path: path.to_path_buf(),
        })
    }

    /// `build_tag_info(para_id, idx)`
    pub fn build_tag_info(&self, para_id: usize, idx: usize) -> Arc<Tag> {
        let paradigm = &self.paradigms[para_id];
        let tag_info_offset = paradigm.len() / 3;
        let tag_id = paradigm[tag_info_offset + idx] as usize;
        self.gramtab[tag_id].clone()
    }

    /// `build_stem(paradigm, idx, fixed_word)`
    pub fn build_stem(&self, paradigm: &[u16], idx: usize, fixed_word: &[char]) -> Vec<char> {
        let paradigm_len = paradigm.len() / 3;
        let prefix_id = paradigm[paradigm_len * 2 + idx] as usize;
        let prefix = &self.paradigm_prefixes[prefix_id];
        let suffix_id = paradigm[idx] as usize;
        let suffix = &self.suffixes[suffix_id];

        let start = prefix.len();
        if !suffix.is_empty() {
            let end = fixed_word.len().saturating_sub(suffix.len());
            if start <= end {
                fixed_word[start..end].to_vec()
            } else {
                // Python would raise here; unreachable for consistent dicts.
                Vec::new()
            }
        } else {
            fixed_word[start.min(fixed_word.len())..].to_vec()
        }
    }

    /// `build_normal_form(para_id, idx, fixed_word)`
    pub fn build_normal_form(&self, para_id: usize, idx: usize, fixed_word: &[char]) -> Vec<char> {
        if idx == 0 {
            return fixed_word.to_vec();
        }
        let paradigm = &self.paradigms[para_id];
        let paradigm_len = paradigm.len() / 3;
        let stem = self.build_stem(paradigm, idx, fixed_word);
        let normal_prefix_id = paradigm[paradigm_len * 2] as usize;
        let normal_suffix_id = paradigm[0] as usize;
        let mut out = self.paradigm_prefixes[normal_prefix_id].clone();
        out.extend(stem);
        out.extend(&self.suffixes[normal_suffix_id]);
        out
    }

    /// `word_is_known(word, substitutes_compiled)`
    pub fn word_is_known(&self, word_lower: &[char], replaces: &CompiledReplaces) -> bool {
        self.words.similar_keys_exist(word_lower, replaces)
    }

    /// Compile `char_substitutes` for this language (е->ё / г->ґ).
    pub fn compile_replaces(config: &LangConfig) -> CompiledReplaces {
        let mut map = HashMap::new();
        for (from, to) in config.char_substitutes {
            map.insert(*from, vec![*to]);
        }
        map
    }
}

/// WordsDawg record: (para_id, idx).
pub type WordRecord = [u32; 2];
/// PredictionSuffixesDAWG record: (count, para_id, idx).
pub type PredictionRecord = [u32; 3];

/// `WordsDawg.similar_items` — (fixed_word, [(para_id, idx), ...]).
pub fn words_similar_items(
    dawg: &CompletionDawg,
    word_lower: &[char],
    replaces: &CompiledReplaces,
) -> Vec<(Vec<char>, Vec<WordRecord>)> {
    dawg.similar_items_with_replaces(word_lower, replaces, &|payload| {
        unpack_word_record(payload)
    })
}

/// `PredictionSuffixesDAWG.similar_items` — (fixed_suffix, [(cnt, para_id, idx), ...]).
pub fn prediction_similar_items(
    dawg: &CompletionDawg,
    suffix: &[char],
    replaces: &CompiledReplaces,
) -> Vec<(Vec<char>, Vec<PredictionRecord>)> {
    dawg.similar_items_with_replaces(suffix, replaces, &|payload| {
        unpack_prediction_record(payload)
    })
}

fn unpack_word_record(payload: &[u8]) -> Option<WordRecord> {
    // struct '>HH' after base64 decode — see dawg::unpack_be (N=2)
    if payload.len() < 4 {
        return None;
    }
    Some([
        u16::from_be_bytes([payload[0], payload[1]]) as u32,
        u16::from_be_bytes([payload[2], payload[3]]) as u32,
    ])
}

fn unpack_prediction_record(payload: &[u8]) -> Option<PredictionRecord> {
    // struct '>IHH' after base64 decode — see dawg::unpack_be (N=3)
    if payload.len() < 8 {
        return None;
    }
    Some([
        u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]),
        u16::from_be_bytes([payload[4], payload[5]]) as u32,
        u16::from_be_bytes([payload[6], payload[7]]) as u32,
    ])
}

/// `ConditionalProbDistDAWG` — an IntCompletionDAWG keyed "word:tag".
pub struct ConditionalProbDist {
    dawg: CompletionDawg,
}

impl ConditionalProbDist {
    pub fn load(path: &Path) -> Result<ConditionalProbDist> {
        Ok(ConditionalProbDist {
            dawg: CompletionDawg::load(path)?,
        })
    }

    /// `prob(word, tag)`: `dawg.get(f"{word}:{tag}", 0) / 1_000_000`
    pub fn prob(&self, word_lower: &[char], tag: &str) -> f64 {
        let mut key = Vec::new();
        for &ch in word_lower {
            let mut buf = [0u8; 4];
            key.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
        key.push(b':');
        key.extend_from_slice(tag.as_bytes());
        match self.dawg.find_int(&key) {
            Some(v) => v as f64 / 1_000_000.0,
            None => 0.0,
        }
    }
}

/// Sanity helper used by tests: the payload separator the reader assumes.
pub const PAYLOAD_SEPARATOR_BYTE: u8 = PAYLOAD_SEPARATOR;
