//! SentencePiece processor (unigram + BPE trainer models), ported 1:1 from
//! google/sentencepiece **v0.1.96** (the exact C++ core statically linked into
//! `curated_tokenizers._spp`, whose `SentencePieceProcessor` is the piece
//! encoder serialized inside XLM-R/CamemBERT trf wheels — see
//! `spacy_curated_transformers/tokenization/sentencepiece_encoder.py`).
//!
//! The port covers the encode path only (`encode_as_ids` /
//! `encode_as_pieces`; decode is out of scope):
//!
//! 1. `ModelProto` wire parse (hand-rolled protobuf varint reader — the
//!    `sentencepiece_processor` attr of the blob's `sentencepiece_encoder`
//!    node is the RAW serialized proto, see `blob.rs`).
//! 2. `normalizer::Normalizer::Normalize` + `NormalizePrefix` with the
//!    precompiled charsmap (nmt_nfkc for the shipping wheels): a darts-clone
//!    double-array trie (`third_party/darts_clone/darts.h` unit layout,
//!    `commonPrefixSearch`) mapping input prefixes to replacements stored
//!    NUL-delimited in the charsmap's normalized blob, plus the
//!    user-defined-symbol `PrefixMatcher` and `add_dummy_prefix` /
//!    `remove_extra_whitespaces` / `escape_whitespaces` (U+2581 `▁`)
//!    handling.
//! 3. `unigram::Model::EncodeOptimized` — the O(n·k) best-path Viterbi over
//!    `best_path_ends_at` (this is what 0.1.96 `Model::Encode` runs, not the
//!    lattice `Viterbi()`). Scoring: `min_score - 10.0` (kUnkPenalty) for
//!    unknown one-char nodes, `length * max_score - 0.1` for user-defined
//!    pieces (0.1.96 formula; 0.2.x changed it to `0.1 * (length - 1)`),
//!    proto score otherwise; UNUSED pieces are skipped mid-descent. Strict
//!    `>` tie-break keeps the first writer (earlier `starts_at`, then
//!    shorter prefix within one start).
//! 4. `SentencePieceProcessor::PopulateSentencePieceText` restricted to what
//!    `encode_as_*` observe: with `byte_fallback` an unknown piece expands
//!    to `<0xXX>` byte pieces; otherwise consecutive unknown pieces MERGE
//!    into one piece string (id stays unk).
//! 5. `bpe::Model::Encode` == `SampleEncode(normalized, 0.0)` — the classic
//!    symbol-pair merge loop for `trainer_spec.model_type = BPE` protos
//!    (da_core_news_trf / sl_core_news_trf 3.8.0 share the whole
//!    normalizer/populate path with the unigram wheels; only the segmentation
//!    algorithm differs). Trainer pieces are merge-RANK ordered: a BPE
//!    trainer writes every merge as a piece with `score = -rank`, so the
//!    agenda (max on score, ties -> lower left index) replays the merges in
//!    training order. This is sentencepiece's per-(left,right)-index merge
//!    loop — NOT the HuggingFace "apply lowest-rank rule to all occurrences"
//!    BPE: one pair merge per pop, stale agenda entries skipped by the
//!    recorded pair-size check, and user-defined matches enter as frozen
//!    single symbols that never merge.
//!
//! Known-divergence notes: the 0.2.x score-reset threshold does not exist in
//! 0.1.96 and is not ported; `norm_to_orig` bookkeeping is omitted (it only
//! feeds surfaces/offsets which `encode_as_ids`/`encode_as_pieces` never
//! read). The vocab trie is a plain HashMap-driven prefix trie with the same
//! one-byte-at-a-time `traverse` semantics as darts-clone (same match set,
//! same order), so outputs are identical for the same float scores.

use std::collections::HashMap;

use crate::{Error, Result};

/// `ModelProto.SentencePiece.SentencePieceType` values.
const TYPE_NORMAL: i64 = 1;
const TYPE_UNKNOWN: i64 = 2;
/// Present in the proto enum; CONTROL pieces (`<s>`/`</s>`) never enter the
/// vocab trie, so the encode path never observes them (the bos/eos ids are
/// added at the doc level from `trainer_spec`).
#[allow(dead_code)]
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;
const TYPE_UNUSED: i64 = 5;
const TYPE_BYTE: i64 = 6;

/// `ModelProto.TrainerSpec.ModelType` values seen in trf wheels.
const MODEL_TYPE_UNIGRAM: i64 = 1;
const MODEL_TYPE_BPE: i64 = 2;

/// `unigram_model.cc`: `constexpr float kUnkPenalty = 10.0;`
const UNK_PENALTY: f32 = 10.0;

/// `normalizer.cc` kSpaceSymbol.
const SPACE_SYMBOL: &str = "\u{2581}";

// ---------------------------------------------------------------------------
// protobuf wire decoding (ModelProto subset)
// ---------------------------------------------------------------------------

fn read_varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *b
            .get(*p)
            .ok_or_else(|| Error::BadModel("sentencepiece proto truncated (varint)".into()))?;
        *p += 1;
        result |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(Error::BadModel("sentencepiece proto varint overflow".into()));
        }
    }
}

/// A decoded wire field value.
enum WireValue<'a> {
    Varint(u64),
    Fixed32([u8; 4]),
    Bytes(&'a [u8]),
}

impl<'a> WireValue<'a> {
    fn as_varint(&self) -> Option<u64> {
        match self {
            WireValue::Varint(v) => Some(*v),
            _ => None,
        }
    }
    fn as_bytes(&self) -> Option<&'a [u8]> {
        match self {
            WireValue::Bytes(b) => Some(b),
            _ => None,
        }
    }
    fn as_f32(&self) -> Option<f32> {
        match self {
            WireValue::Fixed32(raw) => Some(f32::from_le_bytes(*raw)),
            _ => None,
        }
    }
}

/// Wire fields of `b` as `(field_number, value)`.
fn wire_fields(b: &[u8]) -> Result<Vec<(u64, WireValue<'_>)>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < b.len() {
        let key = read_varint(b, &mut p)?;
        let fno = key >> 3;
        let wt = key & 7;
        let v = match wt {
            0 => WireValue::Varint(read_varint(b, &mut p)?),
            1 => {
                if p + 8 > b.len() {
                    return Err(Error::BadModel("sentencepiece proto truncated (fixed64)".into()));
                }
                p += 8; // fixed64 unused by ModelProto; skip
                WireValue::Varint(0)
            }
            2 => {
                let len = read_varint(b, &mut p)? as usize;
                if p + len > b.len() {
                    return Err(Error::BadModel("sentencepiece proto truncated (bytes)".into()));
                }
                let slice = &b[p..p + len];
                p += len;
                WireValue::Bytes(slice)
            }
            5 => {
                if p + 4 > b.len() {
                    return Err(Error::BadModel("sentencepiece proto truncated (fixed32)".into()));
                }
                let mut raw = [0u8; 4];
                raw.copy_from_slice(&b[p..p + 4]);
                p += 4;
                WireValue::Fixed32(raw)
            }
            other => {
                return Err(Error::BadModel(format!(
                    "sentencepiece proto: unsupported wire type {other}"
                )));
            }
        };
        out.push((fno, v));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// precompiled charsmap: darts-clone double-array over normalized blob
// ---------------------------------------------------------------------------

/// `third_party/darts_clone/darts.h` `DoubleArrayUnit` operations on `u32`.
struct Darts;

impl Darts {
    fn has_leaf(unit: u32) -> bool {
        (unit >> 8) & 1 == 1
    }
    fn value(unit: u32) -> u32 {
        unit & ((1u32 << 31) - 1)
    }
    fn label(unit: u32) -> u32 {
        unit & ((1u32 << 31) | 0xFF)
    }
    fn offset(unit: u32) -> u32 {
        (unit >> 10) << ((unit & (1u32 << 9)) >> 6)
    }
}

/// A read-only darts-clone double-array trie (charsmap lookup).
struct CharsmapTrie<'a> {
    units: &'a [u32],
    /// Replacement strings, NUL-delimited (blob after the trie units).
    normalized: &'a [u8],
}

impl<'a> CharsmapTrie<'a> {
    /// `DoubleArrayImpl::commonPrefixSearch` — `(matched_prefix_len, value)`
    /// in ascending prefix order.
    fn common_prefix_search(&self, key: &[u8]) -> Vec<(usize, u32)> {
        let mut results = Vec::new();
        let mut node_pos: u32 = 0;
        let mut unit = *self.units.get(node_pos as usize).unwrap_or(&0);
        node_pos ^= Darts::offset(unit);
        for (i, &byte) in key.iter().enumerate() {
            node_pos ^= byte as u32;
            unit = *self.units.get(node_pos as usize).unwrap_or(&0);
            if Darts::label(unit) != byte as u32 {
                return results;
            }
            node_pos ^= Darts::offset(unit);
            if Darts::has_leaf(unit) {
                let value = Darts::value(*self.units.get(node_pos as usize).unwrap_or(&0));
                results.push((i + 1, value));
            }
        }
        results
    }

    /// Replacement string at a trie value (an offset into `normalized`).
    fn replacement(&self, value: u32) -> &'a [u8] {
        let start = value as usize;
        if start >= self.normalized.len() {
            return &[];
        }
        let end = self.normalized[start..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| start + p)
            .unwrap_or(self.normalized.len());
        &self.normalized[start..end]
    }
}

// ---------------------------------------------------------------------------
// UTF-8 helpers (`util.h` / `util.cc`)
// ---------------------------------------------------------------------------

/// `string_util::OneCharLen` — byte length of the UTF-8 char with this lead.
fn one_char_len(lead: u8) -> usize {
    const TABLE: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    TABLE[lead as usize >> 4]
}

/// `IsTrailByte`: `static_cast<signed char>(x) < -0x40`.
fn is_trail_byte(b: u8) -> bool {
    (0x80..=0xBF).contains(&b)
}

/// `IsValidCodepoint` (`util.h`).
fn is_valid_codepoint(cp: u32) -> bool {
    cp < 0xD800 || (0xE000..=0x10FFFF).contains(&cp)
}

/// `string_util::DecodeUTF8` — `(codepoint, bytes consumed)`; invalid UTF-8
/// yields `(kUnicodeError = 0xFFFD, 1)`.
fn decode_utf8(bytes: &[u8]) -> (u32, usize) {
    let b0 = bytes[0];
    if b0 < 0x80 {
        return (b0 as u32, 1);
    }
    let len = bytes.len();
    if len >= 2 && (b0 & 0xE0) == 0xC0 {
        let cp = (((b0 & 0x1F) as u32) << 6) | (bytes[1] & 0x3F) as u32;
        if is_trail_byte(bytes[1]) && cp >= 0x0080 && is_valid_codepoint(cp) {
            return (cp, 2);
        }
    } else if len >= 3 && (b0 & 0xF0) == 0xE0 {
        let cp = (((b0 & 0x0F) as u32) << 12)
            | (((bytes[1] & 0x3F) as u32) << 6)
            | (bytes[2] & 0x3F) as u32;
        if is_trail_byte(bytes[1]) && is_trail_byte(bytes[2]) && cp >= 0x0800 && is_valid_codepoint(cp)
        {
            return (cp, 3);
        }
    } else if len >= 4 && (b0 & 0xF8) == 0xF0 {
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((bytes[1] & 0x3F) as u32) << 12)
            | (((bytes[2] & 0x3F) as u32) << 6)
            | (bytes[3] & 0x3F) as u32;
        if is_trail_byte(bytes[1])
            && is_trail_byte(bytes[2])
            && is_trail_byte(bytes[3])
            && cp >= 0x10000
            && is_valid_codepoint(cp)
        {
            return (cp, 4);
        }
    }
    (0xFFFD, 1)
}

/// `IsValidDecodeUTF8`: invalid only when decoding failed (0xFFFD result that
/// was not a genuine 3-byte U+FFFD).
fn is_valid_decode_utf8(bytes: &[u8]) -> bool {
    let (cp, mblen) = decode_utf8(bytes);
    cp != 0xFFFD || mblen == 3
}

// ---------------------------------------------------------------------------
// vocab / user-defined prefix tries (one-byte `traverse`, darts semantics)
// ---------------------------------------------------------------------------

/// HashMap-driven prefix trie matching darts-clone `traverse` per-byte steps.
struct PrefixTrie {
    /// Flat node arena; root at 0. `children[b]` = node index.
    children: Vec<HashMap<u8, u32>>,
    /// Value at accept states (`-1` = not a leaf).
    value: Vec<i64>,
}

impl PrefixTrie {
    fn new() -> Self {
        PrefixTrie {
            children: vec![HashMap::new()],
            value: vec![-1],
        }
    }

    fn insert(&mut self, key: &[u8], id: i64) {
        let mut node = 0u32;
        for &byte in key {
            let next = self.children[node as usize].get(&byte).copied();
            node = match next {
                Some(n) => n,
                None => {
                    let idx = self.children.len() as u32;
                    self.children.push(HashMap::new());
                    self.value.push(-1);
                    self.children[node as usize].insert(byte, idx);
                    idx
                }
            };
        }
        self.value[node as usize] = id;
    }

    /// Longest accepted prefix of `key` (PrefixMatcher::PrefixMatch).
    fn longest_match(&self, key: &[u8]) -> Option<usize> {
        let mut node = 0u32;
        let mut best = None;
        for (i, &byte) in key.iter().enumerate() {
            match self.children[node as usize].get(&byte) {
                Some(&n) => node = n,
                None => break,
            }
            if self.value[node as usize] >= 0 {
                best = Some(i + 1);
            }
        }
        best
    }

    /// One-byte darts-clone `traverse` step from `*node` via `byte`.
    /// `Ok(Some(id))` accept; `Ok(None)` continue, no leaf; `Err(())` no
    /// transition (darts `-2`, `*node` untouched — darts also leaves
    /// `key_pos` untouched, which the caller mirrors by breaking).
    fn step(&self, node: &mut u32, byte: u8) -> std::result::Result<Option<i64>, ()> {
        let next = match self.children[*node as usize].get(&byte) {
            Some(&n) => n,
            None => return Err(()),
        };
        *node = next;
        Ok(if self.value[next as usize] >= 0 {
            Some(self.value[next as usize])
        } else {
            None
        })
    }
}

// ---------------------------------------------------------------------------
// normalizer (`normalizer.cc`, 0.1.96)
// ---------------------------------------------------------------------------

/// Owned charsmap (trie units + NUL-delimited normalized blob).
struct Charsmap {
    units: Vec<u32>,
    normalized: Vec<u8>,
}

/// One `NormalizePrefix` result: the replacement bytes (rule output,
/// passthrough char, or U+FFFD) and the consumed source length.
enum PrefixNorm<'s, 'a> {
    /// Trie (or matcher) rule output: bytes owned by the normalizer.
    Rule(&'s [u8], usize),
    /// Valid UTF-8 char passed through; bytes borrowed from the input.
    Pass(&'a [u8], usize),
    /// Malformed UTF-8: emit U+FFFD, consume one byte.
    Ufffd,
}

impl<'s, 'a> PrefixNorm<'s, 'a> {
    fn consumed(&self) -> usize {
        match self {
            PrefixNorm::Rule(_, taken) | PrefixNorm::Pass(_, taken) => *taken,
            PrefixNorm::Ufffd => 1,
        }
    }
}

impl Charsmap {
    fn view(&self) -> CharsmapTrie<'_> {
        CharsmapTrie {
            units: &self.units,
            normalized: &self.normalized,
        }
    }
}

/// `NormalizerSpec` + precompiled charsmap + user-defined prefix matcher.
pub struct Normalizer {
    charsmap: Option<Charsmap>,
    /// `PrefixMatcher` over USER_DEFINED symbols (checked before the trie).
    matcher: Option<PrefixTrie>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
}

impl Normalizer {
    #[allow(clippy::too_many_arguments)]
    fn from_spec(
        precompiled: &[u8],
        add_dummy_prefix: bool,
        remove_extra_whitespaces: bool,
        escape_whitespaces: bool,
        treat_whitespace_as_suffix: bool,
        user_defined: PrefixTrie,
    ) -> Result<Self> {
        let charsmap = if precompiled.is_empty() {
            None
        } else {
            // `DecodePrecompiledCharsMap`: <u32 LE trie size><trie><normalized>
            if precompiled.len() <= 4 {
                return Err(Error::BadModel("charsmap blob too small".into()));
            }
            let trie_size = u32::from_le_bytes([
                precompiled[0], precompiled[1], precompiled[2], precompiled[3],
            ]) as usize;
            if trie_size >= precompiled.len() - 4 || trie_size < 1024 || trie_size & 0x3FF != 0 {
                return Err(Error::BadModel("charsmap trie size invalid".into()));
            }
            let normalized = &precompiled[4 + trie_size..];
            if normalized.is_empty() || *normalized.last().unwrap() != 0 {
                return Err(Error::BadModel(
                    "charsmap normalized block must be NUL-terminated".into(),
                ));
            }
            let units = trie_bytes_units(&precompiled[4..4 + trie_size]);
            Some(Charsmap { units, normalized: normalized.to_vec() })
        };
        let matcher = if user_defined_has_keys(&user_defined) {
            Some(user_defined)
        } else {
            None
        };
        Ok(Normalizer {
            charsmap,
            matcher,
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            treat_whitespace_as_suffix,
        })
    }

    fn ws_out(&self) -> &'static str {
        if self.escape_whitespaces {
            SPACE_SYMBOL
        } else {
            " "
        }
    }

    /// `PrefixMatcher::PrefixMatch` (matcher branch): longest user-defined
    /// symbol match at the input head, if any. The BPE splitter consumes
    /// such a match as ONE frozen symbol (`bpe_model.cc` SampleEncode).
    pub(crate) fn user_defined_match(&self, input: &[u8]) -> Option<usize> {
        self.matcher.as_ref()?.longest_match(input)
    }

    /// `Normalizer::NormalizePrefix` -> (replacement bytes, consumed bytes).
    fn normalize_prefix<'s, 'a>(&'s self, input: &'a [u8]) -> PrefixNorm<'s, 'a> {
        if let Some(m) = &self.matcher {
            if let Some(mblen) = m.longest_match(input) {
                return PrefixNorm::Pass(&input[..mblen], mblen);
            }
        }
        if let Some(cm) = &self.charsmap {
            let trie = cm.view();
            let mut longest_len = 0usize;
            let mut longest_value = 0u32;
            // First longest wins (lengths are strictly ascending).
            for (len, value) in trie.common_prefix_search(input) {
                if longest_len == 0 || len > longest_len {
                    longest_len = len;
                    longest_value = value;
                }
            }
            if longest_len > 0
                && longest_len <= input.len()
                && (longest_value as usize) < trie.normalized.len()
            {
                return PrefixNorm::Rule(trie.replacement(longest_value), longest_len);
            }
        }
        if is_valid_decode_utf8(input) {
            let (_, mblen) = decode_utf8(input);
            PrefixNorm::Pass(&input[..mblen], mblen)
        } else {
            // Malformed UTF-8: emit U+FFFD, consume one byte.
            PrefixNorm::Ufffd
        }
    }

    /// Replacement bytes + consumed length of a prefix result.
    fn prefix_bytes<'s, 'a>(norm: &'a PrefixNorm<'s, 'a>) -> &'a [u8] {
        match norm {
            PrefixNorm::Rule(rep, _) => rep,
            PrefixNorm::Pass(bytes, _) => bytes,
            PrefixNorm::Ufffd => b"\xEF\xBF\xBD",
        }
    }

    /// `Normalizer::Normalize` (0.1.96). `norm_to_orig` omitted — the
    /// `encode_as_ids`/`encode_as_pieces` path never observes it.
    pub fn normalize(&self, input: &str) -> String {
        let mut input = input.as_bytes();
        if input.is_empty() {
            return String::new();
        }
        let mut out: Vec<u8> = Vec::new();
        let ws_bytes = self.ws_out().as_bytes().to_vec();

        // Ignores heading space (compares against a literal " ").
        if self.remove_extra_whitespaces {
            while !input.is_empty() {
                let norm = self.normalize_prefix(input);
                if Self::prefix_bytes(&norm) != b" " {
                    break;
                }
                input = &input[norm.consumed()..];
            }
        }
        if input.is_empty() {
            return String::new();
        }

        let add_ws = |out: &mut Vec<u8>| out.extend_from_slice(&ws_bytes);

        // Adds a space symbol as a prefix (add_dummy_prefix, default true).
        if !self.treat_whitespace_as_suffix && self.add_dummy_prefix {
            add_ws(&mut out);
        }

        let mut is_prev_space = self.remove_extra_whitespaces;
        while !input.is_empty() {
            let norm = self.normalize_prefix(input);
            let taken = norm.consumed();
            let mut rep: &[u8] = Self::prefix_bytes(&norm);
            // Removes heading spaces if the previous piece ended with one.
            while is_prev_space && rep.first() == Some(&b' ') {
                rep = &rep[1..];
            }
            if !rep.is_empty() {
                for &b in rep {
                    if self.escape_whitespaces && b == b' ' {
                        out.extend_from_slice(SPACE_SYMBOL.as_bytes());
                    } else {
                        out.push(b);
                    }
                }
                is_prev_space = rep.last() == Some(&b' ');
            }
            input = &input[taken..];
            if !self.remove_extra_whitespaces {
                is_prev_space = false;
            }
        }

        // Ignores trailing space.
        if self.remove_extra_whitespaces {
            while out.ends_with(&ws_bytes) {
                out.truncate(out.len() - ws_bytes.len());
            }
        }

        // Adds a space symbol as a suffix (treat_whitespace_as_suffix).
        if self.treat_whitespace_as_suffix && self.add_dummy_prefix {
            add_ws(&mut out);
        }

        // Charsmap replacements and passthrough chars are valid UTF-8.
        String::from_utf8(out).unwrap_or_else(|e| {
            String::from_utf8_lossy(e.as_bytes()).into_owned()
        })
    }
}

fn trie_bytes_units(trie_bytes: &[u8]) -> Vec<u32> {
    trie_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn user_defined_has_keys(t: &PrefixTrie) -> bool {
    t.children.iter().any(|m| !m.is_empty())
}

// ---------------------------------------------------------------------------
// SentencePieceProcessor equivalent
// ---------------------------------------------------------------------------

/// One vocab entry from the proto.
struct Piece {
    score: f32,
    kind: i64,
}

/// One output piece after populate (unk merge / byte fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutPiece {
    pub id: i64,
    pub piece: String,
}

/// The SentencePiece model (encode direction), mirroring
/// `SentencePieceProcessor` + `unigram::Model` / `bpe::Model` as configured
/// by the shipped trf wheels (unigram: uk/fr XLM-R + CamemBERT; BPE:
/// da/sl 3.8.0).
pub struct SentencePiece {
    texts: Vec<String>,
    pieces: Vec<Piece>,
    /// piece string -> id, all types (`reserved_id_map_` + `pieces_`).
    piece_map: HashMap<String, i64>,
    /// `trainer_spec.model_type` (UNIGRAM=1 | BPE=2).
    model_type: i64,
    /// UNIGRAM only: trie over NORMAL/USER_DEFINED/UNUSED pieces
    /// (`Model::BuildTrie` builds from the `pieces_` map which excludes
    /// UNKNOWN/CONTROL/BYTE). Empty for BPE models.
    trie: PrefixTrie,
    /// BPE only: `ModelInterface::pieces_` (NORMAL|USER_DEFINED|UNUSED ->
    /// id) as a byte-keyed map — the merge-pair membership table.
    mergeable: HashMap<Vec<u8>, i64>,
    /// Model-level unk id: the UNKNOWN-type piece index (`ModelInterface::unk_id_`).
    unk_scanned: i64,
    /// trainer_spec ids (`unk_id()`/`bos_id()`/`eos_id()`/`pad_id()`).
    unk_spec: i64,
    bos_id: i64,
    eos_id: i64,
    pad_id: i64,
    min_score: f32,
    max_score: f32,
    normalizer: Normalizer,
    byte_fallback: bool,
    /// `<0xXX>` piece id per byte (`ModelInterface::byte_to_id_`).
    byte_to_id: [i64; 256],
}

impl SentencePiece {
    /// Load from a serialized `ModelProto` (the raw `sentencepiece_processor`
    /// attr bytes; same input as `SentencePieceProcessor.from_protobuf`).
    pub fn from_protobuf(proto: &[u8]) -> Result<Self> {
        let fields = wire_fields(proto)?;
        let mut piece_entries: Vec<(String, f32, i64)> = Vec::new();
        let mut trainer: Option<&[u8]> = None;
        let mut normalizer: Option<&[u8]> = None;
        for (fno, v) in fields {
            match fno {
                1 => {
                    let pb = v
                        .as_bytes()
                        .ok_or_else(|| Error::BadModel("piece entry not length-delimited".into()))?;
                    piece_entries.push(parse_piece(pb)?);
                }
                2 => trainer = v.as_bytes(),
                3 => normalizer = v.as_bytes(),
                _ => {}
            }
        }
        if piece_entries.is_empty() {
            return Err(Error::BadModel("sentencepiece proto has no pieces".into()));
        }

        // ---- trainer_spec (ids + flags, with proto defaults) ----
        let mut model_type = 1i64; // UNIGRAM
        let mut byte_fallback = false;
        let mut treat_whitespace_as_suffix = false;
        let (mut unk_spec, mut bos_id, mut eos_id, mut pad_id) = (0i64, 1i64, 2i64, -1i64);
        if let Some(tb) = trainer {
            for (fno, v) in wire_fields(tb)? {
                let vi = v.as_varint().unwrap_or(0) as i64;
                match fno {
                    3 => model_type = vi,
                    24 => treat_whitespace_as_suffix = vi != 0,
                    35 => byte_fallback = vi != 0,
                    40 => unk_spec = vi,
                    41 => bos_id = vi,
                    42 => eos_id = vi,
                    43 => pad_id = vi,
                    _ => {}
                }
            }
        }
        if model_type != MODEL_TYPE_UNIGRAM && model_type != MODEL_TYPE_BPE {
            return Err(Error::Unsupported(format!(
                "sentencepiece model_type {model_type} (only UNIGRAM=1 / BPE=2 ship in trf wheels)"
            )));
        }
        let is_bpe = model_type == MODEL_TYPE_BPE;

        // ---- pieces (ModelInterface::InitializePieces + Model ctor) ----
        let mut piece_map = HashMap::with_capacity(piece_entries.len());
        let mut trie = PrefixTrie::new();
        let mut matcher_trie = PrefixTrie::new();
        let mut mergeable: HashMap<Vec<u8>, i64> =
            if is_bpe { HashMap::with_capacity(piece_entries.len()) } else { HashMap::new() };
        let mut unk_scanned = -1i64;
        let mut byte_to_id = [-1i64; 256];
        let mut min_score = f32::MAX;
        let mut max_score = f32::MIN;
        for (i, (text, score, kind)) in piece_entries.iter().enumerate() {
            if text.is_empty() {
                return Err(Error::BadModel("piece must not be empty".into()));
            }
            if piece_map.insert(text.clone(), i as i64).is_some() {
                return Err(Error::BadModel(format!("duplicate piece {text:?}")));
            }
            let is_normal_kind = matches!(*kind, TYPE_NORMAL | TYPE_USER_DEFINED | TYPE_UNUSED);
            if is_bpe {
                // `pieces_` membership for the merge loop (the unigram vocab
                // trie is unused by the BPE segmenter).
                if is_normal_kind {
                    mergeable.insert(text.as_bytes().to_vec(), i as i64);
                }
            } else if is_normal_kind {
                trie.insert(text.as_bytes(), i as i64);
            }
            match *kind {
                TYPE_UNKNOWN => {
                    if unk_scanned >= 0 {
                        return Err(Error::BadModel("unk is already defined".into()));
                    }
                    unk_scanned = i as i64;
                }
                TYPE_USER_DEFINED => {
                    matcher_trie.insert(text.as_bytes(), i as i64);
                }
                TYPE_BYTE => {
                    if !byte_fallback {
                        return Err(Error::BadModel(format!(
                            "byte piece {text:?} found although byte_fallback is false"
                        )));
                    }
                    if let Some(b) = piece_to_byte(text) {
                        byte_to_id[b as usize] = i as i64;
                    }
                }
                TYPE_NORMAL => {
                    min_score = min_score.min(*score);
                    max_score = max_score.max(*score);
                }
                _ => {}
            }
        }
        if unk_scanned < 0 {
            return Err(Error::BadModel("vocab has no unknown piece".into()));
        }
        if byte_fallback && byte_to_id.iter().any(|&id| id < 0) {
            return Err(Error::BadModel(
                "there are not 256 byte pieces although byte_fallback is true".into(),
            ));
        }

        // ---- normalizer_spec (proto defaults: true/true/true) ----
        let mut charsmap: &[u8] = &[];
        let (mut add_dummy, mut rm_extra, mut escape) = (true, true, true);
        if let Some(nb) = normalizer {
            for (fno, v) in wire_fields(nb)? {
                match fno {
                    2 => charsmap = v.as_bytes().unwrap_or(&[]),
                    3 => add_dummy = v.as_varint().unwrap_or(1) != 0,
                    4 => rm_extra = v.as_varint().unwrap_or(1) != 0,
                    5 => escape = v.as_varint().unwrap_or(1) != 0,
                    _ => {}
                }
            }
        }
        let normalizer = Normalizer::from_spec(
            charsmap,
            add_dummy,
            rm_extra,
            escape,
            treat_whitespace_as_suffix,
            matcher_trie,
        )?;

        let mut texts = Vec::with_capacity(piece_map.len());
        let mut pieces = Vec::with_capacity(piece_map.len());
        for (text, score, kind) in piece_entries {
            texts.push(text);
            pieces.push(Piece { score, kind });
        }
        Ok(SentencePiece {
            texts,
            pieces,
            piece_map,
            model_type,
            trie,
            mergeable,
            unk_scanned,
            unk_spec,
            bos_id,
            eos_id,
            pad_id,
            min_score,
            max_score,
            normalizer,
            byte_fallback,
            byte_to_id,
        })
    }

    /// `len(spp)` (`GetPieceSize`).
    pub fn vocab_len(&self) -> usize {
        self.pieces.len()
    }
    /// trainer_spec `unk_id` (defaults 0).
    pub fn unk_id(&self) -> i64 {
        self.unk_spec
    }
    /// trainer_spec `bos_id` (defaults 1).
    pub fn bos_id(&self) -> i64 {
        self.bos_id
    }
    /// trainer_spec `eos_id` (defaults 2).
    pub fn eos_id(&self) -> i64 {
        self.eos_id
    }
    /// trainer_spec `pad_id` (defaults -1).
    pub fn pad_id(&self) -> i64 {
        self.pad_id
    }

    /// `SentencePieceProcessor::piece_to_id` (OOV -> Model unk id).
    pub fn piece_to_id(&self, piece: &str) -> i64 {
        self.piece_map.get(piece).copied().unwrap_or(self.unk_scanned)
    }

    /// `id_to_piece` (caller bounds-checks, as `IdToPiece` does).
    pub fn id_to_piece(&self, id: usize) -> &str {
        &self.texts[id]
    }

    /// `encode_as_ids` + `encode_as_pieces` in one pass.
    pub fn encode(&self, text: &str) -> (Vec<i64>, Vec<String>) {
        let out = self.encode_out(text);
        let mut ids = Vec::with_capacity(out.len());
        let mut pieces = Vec::with_capacity(out.len());
        for p in out {
            ids.push(p.id);
            pieces.push(p.piece);
        }
        (ids, pieces)
    }

    pub fn encode_as_ids(&self, text: &str) -> Vec<i64> {
        self.encode(text).0
    }

    pub fn encode_as_pieces(&self, text: &str) -> Vec<String> {
        self.encode(text).1
    }

    /// `trainer_spec.model_type` (1 = UNIGRAM, 2 = BPE).
    pub fn model_type(&self) -> i64 {
        self.model_type
    }

    /// Full encode pipeline: normalize -> (unigram best path | BPE merge
    /// loop) -> populate.
    fn encode_out(&self, text: &str) -> Vec<OutPiece> {
        let normalized = self.normalizer.normalize(text);
        if normalized.is_empty() {
            return Vec::new();
        }
        let raw = if self.model_type == MODEL_TYPE_BPE {
            self.encode_bpe(normalized.as_bytes())
        } else {
            self.encode_optimized(normalized.as_bytes())
        };
        self.populate(raw)
    }

    /// `unigram::Model::EncodeOptimized` (0.1.96): `(piece bytes, id)` over
    /// the normalized byte string; unknown nodes cover exactly one UTF-8
    /// char each.
    fn encode_optimized<'a>(&self, normalized: &'a [u8]) -> Vec<(&'a [u8], i64)> {
        #[derive(Clone, Copy)]
        struct BestPath {
            id: i64,
            score: f32,
            starts_at: i64,
        }
        let size = normalized.len();
        let mut best_path_ends_at = vec![
            BestPath {
                id: -1,
                score: 0.0,
                starts_at: -1,
            };
            size + 1
        ];
        let unk_score = self.min_score - UNK_PENALTY;
        let mut starts_at = 0usize;
        while starts_at < size {
            let mut node = 0u32;
            // Position of the next byte to consume (darts key_pos).
            let mut key_pos = starts_at;
            let best_path_score_till_here = best_path_ends_at[starts_at].score;
            let mut has_single_node = false;
            let mblen = one_char_len(normalized[starts_at]).min(size - starts_at);
            // Each successful step consumes one byte (darts updates key_pos).
            while key_pos < size {
                let byte = normalized[key_pos];
                let ret = match self.trie.step(&mut node, byte) {
                    Err(()) => break, // darts -2
                    Ok(v) => v,
                };
                key_pos += 1;
                if let Some(id) = ret {
                    let piece = &self.pieces[id as usize];
                    if piece.kind == TYPE_UNUSED {
                        // `IsUnusedInlined(ret) continue` — the step already
                        // advanced key_pos; keep descending.
                        continue;
                    }
                    let length = key_pos - starts_at;
                    let score = if piece.kind == TYPE_USER_DEFINED {
                        (length as f32) * self.max_score - 0.1
                    } else {
                        piece.score
                    };
                    let candidate = score + best_path_score_till_here;
                    let target = &mut best_path_ends_at[key_pos];
                    if target.starts_at == -1 || candidate > target.score {
                        target.score = candidate;
                        target.starts_at = starts_at as i64;
                        target.id = id;
                    }
                    if !has_single_node && length == mblen {
                        has_single_node = true;
                    }
                }
            }
            if !has_single_node {
                let target = &mut best_path_ends_at[starts_at + mblen];
                let candidate = unk_score + best_path_score_till_here;
                if target.starts_at == -1 || candidate > target.score {
                    target.score = candidate;
                    target.starts_at = starts_at as i64;
                    target.id = self.unk_scanned;
                }
            }
            // Move by one unicode character.
            starts_at += mblen;
        }

        // Backtrack.
        let mut results = Vec::with_capacity(size / 4 + 1);
        let mut ends_at = size;
        while ends_at > 0 {
            let node = best_path_ends_at[ends_at];
            if node.starts_at < 0 {
                // Unreachable in practice: unknown nodes cover every char
                // boundary. C++ would UB here; bail out with what we have.
                break;
            }
            results.push((&normalized[node.starts_at as usize..ends_at], node.id));
            ends_at = node.starts_at as usize;
        }
        results.reverse();
        results
    }

    /// `bpe::Model::Encode` == `SampleEncode(normalized, 0.0)` (0.1.96).
    /// Initial symbols: user-defined matches (frozen, never merged) or one
    /// UTF-8 char each (`PrefixMatcher::PrefixMatch` / `OneCharLen`). Every
    /// adjacent pair whose concatenation is in `pieces_`
    /// (NORMAL|USER_DEFINED|UNUSED) enters a max-heap agenda
    /// (`SymbolPairComparator`: score desc, ties -> lower left index; a BPE
    /// trainer writes `score = -merge_rank`, so this replays merges in
    /// training order). Each pop merges exactly the (left, right) index
    /// pair — stale entries skipped by re-checking both symbols non-empty
    /// and the recorded pair size — and re-enqueues the two new neighbor
    /// pairs. UNUSED merges record `rev_merge` splits and re-segment at
    /// output time; OOV symbols surface as unk via `PieceToId` and the
    /// shared `populate` pass (byte fallback / unknown-run merging).
    fn encode_bpe<'a>(&self, normalized: &'a [u8]) -> Vec<(&'a [u8], i64)> {
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;

        struct Symbol {
            prev: i64,
            next: i64,
            freeze: bool,
            /// (start, end) span into `normalized`; empty = merged away.
            piece: (usize, usize),
        }

        struct Pair {
            left: usize,
            right: usize,
            score: f32,
            /// Concatenated size at agenda-insert time (staleness check).
            size: usize,
        }
        impl Eq for Pair {}
        impl PartialEq for Pair {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other) == Ordering::Equal
            }
        }
        // `SymbolPairComparator`: pop the highest score first, ties by the
        // lower left index (std::priority_queue pops its max element).
        impl Ord for Pair {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Pair {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        /// Reverse-merge rules for UNUSED pieces (`rev_merge`), keyed by the
        /// merged span; values are the pre-merge (left, right) spans.
        type RevMerge = HashMap<(usize, usize), ((usize, usize), (usize, usize))>;

        fn maybe_add(
            model: &SentencePiece,
            normalized: &[u8],
            symbols: &[Symbol],
            agenda: &mut BinaryHeap<Pair>,
            rev_merge: &mut RevMerge,
            left: i64,
            right: i64,
        ) {
            if left < 0
                || right < 0
                || symbols[left as usize].freeze
                || symbols[right as usize].freeze
            {
                return;
            }
            let (lp, rp) = (symbols[left as usize].piece, symbols[right as usize].piece);
            let mut key = Vec::with_capacity((lp.1 - lp.0) + (rp.1 - rp.0));
            key.extend_from_slice(&normalized[lp.0..lp.1]);
            key.extend_from_slice(&normalized[rp.0..rp.1]);
            if let Some(&id) = model.mergeable.get(&key) {
                let piece = &model.pieces[id as usize];
                agenda.push(Pair {
                    left: left as usize,
                    right: right as usize,
                    score: piece.score,
                    size: key.len(),
                });
                if piece.kind == TYPE_UNUSED {
                    rev_merge.insert((lp.0, rp.1), (lp, rp));
                }
            }
        }

        // Splits the input into the initial symbol sequence.
        let mut symbols: Vec<Symbol> = Vec::with_capacity(normalized.len());
        {
            let mut rest = normalized;
            let mut index = 0usize;
            while !rest.is_empty() {
                let (mblen, freeze) = match self.normalizer.user_defined_match(rest) {
                    Some(len) => (len, true),
                    None => (one_char_len(rest[0]).min(rest.len()), false),
                };
                let start = normalized.len() - rest.len();
                rest = &rest[mblen..];
                let prev = if index == 0 { -1 } else { (index - 1) as i64 };
                let next = if rest.is_empty() { -1 } else { (index + 1) as i64 };
                symbols.push(Symbol { prev, next, freeze, piece: (start, start + mblen) });
                index += 1;
            }
        }
        if symbols.is_empty() {
            return Vec::new();
        }

        // Looks up all bigrams.
        let mut agenda: BinaryHeap<Pair> = BinaryHeap::with_capacity(symbols.len());
        let mut rev_merge: RevMerge = HashMap::new();
        for i in 1..symbols.len() {
            maybe_add(
                self,
                normalized,
                &symbols,
                &mut agenda,
                &mut rev_merge,
                (i - 1) as i64,
                i as i64,
            );
        }

        // Main loop (alpha = 0: no BPE-dropout skip).
        while let Some(top) = agenda.pop() {
            let (lp, rp) = (symbols[top.left].piece, symbols[top.right].piece);
            // `top` is no longer available.
            if lp.0 == lp.1 || rp.0 == rp.1 || (lp.1 - lp.0) + (rp.1 - rp.0) != top.size {
                continue;
            }
            // Replaces symbols with `top` rule: right folds into left.
            let r_next = symbols[top.right].next;
            let l_prev = symbols[top.left].prev;
            symbols[top.left].piece = (lp.0, rp.1);
            symbols[top.left].next = r_next;
            if r_next >= 0 {
                symbols[r_next as usize].prev = top.left as i64;
            }
            symbols[top.right].piece = (rp.0, rp.0);
            let l_idx = top.left as i64;
            let l_next = symbols[top.left].next;
            maybe_add(
                self,
                normalized,
                &symbols,
                &mut agenda,
                &mut rev_merge,
                l_prev,
                l_idx,
            );
            maybe_add(
                self,
                normalized,
                &symbols,
                &mut agenda,
                &mut rev_merge,
                l_idx,
                l_next,
            );
        }

        // Output walk with UNUSED resegmentation (`resegment`, iterative
        // preorder DFS: left sub-piece fully before right).
        let mut out: Vec<(&'a [u8], i64)> = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0i64;
        while idx != -1 {
            stack.push(symbols[idx as usize].piece);
            idx = symbols[idx as usize].next;
            while let Some(span) = stack.pop() {
                let w = &normalized[span.0..span.1];
                // PieceToId: OOV -> unk_id_ (id == -1 cannot happen here).
                let id = std::str::from_utf8(w)
                    .ok()
                    .and_then(|s| self.piece_map.get(s).copied())
                    .unwrap_or(self.unk_scanned);
                if id < 0 || self.pieces[id as usize].kind != TYPE_UNUSED {
                    out.push((w, id));
                    continue;
                }
                match rev_merge.get(&span) {
                    Some(&(lsp, rsp)) => {
                        stack.push(rsp);
                        stack.push(lsp);
                    }
                    None => out.push((w, id)),
                }
            }
        }
        out
    }

    /// `PopulateSentencePieceText` restricted to what `encode_as_*` observe:
    /// byte-fallback expansion of unknown pieces, else merging of
    /// consecutive unknown pieces (id stays unk).
    fn populate(&self, raw: Vec<(&[u8], i64)>) -> Vec<OutPiece> {
        let mut out: Vec<OutPiece> = Vec::with_capacity(raw.len());
        let mut is_prev_unk = false;
        for (w, id) in raw {
            let piece_str = String::from_utf8_lossy(w).into_owned();
            let is_unk = id == self.unk_scanned;
            if is_unk && self.byte_fallback {
                // Decomposes the unknown piece into one piece per UTF-8 byte.
                for &b in w {
                    let byte_id = self.byte_to_id[b as usize];
                    if byte_id >= 0 {
                        out.push(OutPiece {
                            id: byte_id,
                            piece: format!("<0x{b:02X}>"),
                        });
                    } else {
                        out.push(OutPiece {
                            id: self.unk_scanned,
                            piece: self.texts[self.unk_scanned.max(0) as usize].clone(),
                        });
                    }
                }
            } else if is_prev_unk && is_unk {
                // Merge into the previous unknown piece (id unchanged).
                let last = out.last_mut().expect("prev unk implies non-empty out");
                last.piece.push_str(&piece_str);
            } else {
                out.push(OutPiece {
                    id,
                    piece: piece_str,
                });
            }
            is_prev_unk = is_unk;
        }
        out
    }
}

/// `PieceToByte`: `<0xXX>` -> byte value.
fn piece_to_byte(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() == 6 && &b[0..3] == b"<0x" && b[5] == b'>' {
        return u8::from_str_radix(std::str::from_utf8(&b[3..5]).ok()?, 16).ok();
    }
    None
}

fn parse_piece(pb: &[u8]) -> Result<(String, f32, i64)> {
    let mut text = String::new();
    let mut score = 0.0f32;
    let mut kind = TYPE_NORMAL;
    for (fno, v) in wire_fields(pb)? {
        match fno {
            1 => {
                let raw = v
                    .as_bytes()
                    .ok_or_else(|| Error::BadModel("piece string not length-delimited".into()))?;
                text = String::from_utf8(raw.to_vec())
                    .map_err(|e| Error::BadModel(format!("piece not UTF-8: {e}")))?;
            }
            2 => score = v.as_f32().unwrap_or(0.0),
            3 => kind = v.as_varint().unwrap_or(TYPE_NORMAL as u64) as i64,
            _ => {}
        }
    }
    if score.is_nan() || score.is_infinite() {
        return Err(Error::BadModel("piece score is NaN or Inf".into()));
    }
    Ok((text, score, kind))
}
