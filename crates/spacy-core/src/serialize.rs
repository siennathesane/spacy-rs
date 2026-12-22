//! Port of `Doc.to_bytes`/`Doc.from_bytes` (`spacy/tokens/doc.pyx`
//! `to_dict`/`from_dict` via `util.to_dict`) and `DocBin`
//! (`spacy/tokens/_serialize.py`, spaCy v3.8.21).
//!
//! ## `Doc.to_bytes` wire format
//!
//! `srsly.msgpack_dumps(to_dict())` — a msgpack map with keys in exactly
//! this order (util.to_dict over the `serializers` dict):
//!
//! | key                  | value                                                            |
//! |----------------------|------------------------------------------------------------------|
//! | `"text"`             | msgpack str — `doc.text` (UTF-8, char-sliced on decode)          |
//! | `"array_head"`       | msgpack array of 15 ints: `[LENGTH, SPACY, ORTH, NORM, TAG, HEAD, DEP, ENT_IOB, ENT_TYPE, ENT_KB_ID, ENT_ID, LEMMA, MORPH, POS, SENT_START]` (`Doc._get_array_attrs`) |
//! | `"array_body"`       | srsly numpy map of a `(n, 15)` C-order `<u8` uint64 array (`doc.to_array(array_head)`; the HEAD column holds RELATIVE offsets, SENT_START holds -1/0/1 two's-complement) |
//! | `"sentiment"`        | msgpack f64 (always present; 0.0 here — no sentiment pipe)       |
//! | `"tensor"`           | srsly numpy map of an empty `(0,)` `<f4` float32 array (the Rust Doc carries no tensor — pipeline tensors live in spacy-pipeline) |
//! | `"cats"`             | msgpack map str → f64                                            |
//! | `"spans"`            | msgpack bin of `doc.spans.to_bytes()` (SpanGroups format)        |
//! | `"strings"`          | msgpack array of str (Python: a set — content-equal, unordered; Rust writes first-occurrence order) |
//! | `"has_unknown_spaces"`| msgpack bool (always false in this port)                         |
//! | `"user_data_keys"`   | msgpack bin of the packed tuple of user_data keys (only when `doc.user_data` is non-empty) |
//! | `"user_data_values"` | msgpack bin of the packed tuple of user_data values (same condition) |
//!
//! The numpy map is `{bin b"nd": true, bin b"type": str "<u8", bin b"kind":
//! bin b"", bin b"shape": [n, 15], bin b"data": bin(payload)}` —
//! `srsly/msgpack/_msgpack_numpy.py::encode_numpy` with `use_bin_type=True`
//! (bytes/memoryview keys and payloads are msgpack bin; the dtype string is
//! a msgpack str).
//!
//! `from_bytes` reverses this exactly like `Doc.from_dict`: rebuild the doc
//! by slicing `text` by the LENGTH column (characters) and pushing
//! `(word, spaces)` (push_back), then apply the annotation columns
//! `array_body[:, 2:]` against `array_head[2:]` (from_array:
//! `Token.set_struct_attr` per column — ORTH is a silent no-op; HEAD values
//! are relative and converted to absolute with E190 bounds checks;
//! ENT_IOB values are validated 0..3 (E982); MORPH values are registered in
//! the morphology table and stored verbatim), then `set_children_from_heads`
//! when the DEP column has any non-zero value. Loading into a non-empty doc
//! is E033.
//!
//! ## `DocBin` wire format (v3 `.spacy` files)
//!
//! `zlib.compress(srsly.msgpack_dumps(msg))` where the map has keys in this
//! order: `"version"` (str "0.1"), `"attrs"` (array of attr-id ints, ORTH
//! first), `"tokens"` (bin — RAW little-endian uint64 rows, NOT a numpy
//! map), `"spaces"` (bin — raw uint8 0/1 per token), `"lengths"` (bin —
//! raw int32 LE per doc), `"strings"` (sorted array of str), `"cats"`
//! (array of per-doc maps), `"flags"` (array of per-doc maps with the key
//! `"has_unknown_spaces"`), `"span_groups"` (array of per-doc SpanGroups
//! bins), plus `"user_data"` (array of per-doc msgpack bins/nils) when
//! `store_user_data=True`. `from_bytes` reshapes `tokens` to
//! `(total // len(attrs), len(attrs))` and unflattens by `lengths`.

use std::io::Read as _;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;

use crate::doc::Doc;
use crate::extensions::{ExtValue, UserKey};
use crate::msgpack::{self, Value};
use crate::vocab::Vocab;
use crate::{Error, Result};
use spacy_strings::HashT;

// spacy/attrs.pyx IDS (symbol table values; resolved from the vendored
// build at porting time).
pub const ID: HashT = 64;
pub const ORTH: HashT = 65;
pub const LOWER: HashT = 66;
pub const NORM: HashT = 67;
pub const SHAPE: HashT = 68;
pub const PREFIX: HashT = 69;
pub const SUFFIX: HashT = 70;
pub const LENGTH: HashT = 71;
pub const LEMMA: HashT = 73;
pub const POS: HashT = 74;
pub const TAG: HashT = 75;
pub const DEP: HashT = 76;
pub const ENT_IOB: HashT = 77;
pub const ENT_TYPE: HashT = 78;
pub const HEAD: HashT = 79;
pub const SENT_START: HashT = 80;
pub const SPACY: HashT = 81;
pub const LANG: HashT = 83;
pub const ENT_KB_ID: HashT = 452;
pub const MORPH: HashT = 453;
pub const ENT_ID: HashT = 454;
pub const IDX: HashT = 455;

/// `DOCBIN_ALL_ATTRS` (doc.pyx) — the default `DocBin` attrs and the
/// `Doc.to_bytes` `array_head` tail.
pub const DOCBIN_ALL_ATTRS: [HashT; 13] = [
    ORTH, NORM, TAG, HEAD, DEP, ENT_IOB, ENT_TYPE, ENT_KB_ID, ENT_ID, LEMMA, MORPH, POS, SENT_START,
];

/// `Doc._get_array_attrs()`: `(LENGTH, SPACY)` + `DOCBIN_ALL_ATTRS`.
pub const ARRAY_HEAD: [HashT; 15] = [
    LENGTH, SPACY, ORTH, NORM, TAG, HEAD, DEP, ENT_IOB, ENT_TYPE, ENT_KB_ID, ENT_ID, LEMMA, MORPH,
    POS, SENT_START,
];

/// `intify_attr` for the attr names DocBin accepts (plus the lexeme-backed
/// extras that `get_token_attr` resolves through the lexeme). Flag attrs
/// (ids < 64) are the symbol-table values.
pub fn attr_id_by_name(name: &str) -> Option<HashT> {
    Some(match name {
        "ID" => ID,
        "ORTH" => ORTH,
        "LOWER" => LOWER,
        "NORM" => NORM,
        "SHAPE" => SHAPE,
        "PREFIX" => PREFIX,
        "SUFFIX" => SUFFIX,
        "LENGTH" => LENGTH,
        "LEMMA" => LEMMA,
        "POS" => POS,
        "TAG" => TAG,
        "DEP" => DEP,
        "ENT_IOB" => ENT_IOB,
        "ENT_TYPE" => ENT_TYPE,
        "ENT_ID" => ENT_ID,
        "ENT_KB_ID" => ENT_KB_ID,
        "HEAD" => HEAD,
        "SENT_START" => SENT_START,
        "SPACY" => SPACY,
        "LANG" => LANG,
        "MORPH" => MORPH,
        "IDX" => IDX,
        "IS_ALPHA" => 1,
        "IS_ASCII" => 2,
        "IS_DIGIT" => 3,
        "IS_LOWER" => 4,
        "IS_PUNCT" => 5,
        "IS_SPACE" => 6,
        "IS_TITLE" => 7,
        "IS_UPPER" => 8,
        "LIKE_URL" => 9,
        "LIKE_NUM" => 10,
        "LIKE_EMAIL" => 11,
        "IS_STOP" => 12,
        "IS_OOV" | "IS_OOV_DEPRECATED" => 13,
        "IS_BRACKET" => 14,
        "IS_QUOTE" => 15,
        "IS_LEFT_PUNCT" => 16,
        "IS_RIGHT_PUNCT" => 17,
        "IS_CURRENCY" => 18,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Doc.to_array (doc.pyx get_token_attr over an attr-id list)
// ---------------------------------------------------------------------------

/// `Lexeme.get_struct_attr(lex, attr)` + the flag getters (lexeme.pxd).
fn lexeme_attr(doc: &Doc, i: usize, attr: HashT) -> Option<HashT> {
    let lex = doc.vocab.get_by_orth(doc.words[i]);
    Some(match attr {
        ID => lex.rank,
        ORTH => lex.orth,
        LOWER => lex.lower,
        NORM => lex.norm,
        SHAPE => lex.shape,
        PREFIX => lex.prefix,
        SUFFIX => lex.suffix,
        LENGTH => lex.length as u64 as HashT,
        LANG => lex.lang,
        1 => lex.flags.is_alpha as HashT,
        2 => lex.flags.is_ascii as HashT,
        3 => lex.flags.is_digit as HashT,
        4 => lex.flags.is_lower as HashT,
        5 => lex.flags.is_punct as HashT,
        6 => lex.flags.is_space as HashT,
        7 => lex.flags.is_title as HashT,
        8 => lex.flags.is_upper as HashT,
        9 => lex.flags.like_url as HashT,
        10 => lex.flags.like_num as HashT,
        11 => lex.flags.like_email as HashT,
        12 => lex.flags.is_stop as HashT,
        13 => lex.flags.is_oov as HashT,
        14 => lex.flags.is_bracket as HashT,
        15 => lex.flags.is_quote as HashT,
        16 => lex.flags.is_left_punct as HashT,
        17 => lex.flags.is_right_punct as HashT,
        18 => lex.flags.is_currency as HashT,
        _ => return None,
    })
}

/// Port of `get_token_attr(&self.c[i], attr)` (doc.pyx). Unknown attr ids
/// error like the E983 path of `to_array` (a KeyError on the IDS dict at
/// name-resolution time in Python).
pub fn token_attr(doc: &Doc, i: usize, attr: HashT) -> Result<HashT> {
    Ok(match attr {
        LEMMA => doc.lemmas[i],
        // get_token_attr: token.norm if set else lex.norm
        NORM => {
            if doc.norms_override[i] != 0 {
                doc.norms_override[i]
            } else {
                doc.vocab.get_by_orth(doc.words[i]).norm
            }
        }
        POS => doc.pos[i],
        TAG => doc.tags[i],
        MORPH => doc.morphs[i],
        DEP => doc.deps[i],
        // TokenC.head is the RELATIVE offset (Token.head resolves
        // doc[i + head]); the identity-initialized heads give 0.
        HEAD => (doc.heads[i] as isize - i as isize) as i64 as u64 as HashT,
        SENT_START => doc.sent_start[i] as i64 as u64 as HashT,
        SPACY => doc.spaces[i] as HashT,
        ENT_IOB => doc.ent_iob[i] as HashT,
        ENT_TYPE => doc.ent_type[i],
        ENT_ID => 0, // no entity-linking state in this port
        ENT_KB_ID => doc.ent_kb_id[i],
        IDX => doc.idx[i] as HashT,
        other => lexeme_attr(doc, i, other).ok_or_else(|| {
            Error::Other(format!(
                "E983: Invalid key for 'attrs': {other}. Available keys: spacy.attrs.IDS"
            ))
        })?,
    })
}

/// Port of `Doc.to_array(attrs)`: an (n, attrs.len()) row-major matrix of
/// u64 attribute values (numpy uint64 C-order in Python).
pub fn to_array(doc: &Doc, attrs: &[HashT]) -> Result<Vec<Vec<u64>>> {
    let mut rows = Vec::with_capacity(doc.len());
    for i in 0..doc.len() {
        let mut row = Vec::with_capacity(attrs.len());
        for &attr in attrs {
            row.push(token_attr(doc, i, attr)? as u64);
        }
        rows.push(row);
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// user_data <-> msgpack
// ---------------------------------------------------------------------------

/// Encode user_data for `Doc.to_bytes`: returns
/// `(packed keys tuple, packed values tuple)` (doc.pyx to_dict: two msgpack
/// blobs of the zip of keys and values).
pub(crate) fn user_data_to_msgpack(user_data: &[(UserKey, ExtValue)]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut keys = Vec::new();
    msgpack::write_array_len(&mut keys, user_data.len());
    for (k, _) in user_data {
        // ("._.", name, start, end) tuple -> msgpack array with nils
        msgpack::write_array_len(&mut keys, 4);
        msgpack::write_str(&mut keys, &k.data_type);
        msgpack::write_str(&mut keys, &k.name);
        match k.start {
            Some(v) => msgpack::write_uint(&mut keys, v as u64),
            None => msgpack::write_nil(&mut keys),
        }
        match k.end {
            Some(v) => msgpack::write_uint(&mut keys, v as u64),
            None => msgpack::write_nil(&mut keys),
        }
    }
    let mut values = Vec::new();
    msgpack::write_array_len(&mut values, user_data.len());
    for (_, v) in user_data {
        write_ext_value(&mut values, v)?;
    }
    Ok((keys, values))
}

/// Encode an `ExtValue` (the msgpack-serializable subset; Python would
/// likewise fail on arbitrary objects with TypeError).
fn write_ext_value(buf: &mut Vec<u8>, v: &ExtValue) -> Result<()> {
    match v {
        ExtValue::None => msgpack::write_nil(buf),
        ExtValue::Int(i) => msgpack::write_int(buf, *i),
        ExtValue::Float(f) => msgpack::write_f64(buf, *f),
        ExtValue::Bool(b) => msgpack::write_bool(buf, *b),
        ExtValue::Str(s) => msgpack::write_str(buf, s),
        ExtValue::List(items) => {
            msgpack::write_array_len(buf, items.len());
            for item in items {
                write_ext_value(buf, item)?;
            }
        }
        ExtValue::Bytes(b) => msgpack::write_bin(buf, b),
        ExtValue::Span(_) | ExtValue::Token(_) | ExtValue::Doc(_) | ExtValue::Any(_) => {
            return Err(Error::Other(
                "E138: extension value is not msgpack-serializable (Span/Token/Doc/Any payload)".into(),
            ));
        }
    }
    Ok(())
}

fn ext_value_from_msgpack(v: &Value) -> ExtValue {
    match v {
        Value::Nil => ExtValue::None,
        Value::Bool(b) => ExtValue::Bool(*b),
        Value::Int(i) => ExtValue::Int(*i),
        Value::UInt(u) => match i64::try_from(*u) {
            Ok(i) => ExtValue::Int(i),
            Err(_) => ExtValue::Float(*u as f64),
        },
        Value::F64(f) => ExtValue::Float(*f),
        Value::Str(s) => ExtValue::Str(s.clone()),
        Value::Bin(b) => ExtValue::Bytes(b.clone()),
        Value::Array(items) => ExtValue::List(items.iter().map(ext_value_from_msgpack).collect()),
        Value::Map(_) => ExtValue::None,
    }
}

fn user_key_from_msgpack(v: Value) -> Result<UserKey> {
    let Value::Array(items) = v else {
        return Err(Error::Other("E150: user_data key is not an array".into()));
    };
    if items.len() != 4 {
        return Err(Error::Other(format!(
            "E150: user_data key has {} elements, expected 4",
            items.len()
        )));
    }
    let data_type = items[0]
        .as_str()
        .ok_or_else(|| Error::Other("E150: user_data key data_type is not a string".into()))?;
    let name = items[1]
        .as_str()
        .ok_or_else(|| Error::Other("E150: user_data key name is not a string".into()))?;
    let start = match &items[2] {
        Value::Nil => None,
        other => Some(other.as_u64().unwrap_or(0) as usize),
    };
    let end = match &items[3] {
        Value::Nil => None,
        other => Some(other.as_u64().unwrap_or(0) as usize),
    };
    Ok(UserKey {
        data_type: data_type.to_string(),
        name: name.to_string(),
        start,
        end,
    })
}

// ---------------------------------------------------------------------------
// Doc.to_bytes / from_bytes
// ---------------------------------------------------------------------------

impl Doc {
    /// Port of `Doc.to_array(array_head)` as used by `to_bytes`.
    pub fn to_array_head_body(&self) -> Result<Vec<Vec<u64>>> {
        to_array(self, &ARRAY_HEAD)
    }

    /// Port of `Doc.to_bytes` (`srsly.msgpack_dumps(self.to_dict())`). The
    /// `exclude` options are not modeled: user_data is written when
    /// non-empty (like the default `to_bytes()`), hooks are never
    /// serialized, and `tensor` is always the empty `(0,)` f32 array.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let array_body = self.to_array_head_body()?;

        // strings set (doc.pyx to_dict): tag/lemma/morph/dep/ent_type/
        // ent_kb_id/ent_id/norm per token, then span label/kb_id/id.
        let mut strings: Vec<String> = Vec::new();
        let push_unique = |s: String, strings: &mut Vec<String>| {
            if !strings.contains(&s) {
                strings.push(s);
            }
        };
        for i in 0..self.len() {
            let t = self.token(i);
            push_unique(t.tag_().to_string(), &mut strings);
            push_unique(t.lemma_().to_string(), &mut strings);
            push_unique(t.morph_(), &mut strings);
            push_unique(t.dep_().to_string(), &mut strings);
            push_unique(t.ent_type_().to_string(), &mut strings);
            push_unique(t.ent_kb_id_().to_string(), &mut strings);
            push_unique(String::new(), &mut strings); // ent_id_ (always "")
            push_unique(t.norm_(), &mut strings);
        }
        for (_, group) in self.spans.iter() {
            for span in group.iter() {
                push_unique(
                    self.vocab.strings.get(span.label).unwrap_or("").to_string(),
                    &mut strings,
                );
                if self.vocab.strings.get(span.kb_id).is_some() {
                    push_unique(
                        self.vocab.strings.get(span.kb_id).unwrap_or("").to_string(),
                        &mut strings,
                    );
                }
                if self.vocab.strings.get(span.id).is_some() {
                    push_unique(
                        self.vocab.strings.get(span.id).unwrap_or("").to_string(),
                        &mut strings,
                    );
                }
            }
        }
        // NOTE: Python's "strings" is a SET (unordered iteration); this port
        // emits first-occurrence order. Content equality is the parity
        // contract (asserted modulo order in the differential tests).

        // array_body numpy payload (C-order little-endian uint64)
        let mut body_bytes = Vec::with_capacity(array_body.len() * ARRAY_HEAD.len() * 8);
        for row in &array_body {
            for v in row {
                body_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut head_bytes = Vec::new();
        msgpack::write_array_len(&mut head_bytes, ARRAY_HEAD.len());
        for a in ARRAY_HEAD {
            msgpack::write_uint(&mut head_bytes, a as u64);
        }

        let mut payload =
            Vec::with_capacity(96 + array_body.len() * ARRAY_HEAD.len() * 8);
        msgpack::write_map_len(&mut payload, if self.user_data.is_empty() { 9 } else { 11 });
        msgpack::write_str(&mut payload, "text");
        msgpack::write_str(&mut payload, &self.text);
        msgpack::write_str(&mut payload, "array_head");
        payload.extend_from_slice(&head_bytes);
        msgpack::write_str(&mut payload, "array_body");
        msgpack::write_ndarray(&mut payload, "<u8", &[self.len(), ARRAY_HEAD.len()], &body_bytes);
        msgpack::write_str(&mut payload, "sentiment");
        msgpack::write_f64(&mut payload, 0.0);
        msgpack::write_str(&mut payload, "tensor");
        // numpy.zeros((0,), dtype="float32") — the empty tensor
        msgpack::write_ndarray(&mut payload, "<f4", &[0], &[]);
        msgpack::write_str(&mut payload, "cats");
        // sorted for determinism (Python dict order is insertion order;
        // content parity is what the differential tests assert)
        let mut cats: Vec<(&String, &f64)> = self.cats.iter().collect();
        cats.sort_by(|a, b| a.0.cmp(b.0));
        msgpack::write_map_len(&mut payload, cats.len());
        for (k, v) in cats {
            msgpack::write_str(&mut payload, k);
            msgpack::write_f64(&mut payload, *v);
        }
        msgpack::write_str(&mut payload, "spans");
        let spans_bytes = self.spans.to_bytes();
        msgpack::write_bin(&mut payload, &spans_bytes);
        msgpack::write_str(&mut payload, "strings");
        msgpack::write_array_len(&mut payload, strings.len());
        for s in &strings {
            msgpack::write_str(&mut payload, s);
        }
        msgpack::write_str(&mut payload, "has_unknown_spaces");
        msgpack::write_bool(&mut payload, false);
        if !self.user_data.is_empty() {
            let (keys, values) = user_data_to_msgpack(&self.user_data)?;
            msgpack::write_str(&mut payload, "user_data_keys");
            msgpack::write_bin(&mut payload, &keys);
            msgpack::write_str(&mut payload, "user_data_values");
            msgpack::write_bin(&mut payload, &values);
        }
        Ok(payload)
    }

    /// Port of `Doc.from_bytes` (class-style entry point: builds the empty
    /// doc and loads into it, so E033 can never fire).
    pub fn from_bytes(vocab: &Arc<Vocab>, bytes_data: &[u8]) -> Result<Doc> {
        let mut doc = Doc::from_words_spaces(vocab, &[], &[]);
        doc.load_bytes(bytes_data)?;
        Ok(doc)
    }

    /// Port of the `doc.from_bytes(data)` method: load into an EXISTING
    /// (empty) doc. Non-empty docs raise E033 like doc.pyx.
    pub fn load_bytes(&mut self, bytes_data: &[u8]) -> Result<()> {
        if self.len() != 0 {
            return Err(Error::Other(format!(
                "E033: Cannot load into non-empty Doc of length {}.",
                self.len()
            )));
        }
        let msg = msgpack::decode(bytes_data)?;
        self.load_dict(&msg)
    }

    /// Port of `Doc.from_dict` (sentiment/tensor have no Rust fields and are
    /// ignored like Python ignores absent keys).
    pub fn load_dict(&mut self, msg: &Value) -> Result<()> {
        // user_data first (from_dict order)
        if let (Some(keys), Some(values)) = (
            msg.map_get_str("user_data_keys"),
            msg.map_get_str("user_data_values"),
        ) {
            let Value::Bin(keys_bytes) = keys else {
                return Err(Error::Other("E150: user_data_keys is not bytes".into()));
            };
            let Value::Bin(values_bytes) = values else {
                return Err(Error::Other("E150: user_data_values is not bytes".into()));
            };
            let keys = msgpack::decode(keys_bytes)?;
            let values = msgpack::decode(values_bytes)?;
            let Value::Array(keys) = keys else {
                return Err(Error::Other("E150: user_data_keys is not an array".into()));
            };
            let Value::Array(values) = values else {
                return Err(Error::Other("E150: user_data_values is not an array".into()));
            };
            let mut user_data = std::mem::take(&mut self.user_data);
            for (k, v) in keys.into_iter().zip(values.into_iter()) {
                user_data.push((user_key_from_msgpack(k)?, ext_value_from_msgpack(&v)));
            }
            self.user_data = user_data;
        }
        if let Some(strings) = msg.map_get_str("strings") {
            if let Some(items) = strings.as_array() {
                for s in items {
                    if let Value::Str(s) = s {
                        self.vocab.strings.add(s);
                    }
                }
            }
        }
        // has_unknown_spaces: no field in the port (always false); ignored.

        let text = msg
            .map_get_str("text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Other("E150: doc bytes missing 'text'".into()))?;
        let body = msg
            .map_get_str("array_body")
            .ok_or_else(|| Error::Other("E150: doc bytes missing 'array_body'".into()))?;
        let (type_str, shape, data) = msgpack::decode_ndarray(body)?;
        if shape.len() != 2 {
            return Err(Error::Other(format!(
                "E150: array_body shape {shape:?} is not 2-D"
            )));
        }
        let rows = msgpack::uint64_rows(&data, &type_str, &shape)?;
        let head: Vec<HashT> = match msg.map_get_str("array_head") {
            Some(v) => match v.as_array() {
                Some(items) => items
                    .iter()
                    .map(|a| a.as_u64().unwrap_or(0) as HashT)
                    .collect(),
                None => ARRAY_HEAD.to_vec(),
            },
            None => ARRAY_HEAD.to_vec(),
        };
        if head.len() != 15 {
            return Err(Error::Other(format!(
                "E150: array_head has {} entries, expected 15",
                head.len()
            )));
        }

        // push_back loop (from_dict): slice text by the LENGTH column
        // (character offsets), spaces from the SPACY column.
        let text_chars: Vec<char> = text.chars().collect();
        let mut word_strings: Vec<String> = Vec::with_capacity(rows.len());
        let mut space_flags: Vec<bool> = Vec::with_capacity(rows.len());
        let mut start = 0usize;
        for row in &rows {
            let len = row[0] as usize;
            let has_space = row[1] != 0;
            let end = start + len;
            let word: String = text_chars
                .get(start..end.min(text_chars.len()))
                .unwrap_or(&[])
                .iter()
                .collect();
            if word.is_empty() {
                // push_back raises E031 on an empty-string token
                return Err(Error::Other(format!(
                    "E031: Invalid token: empty string ('') at position {}.",
                    word_strings.len()
                )));
            }
            word_strings.push(word);
            space_flags.push(has_space);
            start = end + if has_space { 1 } else { 0 };
        }
        let words: Vec<&str> = word_strings.iter().map(|s| s.as_str()).collect();
        let hooks = std::mem::take(&mut self.hooks);
        let user_data = std::mem::take(&mut self.user_data);
        let cats = std::mem::take(&mut self.cats);
        let built = Doc::from_words_spaces(&self.vocab, &words, &space_flags);
        *self = built;
        self.hooks = hooks;
        self.user_data = user_data;
        self.cats = cats;

        // cats (from_dict reads them before the text loop; the Rust rebuild
        // replaces the struct, so they are applied after it)
        if let Some(cats) = msg.map_get_str("cats") {
            if let Some(entries) = cats.as_map() {
                for (k, v) in entries {
                    let Value::Str(k) = k else { continue };
                    self.cats.insert(k.clone(), v.as_f64().unwrap_or(0.0));
                }
            }
        }
        // from_array(array_head[2:], array_body[:, 2:])
        self.apply_attr_columns(&head[2..], &rows, 2)?;
        // spans: present -> load; absent -> clear (from_dict)
        match msg.map_get_str("spans") {
            Some(Value::Bin(bytes)) => self.spans.from_bytes(bytes)?,
            Some(_) => return Err(Error::Other("E150: doc 'spans' is not bytes".into())),
            None => self.spans.clear(),
        }
        Ok(())
    }

    /// Port of `Doc.from_array(attrs, array)` (the annotation application
    /// half). `rows` are full array_body rows; `col_offset` selects the
    /// column matching `attrs[0]`.
    pub fn apply_attr_columns(
        &mut self,
        attrs: &[HashT],
        rows: &[Vec<u64>],
        col_offset: usize,
    ) -> Result<()> {
        let length = rows.len();
        if length != self.len() {
            return Err(Error::Other(format!(
                "E971: Found incompatible lengths in `Doc.from_array`: {length} for the current Doc."
            )));
        }
        // E190 pre-check: all heads within document bounds
        if let Some(head_col) = attrs.iter().position(|&a| a == HEAD) {
            for (i, row) in rows.iter().enumerate() {
                let rel = row[col_offset + head_col] as i64;
                let abs = rel + i as i64;
                if abs < 0 || abs >= length as i64 {
                    return Err(Error::Other(format!(
                        "E190: Token head out of range in `Doc.from_array()` for token index {i}. Got relative head {rel}, abs head {abs} for doc of length {length}."
                    )));
                }
            }
        }
        // E982 pre-check: ENT_IOB within 0..len(iob_strings)
        if let Some(iob_col) = attrs.iter().position(|&a| a == ENT_IOB) {
            for row in rows.iter() {
                let v = row[col_offset + iob_col];
                if v > 3 {
                    return Err(Error::Other(format!(
                        "E982: The `Token.ent_iob` attribute should be an integer indexing into ['', 'I', 'O', 'B'], but found {v}."
                    )));
                }
            }
        }
        let mut any_dep = false;
        for (i, row) in rows.iter().enumerate() {
            for (j, &attr) in attrs.iter().enumerate() {
                let value = row[col_offset + j];
                match attr {
                    // Token.set_struct_attr cases; ORTH is a silent no-op
                    LEMMA => self.lemmas[i] = value as HashT,
                    NORM => self.norms_override[i] = value as HashT,
                    POS => self.pos[i] = value as HashT,
                    TAG => self.tags[i] = value as HashT,
                    MORPH => {
                        // from_array registers the analysis in the
                        // morphology table but stores the RAW value
                        let s = self.vocab.strings.get(value as HashT).unwrap_or("");
                        let _ = self.vocab.morphology.add(&self.vocab.strings, s);
                        self.morphs[i] = value as HashT;
                    }
                    DEP => {
                        self.deps[i] = value as HashT;
                        if value != 0 {
                            any_dep = true;
                        }
                    }
                    HEAD => self.heads[i] = (value as i64 + i as i64) as usize,
                    SPACY => self.spaces[i] = value != 0,
                    ENT_IOB => self.ent_iob[i] = value as u8,
                    ENT_TYPE => self.ent_type[i] = value as HashT,
                    ENT_ID => {} // not modeled (entity linking)
                    ENT_KB_ID => self.ent_kb_id[i] = value as HashT,
                    SENT_START => self.sent_start[i] = value as i64 as i8,
                    ORTH => {}
                    // lexeme attrs are immutable in this port: no-op setter
                    _ => {}
                }
            }
        }
        // "If document is parsed, set children and sentence boundaries"
        if attrs.contains(&HEAD) && attrs.contains(&DEP) && any_dep {
            self.set_children_from_heads();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DocBin
// ---------------------------------------------------------------------------

/// Port of `spacy/tokens/_serialize.py::DocBin` (read/write paths only; the
/// training-only `merge`/`filter`/`merge_bins` helpers are not ported).
pub struct DocBin {
    /// DocBin version marker written to bytes ("0.1"); `from_bytes` accepts
    /// any value and stores what it read.
    pub version: String,
    /// Attribute ids serialized per token (ORTH always first; SPACY dropped
    /// — the Python ctor filters both out of the sorted list).
    pub attrs: Vec<HashT>,
    pub store_user_data: bool,
    /// Per-doc `(n, attrs.len())` rows.
    tokens: Vec<Vec<Vec<u64>>>,
    /// Per-doc space flags (uint8 0/1).
    spaces: Vec<Vec<u8>>,
    /// Per-doc cats.
    cats: Vec<Vec<(String, f64)>>,
    /// Per-doc SpanGroups bytes.
    span_groups: Vec<Vec<u8>>,
    /// Per-doc user_data msgpack maps (when store_user_data).
    user_data: Vec<Option<Vec<u8>>>,
    /// Per-doc `has_unknown_spaces`.
    flags: Vec<bool>,
    /// Unique strings (Python: a set; sorted on write).
    strings: std::collections::BTreeSet<String>,
}

impl DocBin {
    /// `DocBin()` — attrs `DOCBIN_ALL_ATTRS` (sorted, ORTH first).
    pub fn new() -> DocBin {
        let mut ids: Vec<HashT> = DOCBIN_ALL_ATTRS.to_vec();
        ids.sort_unstable();
        let mut attrs: Vec<HashT> = ids.into_iter().filter(|&a| a != ORTH && a != SPACY).collect();
        attrs.insert(0, ORTH);
        DocBin {
            version: "0.1".to_string(),
            attrs,
            store_user_data: false,
            tokens: Vec::new(),
            spaces: Vec::new(),
            cats: Vec::new(),
            span_groups: Vec::new(),
            user_data: Vec::new(),
            flags: Vec::new(),
            strings: std::collections::BTreeSet::new(),
        }
    }

    /// `DocBin(attrs=..., store_user_data=...)`. `attrs` are attr NAMES as
    /// accepted by `intify_attr` (E983 on unknown names). The names are
    /// interned to ids, sorted, ORTH/SPACY dropped, ORTH re-inserted first.
    pub fn with_attrs<'a>(
        attrs: impl IntoIterator<Item = &'a str>,
        store_user_data: bool,
    ) -> Result<DocBin> {
        let mut ids: Vec<HashT> = Vec::new();
        for name in attrs {
            let id = attr_id_by_name(name).ok_or_else(|| {
                Error::Other(format!(
                    "E983: Invalid key for 'attrs': '{name}'. Available keys: spacy.attrs.IDS.keys()"
                ))
            })?;
            ids.push(id);
        }
        ids.sort_unstable();
        let mut attrs: Vec<HashT> =
            ids.into_iter().filter(|&a| a != ORTH && a != SPACY).collect();
        attrs.insert(0, ORTH); // Ensure ORTH is always attrs[0]
        let mut bin = DocBin::new();
        bin.attrs = attrs;
        bin.store_user_data = store_user_data;
        Ok(bin)
    }

    /// `__len__`.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// `DocBin.add(doc)`.
    pub fn add(&mut self, doc: &Doc) -> Result<()> {
        let array = to_array(doc, &self.attrs)?;
        self.tokens.push(array);
        let spaces: Vec<u8> = (0..doc.len()).map(|i| doc.spaces[i] as u8).collect();
        self.spaces.push(spaces);
        self.flags.push(false); // has_unknown_spaces: always false in the port
        for i in 0..doc.len() {
            let t = doc.token(i);
            for s in [
                t.text().to_string(),
                t.tag_().to_string(),
                t.lemma_().to_string(),
                t.norm_(),
                t.morph_(),
                t.dep_().to_string(),
                t.ent_type_().to_string(),
                t.ent_kb_id_().to_string(),
                String::new(), // ent_id_
            ] {
                self.strings.insert(s);
            }
        }
        // sorted for determinism (doc.cats dict order is insertion order)
        let mut cats: Vec<(String, f64)> = doc.cats.iter().map(|(k, v)| (k.clone(), *v)).collect();
        cats.sort_by(|a, b| a.0.cmp(&b.0));
        self.cats.push(cats);
        if self.store_user_data {
            // srsly.msgpack_dumps(doc.user_data): a map keyed by the
            // ("._.", name, start, end) tuples
            let mut buf = Vec::new();
            msgpack::write_map_len(&mut buf, doc.user_data.len());
            for (k, v) in &doc.user_data {
                msgpack::write_array_len(&mut buf, 4);
                msgpack::write_str(&mut buf, &k.data_type);
                msgpack::write_str(&mut buf, &k.name);
                match k.start {
                    Some(s) => msgpack::write_uint(&mut buf, s as u64),
                    None => msgpack::write_nil(&mut buf),
                }
                match k.end {
                    Some(e) => msgpack::write_uint(&mut buf, e as u64),
                    None => msgpack::write_nil(&mut buf),
                }
                write_ext_value(&mut buf, v)?;
            }
            self.user_data.push(Some(buf));
        } else {
            self.user_data.push(None);
        }
        self.span_groups.push(doc.spans.to_bytes());
        for (_, group) in doc.spans.iter() {
            for span in group.iter() {
                self.strings
                    .insert(doc.vocab.strings.get(span.label).unwrap_or("").to_string());
                if doc.vocab.strings.get(span.kb_id).is_some() {
                    self.strings
                        .insert(doc.vocab.strings.get(span.kb_id).unwrap_or("").to_string());
                }
                if doc.vocab.strings.get(span.id).is_some() {
                    self.strings
                        .insert(doc.vocab.strings.get(span.id).unwrap_or("").to_string());
                }
            }
        }
        Ok(())
    }

    /// `DocBin.get_docs(vocab)` — recover all docs (ordered).
    pub fn get_docs(&self, vocab: &Arc<Vocab>) -> Result<Vec<Doc>> {
        // Python interns every string first so hashes resolve by orth
        for s in &self.strings {
            vocab.strings.add(s);
        }
        let orth_col = self
            .attrs
            .iter()
            .position(|&a| a == ORTH)
            .ok_or_else(|| Error::Other("E150: DocBin attrs missing ORTH".into()))?;
        let mut docs = Vec::with_capacity(self.tokens.len());
        for i in 0..self.tokens.len() {
            let unknown_spaces = self.flags.get(i).copied().unwrap_or(false);
            let rows = &self.tokens[i];
            let n = rows.len();
            let mut owned: Vec<String> = Vec::with_capacity(n);
            for row in rows {
                let orth = row[orth_col] as HashT;
                match vocab.strings.get(orth) {
                    Some(s) => owned.push(s.to_string()),
                    None => {
                        return Err(Error::Other(format!(
                            "E150: DocBin token hash {orth} not found in the string store"
                        )));
                    }
                }
            }
            let words: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            // Doc(vocab, words=..., spaces=None) -> has_unknown_spaces=True,
            // spaces all True (doc.pyx __init__)
            let spaces: Vec<bool> = if unknown_spaces {
                vec![true; n]
            } else {
                self.spaces[i].iter().map(|&b| b != 0).collect()
            };
            let mut doc = Doc::from_words_spaces(vocab, &words, &spaces);
            // doc.from_array(self.attrs, tokens)
            doc.apply_attr_columns(&self.attrs, rows, 0)?;
            // doc.cats
            for (k, v) in &self.cats[i] {
                doc.cats.insert(k.clone(), *v);
            }
            // span groups (b'' or empty-list bytes -> clear)
            let group_bytes = self.span_groups.get(i).map(|b| b.as_slice()).unwrap_or(&[]);
            if !group_bytes.is_empty() && group_bytes != [0x90] {
                doc.spans.from_bytes(group_bytes)?;
            } else {
                doc.spans.clear();
            }
            // user data (read regardless of store_user_data, like Python)
            if let Some(Some(bytes)) = self.user_data.get(i) {
                let msg = msgpack::decode(bytes)?;
                if let Some(entries) = msg.as_map() {
                    for (k, v) in entries {
                        let key = user_key_from_msgpack(k.clone())?;
                        doc.user_data.push((key, ext_value_from_msgpack(v)));
                    }
                }
            }
            docs.push(doc);
        }
        Ok(docs)
    }

    /// `DocBin.to_bytes()`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let lengths: Vec<i32> = self.tokens.iter().map(|t| t.len() as i32).collect();
        let mut tokens_bytes = Vec::new();
        for doc_tokens in &self.tokens {
            for row in doc_tokens {
                for v in row {
                    tokens_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut spaces_bytes = Vec::new();
        for doc_spaces in &self.spaces {
            spaces_bytes.extend_from_slice(doc_spaces);
        }
        let mut lengths_bytes = Vec::with_capacity(lengths.len() * 4);
        for l in &lengths {
            lengths_bytes.extend_from_slice(&l.to_le_bytes());
        }

        let mut payload = Vec::new();
        let n_keys = if self.store_user_data { 10 } else { 9 };
        msgpack::write_map_len(&mut payload, n_keys);
        msgpack::write_str(&mut payload, "version");
        msgpack::write_str(&mut payload, &self.version);
        msgpack::write_str(&mut payload, "attrs");
        msgpack::write_array_len(&mut payload, self.attrs.len());
        for a in &self.attrs {
            msgpack::write_uint(&mut payload, *a as u64);
        }
        msgpack::write_str(&mut payload, "tokens");
        msgpack::write_bin(&mut payload, &tokens_bytes);
        msgpack::write_str(&mut payload, "spaces");
        msgpack::write_bin(&mut payload, &spaces_bytes);
        msgpack::write_str(&mut payload, "lengths");
        msgpack::write_bin(&mut payload, &lengths_bytes);
        msgpack::write_str(&mut payload, "strings");
        let strings: Vec<&String> = self.strings.iter().collect();
        msgpack::write_array_len(&mut payload, strings.len());
        for s in strings {
            msgpack::write_str(&mut payload, &s);
        }
        msgpack::write_str(&mut payload, "cats");
        msgpack::write_array_len(&mut payload, self.cats.len());
        for doc_cats in &self.cats {
            msgpack::write_map_len(&mut payload, doc_cats.len());
            for (k, v) in doc_cats {
                msgpack::write_str(&mut payload, k);
                msgpack::write_f64(&mut payload, *v);
            }
        }
        msgpack::write_str(&mut payload, "flags");
        msgpack::write_array_len(&mut payload, self.flags.len());
        for flag in &self.flags {
            msgpack::write_map_len(&mut payload, 1);
            msgpack::write_str(&mut payload, "has_unknown_spaces");
            msgpack::write_bool(&mut payload, *flag);
        }
        msgpack::write_str(&mut payload, "span_groups");
        msgpack::write_array_len(&mut payload, self.span_groups.len());
        for g in &self.span_groups {
            msgpack::write_bin(&mut payload, g);
        }
        if self.store_user_data {
            msgpack::write_str(&mut payload, "user_data");
            msgpack::write_array_len(&mut payload, self.user_data.len());
            for ud in &self.user_data {
                match ud {
                    Some(bytes) => msgpack::write_bin(&mut payload, bytes),
                    None => msgpack::write_nil(&mut payload),
                }
            }
        }
        // zlib.compress(payload) (default level)
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&payload).map_err(Error::Io)?;
        encoder.finish().map_err(Error::Io)
    }

    /// `DocBin.from_bytes(bytes_data)` (builder style: consumes and returns
    /// self, like the Python method).
    pub fn from_bytes(mut self, bytes_data: &[u8]) -> Result<DocBin> {
        let mut decoder = flate2::read::ZlibDecoder::new(bytes_data);
        let mut payload = Vec::new();
        if decoder.read_to_end(&mut payload).is_err() {
            // zlib.error -> E1014
            return Err(Error::Other(
                "E1014: Error loading DocBin data. It doesn't look like the data is in DocBin (.spacy) format. If your data is in spaCy v2's JSON training format, convert it using `python -m spacy convert file.json .`.".into(),
            ));
        }
        let msg = msgpack::decode(&payload)?;
        // The flag is not part of the wire format (Python keeps it on the
        // instance); a container that carries user_data was written with
        // store_user_data=True.
        self.store_user_data = msg.map_get_str("user_data").is_some();
        self.version = msg
            .map_get_str("version")
            .and_then(|v| v.as_str())
            .unwrap_or("0.1")
            .to_string();
        self.attrs = match msg.map_get_str("attrs").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as HashT)
                .collect(),
            None => return Err(Error::Other("E1014: DocBin bytes missing 'attrs'".into())),
        };
        self.strings = match msg.map_get_str("strings").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
            None => Default::default(),
        };
        let lengths_bytes = msg
            .map_get_str("lengths")
            .and_then(|v| v.as_bytes())
            .ok_or_else(|| Error::Other("E1014: DocBin bytes missing 'lengths'".into()))?;
        let lengths = msgpack::int32_flat(lengths_bytes)?;
        let spaces = msg
            .map_get_str("spaces")
            .and_then(|v| v.as_bytes())
            .unwrap_or(&[])
            .to_vec();
        let tokens_bytes = msg
            .map_get_str("tokens")
            .and_then(|v| v.as_bytes())
            .ok_or_else(|| Error::Other("E1014: DocBin bytes missing 'tokens'".into()))?;
        let tokens_flat = msgpack::uint64_flat(tokens_bytes);
        let n_attrs = self.attrs.len();
        if n_attrs == 0 {
            return Err(Error::Other("E1014: DocBin attrs is empty".into()));
        }
        let n_docs = lengths.len();
        let expected_rows: usize = lengths.iter().map(|&l| l.max(0) as usize).sum();
        if tokens_flat.len() < expected_rows * n_attrs {
            return Err(Error::Other(format!(
                "E1014: DocBin token buffer holds {} values, expected {} for {} docs x {} attrs",
                tokens_flat.len(),
                expected_rows * n_attrs,
                n_docs,
                n_attrs
            )));
        }
        self.tokens = Vec::with_capacity(n_docs);
        let mut cursor = 0usize;
        for &len in &lengths {
            let len = len.max(0) as usize;
            let mut rows = Vec::with_capacity(len);
            for _ in 0..len {
                rows.push(tokens_flat[cursor..cursor + n_attrs].to_vec());
                cursor += n_attrs;
            }
            self.tokens.push(rows);
        }
        // unflatten spaces by lengths
        if spaces.len() < expected_rows {
            return Err(Error::Other(format!(
                "E1014: DocBin spaces buffer holds {} bytes, expected {expected_rows}",
                spaces.len()
            )));
        }
        let mut spaces_cursor = 0usize;
        self.spaces = lengths
            .iter()
            .map(|&len| {
                let len = len.max(0) as usize;
                let chunk = spaces[spaces_cursor..spaces_cursor + len].to_vec();
                spaces_cursor += len;
                chunk
            })
            .collect();
        self.cats = match msg.map_get_str("cats").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .map(|doc_cats| {
                    doc_cats
                        .as_map()
                        .map(|entries| {
                            entries
                                .iter()
                                .filter_map(|(k, v)| match k {
                                    Value::Str(k) => Some((k.clone(), v.as_f64().unwrap_or(0.0))),
                                    _ => None,
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect(),
            None => vec![Vec::new(); n_docs],
        };
        self.span_groups = match msg.map_get_str("span_groups").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .map(|v| v.as_bytes().map(|b| b.to_vec()).unwrap_or_default())
                .collect(),
            None => vec![Vec::new(); n_docs],
        };
        self.flags = match msg.map_get_str("flags").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .map(|v| {
                    v.map_get_str("has_unknown_spaces")
                        .map(|b| matches!(b, Value::Bool(true)))
                        .unwrap_or(false)
                })
                .collect(),
            None => vec![false; n_docs],
        };
        self.user_data = match msg.map_get_str("user_data").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .map(|v| v.as_bytes().map(|b| b.to_vec()))
                .collect(),
            None => vec![None; n_docs],
        };
        Ok(self)
    }

    /// `DocBin.to_disk(path)` — a `.spacy` file.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(Error::Io)
    }

    /// `DocBin.from_disk(path)` — load a `.spacy` file.
    pub fn from_disk(path: impl AsRef<Path>) -> Result<DocBin> {
        let bytes = std::fs::read(path).map_err(Error::Io)?;
        DocBin::new().from_bytes(&bytes)
    }
}

impl Default for DocBin {
    fn default() -> DocBin {
        DocBin::new()
    }
}
