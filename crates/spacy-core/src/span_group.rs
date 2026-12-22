//! Port of `spacy/tokens/span_group.pyx` + `spacy/tokens/_dict_proxies.py`
//! (spaCy v3.8.21): named groups of spans stored on `doc.spans`, plus the
//! `SpanGroups` dict-like proxy and its wire format (consumed by `DocBin`
//! and `Doc.to_bytes`).
//!
//! Faithful-port notes:
//! - A SpanGroup stores plain `SpanC` records — NO sorting, NO dedup
//!   (`push_back` on append/extend/setitem).
//! - `__getitem__` returns a copy (field mutations on the returned Span do
//!   not touch the group); fields are only written via `__setitem__`.
//! - `__delitem__(i)` carries spaCy's off-by-one: it erases at `i - 1`
//!   (`self.c.erase(self.c.begin() + i - 1)` in span_group.pyx). The
//!   observable semantics (verified against the vendored build): for
//!   i >= 1 the element at i-1 is removed; for i == 0 the C++ shift drops
//!   the FIRST element. Both are reproduced here.
//! - `to_bytes` is srsly msgpack with `use_bin_type=True`:
//!   `{"name": str, "attrs": {str: value}, "spans": [bin]}` where each span
//!   is `struct.pack(">QQQllll", id, kb_id, label, start, end, start_char,
//!   end_char)` (big-endian; three uint64 attr hashes, four int32 offsets).
//!   numpy array attr values use srsly's numpy map
//!   `{b"nd": True, b"type": "<f4" (str), b"kind": b"" (bin),
//!     b"shape": [dims], b"data": bin}`.
//! - `SpanGroups.to_bytes` serializes as a dict `{group_bytes: [keys...]}`
//!   (a group can be stored under several keys; #10685) and as the empty
//!   ARRAY `[]` when there are no groups.

use spacy_strings::HashT;

use crate::{Error, Result};

/// Port of `SpanC` (`spacy/structs.pxd`): one stored span of a SpanGroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanData {
    /// `SpanC.id` — attr hash of the span's id (`span.id_`).
    pub id: HashT,
    /// `SpanC.start` — token index (inclusive).
    pub start: usize,
    /// `SpanC.end` — token index (exclusive).
    pub end: usize,
    /// `SpanC.start_char` — character offset, fixed at span construction
    /// (span.pyx `__cinit__`: `doc[start].idx` or `len(doc.text)`).
    pub start_char: usize,
    /// `SpanC.end_char` — character offset (exclusive).
    pub end_char: usize,
    /// `SpanC.label` — attr hash (`span.label_`).
    pub label: HashT,
    /// `SpanC.kb_id` — attr hash (`span.kb_id_`).
    pub kb_id: HashT,
}

impl SpanData {
    /// Build from token indices, computing the char offsets exactly like
    /// `Span.__cinit__` (span.pyx 113-117).
    pub fn from_token_range(doc: &crate::Doc, start: usize, end: usize) -> SpanData {
        let start_char = if start < doc.len() {
            doc.idx[start]
        } else {
            doc.text().chars().count()
        };
        let end_char = if start == end {
            start_char
        } else {
            doc.idx[end - 1] + doc.word(end - 1).chars().count()
        };
        SpanData {
            id: 0,
            start,
            end,
            start_char,
            end_char,
            label: 0,
            kb_id: 0,
        }
    }
}

/// An attribute value of `SpanGroup.attrs` (Python: any JSON-serializable
/// value; spancat additionally stores float32 numpy arrays under "scores").
/// Insertion order is preserved (`Python dict`).
#[derive(Debug, Clone, PartialEq)]
pub enum AttrValue {
    Null,
    Bool(bool),
    /// Python int (msgpack int family).
    Int(i64),
    /// Python float (msgpack float64).
    Float(f64),
    Str(String),
    Array(Vec<AttrValue>),
    Map(Vec<(String, AttrValue)>),
    /// Python bytes (msgpack bin).
    Bytes(Vec<u8>),
    /// numpy array (srsly numpy map). Data is f32 payload in C order;
    /// `type_str` is the numpy typestring ("<f4"); `shape` are dims.
    NumpyArray {
        type_str: String,
        shape: Vec<usize>,
        data: Vec<f32>,
    },
}

/// Port of `spacy.tokens.SpanGroup`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpanGroup {
    /// `self.name` (may differ from the key it is stored under in
    /// `doc.spans`; #10685).
    pub name: String,
    /// `self.attrs` — insertion-ordered attribute map.
    pub attrs: Vec<(String, AttrValue)>,
    /// `self.c` — the stored SpanC records.
    pub spans: Vec<SpanData>,
}

impl SpanGroup {
    /// `SpanGroup(doc, name=..., attrs=..., spans=[])` (the doc reference is
    /// implicit in Rust ownership).
    pub fn new(name: impl Into<String>) -> SpanGroup {
        SpanGroup {
            name: name.into(),
            attrs: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// `__len__`.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// `__getitem__(i)` with `_normalize_index` (negative indices OK;
    /// E856 out of bounds).
    pub fn get(&self, i: isize) -> Result<SpanData> {
        let i = self.normalize_index(i)?;
        Ok(self.spans[i])
    }

    /// Iterate the stored spans (`__iter__` yields per-index copies).
    pub fn iter(&self) -> impl Iterator<Item = &SpanData> {
        self.spans.iter()
    }

    /// `__setitem__(i, span)` — the only field-writing path.
    pub fn set(&mut self, i: isize, span: SpanData) -> Result<()> {
        let i = self.normalize_index(i)?;
        self.spans[i] = span;
        Ok(())
    }

    /// `__delitem__(i)` — with spaCy's off-by-one (erases `i - 1`; for
    /// i == 0 the shift drops the first element). See the module docs.
    pub fn del(&mut self, i: isize) -> Result<()> {
        let i = self.normalize_index(i)?;
        if i == 0 {
            // erase(begin() - 1): the vector shift left drops element 0.
            self.spans.remove(0);
        } else {
            self.spans.remove(i - 1);
        }
        Ok(())
    }

    /// `append(span)` — plain push_back (no dedup/sort).
    pub fn append(&mut self, span: SpanData) {
        self.spans.push(span);
    }

    /// `extend(...)` / `+=` for plain span lists.
    pub fn extend(&mut self, spans: impl IntoIterator<Item = SpanData>) {
        self.spans.extend(spans);
    }

    /// `_concat(other_group, inplace=True)` attribute-merge rule: values are
    /// updated only with keys NOT present in self (self wins).
    pub fn concat_group(&mut self, other: &SpanGroup) {
        for (k, v) in &other.attrs {
            if !self.attrs.iter().any(|(ek, _)| ek == k) {
                self.attrs.push((k.clone(), v.clone()));
            }
        }
        self.spans.extend_from_slice(&other.spans);
    }

    /// `has_overlap`: sort by start, then any `span.start < last_end`.
    pub fn has_overlap(&self) -> bool {
        if self.spans.is_empty() {
            return false;
        }
        let mut sorted: Vec<SpanData> = self.spans.clone();
        sorted.sort_by_key(|s| s.start);
        let mut last_end = sorted[0].end;
        for span in &sorted[1..] {
            if span.start < last_end {
                return true;
            }
            last_end = span.end;
        }
        false
    }

    /// `_normalize_index` (span_group.pyx): E856 when out of bounds,
    /// negative indices wrap.
    fn normalize_index(&self, i: isize) -> Result<usize> {
        let length = self.spans.len() as isize;
        if i < -length || i >= length {
            return Err(Error::Other(format!(
                "E856: Error accessing span at position {i}: out of bounds in span group of length {length}."
            )));
        }
        Ok(if i < 0 { (i + length) as usize } else { i as usize })
    }

    /// `to_bytes` (span_group.pyx): msgpack
    /// `{"name": ..., "attrs": ..., "spans": [struct.pack(">QQQllll", ...)]}`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = MpEncoder { buf: &mut out };
        enc.map_len(3);
        enc.str("name");
        enc.str(&self.name);
        enc.str("attrs");
        encode_attrs(&mut enc, &self.attrs);
        enc.str("spans");
        enc.array_len(self.spans.len());
        for span in &self.spans {
            let mut packed = Vec::with_capacity(40);
            packed.extend_from_slice(&(span.id as u64).to_be_bytes());
            packed.extend_from_slice(&(span.kb_id as u64).to_be_bytes());
            packed.extend_from_slice(&(span.label as u64).to_be_bytes());
            packed.extend_from_slice(&(span.start as i32).to_be_bytes());
            packed.extend_from_slice(&(span.end as i32).to_be_bytes());
            packed.extend_from_slice(&(span.start_char as i32).to_be_bytes());
            packed.extend_from_slice(&(span.end_char as i32).to_be_bytes());
            enc.bin(&packed);
        }
        out
    }

    /// `from_bytes` (span_group.pyx): replaces name, attrs and spans.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let msg = mp_decode(bytes)?;
        let Value::Map(entries) = msg else {
            return Err(Error::Other("E150: span group bytes are not a map".into()));
        };
        let mut name = String::new();
        let mut attrs: Vec<(String, AttrValue)> = Vec::new();
        let mut spans = Vec::new();
        for (k, v) in entries {
            match k {
                Value::Str(s) if s == "name" => {
                    if let Value::Str(n) = v {
                        name = n;
                    }
                }
                Value::Str(s) if s == "attrs" => {
                    if let Value::Map(kv) = v {
                        for (ak, av) in kv {
                            let Value::Str(key) = ak else {
                                continue;
                            };
                            attrs.push((key, attr_from_value(av)?));
                        }
                    }
                }
                Value::Str(s) if s == "spans" => {
                    if let Value::Array(items) = v {
                        for item in items {
                            let Value::Bin(raw) = item else {
                                return Err(Error::Other(
                                    "E150: span group entry is not a packed span".into(),
                                ));
                            };
                            if raw.len() != 40 {
                                return Err(Error::Other(format!(
                                    "E150: packed span is {} bytes, expected 40",
                                    raw.len()
                                )));
                            }
                            let be_u64 = |b: &[u8]| u64::from_be_bytes(b.try_into().unwrap());
                            let be_i32 = |b: &[u8]| i32::from_be_bytes(b.try_into().unwrap());
                            spans.push(SpanData {
                                id: be_u64(&raw[0..8]) as HashT,
                                kb_id: be_u64(&raw[8..16]) as HashT,
                                label: be_u64(&raw[16..24]) as HashT,
                                start: be_i32(&raw[24..28]).max(0) as usize,
                                end: be_i32(&raw[28..32]).max(0) as usize,
                                start_char: be_i32(&raw[32..36]).max(0) as usize,
                                end_char: be_i32(&raw[36..40]).max(0) as usize,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        self.name = name;
        self.attrs = attrs;
        self.spans = spans;
        Ok(())
    }

    /// `copy()` bound to the same doc (deep copy of attrs + spans).
    pub fn copy(&self) -> SpanGroup {
        self.clone()
    }
}

/// Port of `spacy.tokens._dict_proxies.SpanGroups`: the insertion-ordered
/// `doc.spans` proxy. Lives on `Doc`; methods mirror the UserDict surface the
/// pipeline uses (`__getitem__`, `__setitem__`, `get`, `setdefault`,
/// `__contains__`, `keys`, `to_bytes`, `from_bytes`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpanGroups {
    pub groups: Vec<(String, SpanGroup)>,
}

impl SpanGroups {
    pub fn new() -> SpanGroups {
        SpanGroups { groups: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.groups.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &SpanGroup> {
        self.groups.iter().map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &SpanGroup)> {
        self.groups.iter().map(|(k, v)| (k, v))
    }

    /// `__contains__`.
    pub fn contains(&self, key: &str) -> bool {
        self.groups.iter().any(|(k, _)| k == key)
    }

    /// `__getitem__` (KeyError analog: None when absent).
    pub fn get(&self, key: &str) -> Option<&SpanGroup> {
        self.groups.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut SpanGroup> {
        self.groups.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// `doc.spans[key] = spans_or_group`. A plain span list is wrapped into a
    /// fresh SpanGroup named `key` (`_make_span_group`); an existing group is
    /// stored AS IS under `key` (its own `name` is kept — #10685).
    pub fn set(&mut self, key: impl Into<String>, value: SpanGroupsValue) {
        let key = key.into();
        match value {
            SpanGroupsValue::Spans(spans) => {
                self.upsert(key.clone(), SpanGroup { name: key, attrs: Vec::new(), spans });
            }
            SpanGroupsValue::Group(group) => {
                self.upsert(key, group);
            }
        }
    }

    /// `setdefault(key)` — create-on-access (empty group named `key`).
    pub fn setdefault(&mut self, key: &str) -> &mut SpanGroup {
        if !self.contains(key) {
            let group = SpanGroup::new(key);
            self.groups.push((key.to_string(), group));
        }
        &mut self.groups.iter_mut().find(|(k, _)| k == key).unwrap().1
    }

    fn upsert(&mut self, key: String, group: SpanGroup) {
        match self.groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => *v = group,
            None => self.groups.push((key, group)),
        }
    }

    /// `__delitem__`.
    pub fn remove(&mut self, key: &str) -> bool {
        let before = self.groups.len();
        self.groups.retain(|(k, _)| k != key);
        self.groups.len() != before
    }

    pub fn clear(&mut self) {
        self.groups.clear();
    }

    /// `SpanGroups.to_bytes`: msgpack dict `{group_bytes: [keys...]}`, or the
    /// empty ARRAY when empty.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = MpEncoder { buf: &mut out };
        if self.groups.is_empty() {
            enc.array_len(0);
            return out;
        }
        // group by serialized value bytes, first-seen order.
        let mut order: Vec<Vec<u8>> = Vec::new();
        let mut map: Vec<(Vec<u8>, Vec<String>)> = Vec::new();
        for (key, group) in &self.groups {
            let bytes = group.to_bytes();
            match map.iter_mut().find(|(b, _)| *b == bytes) {
                Some((_, keys)) => keys.push(key.clone()),
                None => {
                    order.push(bytes.clone());
                    map.push((bytes, vec![key.clone()]));
                }
            }
        }
        enc.map_len(map.len());
        for bytes in order {
            let keys = map.iter().find(|(b, _)| *b == bytes).map(|(_, k)| k).unwrap();
            enc.bin(&bytes);
            enc.array_len(keys.len());
            for k in keys {
                enc.str(k);
            }
        }
        out
    }

    /// `SpanGroups.from_bytes`: backwards-compatible with the empty array,
    /// the list-of-groups format, and the dict format.
    pub fn from_bytes(&mut self, bytes_data: &[u8]) -> Result<()> {
        self.clear();
        // b'' or the serialized empty list -> no groups
        if bytes_data.is_empty() || bytes_data == [0x90] {
            return Ok(());
        }
        let msg = mp_decode(bytes_data)?;
        match msg {
            Value::Array(items) => {
                // 1st version: list of SpanGroup bytes; keyed by group name.
                for value_bytes in items {
                    let Value::Bin(raw) = value_bytes else {
                        return Err(Error::Other("E150: SpanGroups list entry is not bytes".into()));
                    };
                    let mut group = SpanGroup::new("");
                    group.from_bytes(&raw)?;
                    let name = group.name.clone();
                    self.set(name, SpanGroupsValue::Group(group));
                }
                Ok(())
            }
            Value::Map(entries) => {
                for (k, keys) in entries {
                    let Value::Bin(raw) = k else {
                        return Err(Error::Other("E150: SpanGroups map key is not bytes".into()));
                    };
                    let Value::Array(keys) = keys else {
                        return Err(Error::Other("E150: SpanGroups map value is not a list".into()));
                    };
                    let mut group = SpanGroup::new("");
                    group.from_bytes(&raw)?;
                    let mut key_strs = Vec::new();
                    for key in keys {
                        let Value::Str(k) = key else {
                            return Err(Error::Other("E150: SpanGroups key is not a string".into()));
                        };
                        key_strs.push(k);
                    }
                    if key_strs.is_empty() {
                        continue;
                    }
                    // first key owns the group; the rest get copies
                    let first = key_strs.remove(0);
                    self.set(first, SpanGroupsValue::Group(group.clone()));
                    for key in key_strs {
                        self.set(key, SpanGroupsValue::Group(group.clone()));
                    }
                }
                Ok(())
            }
            _ => Err(Error::Other("E150: SpanGroups bytes are not a list or map".into())),
        }
    }
}

/// The `doc.spans[key] = ...` value forms (`SpanGroup | Iterable[Span]`).
#[derive(Debug, Clone, PartialEq)]
pub enum SpanGroupsValue {
    Spans(Vec<SpanData>),
    Group(SpanGroup),
}


// ---------------------------------------------------------------------------
// msgpack encode (srsly.msgpack_dumps semantics: use_bin_type=True)
// ---------------------------------------------------------------------------

struct MpEncoder<'a> {
    buf: &'a mut Vec<u8>,
}

impl MpEncoder<'_> {
    fn map_len(&mut self, n: usize) {
        rmp::encode::write_map_len(self.buf, n as u32).unwrap();
    }

    fn array_len(&mut self, n: usize) {
        rmp::encode::write_array_len(self.buf, n as u32).unwrap();
    }

    fn str(&mut self, s: &str) {
        rmp::encode::write_str(self.buf, s).unwrap();
    }

    fn bin(&mut self, b: &[u8]) {
        rmp::encode::write_bin(self.buf, b).unwrap();
    }

    fn sint(&mut self, v: i64) {
        rmp::encode::write_sint(self.buf, v).unwrap();
    }

    fn f64(&mut self, v: f64) {
        rmp::encode::write_f64(self.buf, v).unwrap();
    }

    fn bool(&mut self, v: bool) {
        rmp::encode::write_bool(self.buf, v).unwrap();
    }

    fn nil(&mut self) {
        rmp::encode::write_nil(self.buf).unwrap();
    }
}

fn encode_attrs(enc: &mut MpEncoder, attrs: &[(String, AttrValue)]) {
    enc.map_len(attrs.len());
    for (k, v) in attrs {
        enc.str(k);
        encode_value(enc, v);
    }
}

fn encode_value(enc: &mut MpEncoder, v: &AttrValue) {
    match v {
        AttrValue::Null => enc.nil(),
        AttrValue::Bool(b) => enc.bool(*b),
        AttrValue::Int(i) => enc.sint(*i),
        AttrValue::Float(f) => enc.f64(*f),
        AttrValue::Str(s) => enc.str(s),
        AttrValue::Array(items) => {
            enc.array_len(items.len());
            for item in items {
                encode_value(enc, item);
            }
        }
        AttrValue::Map(entries) => encode_attrs(enc, entries),
        AttrValue::Bytes(b) => enc.bin(b),
        AttrValue::NumpyArray {
            type_str,
            shape,
            data,
        } => {
            // srsly _msgpack_numpy.encode_numpy: keys are bytes literals;
            // "type" is a str (dtype.str), "kind" is bytes b"".
            enc.map_len(5);
            enc.bin(b"nd");
            enc.bool(true);
            enc.bin(b"type");
            enc.str(type_str);
            enc.bin(b"kind");
            enc.bin(b"");
            enc.bin(b"shape");
            enc.array_len(shape.len());
            for d in shape {
                enc.sint(*d as i64);
            }
            enc.bin(b"data");
            let mut payload = Vec::with_capacity(data.len() * 4);
            for f in data {
                payload.extend_from_slice(&f.to_le_bytes());
            }
            enc.bin(&payload);
        }
    }
}

// ---------------------------------------------------------------------------
// msgpack decode (srsly.msgpack_loads: raw=False, use_list=True)
// ---------------------------------------------------------------------------

/// A decoded msgpack value (the subset srsly's SpanGroup wire format uses).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    F64(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
}

fn mp_decode(data: &[u8]) -> Result<Value> {
    let mut pos = 0usize;
    let v = mp_value(data, &mut pos)?;
    Ok(v)
}

fn mp_value(data: &[u8], pos: &mut usize) -> Result<Value> {
    if *pos >= data.len() {
        return Err(Error::Other("msgpack: truncated input".into()));
    }
    let byte = data[*pos];
    *pos += 1;
    match byte {
        0x00..=0x7f => Ok(Value::Int(byte as i64)),
        0x80..=0x8f => mp_map(data, pos, (byte & 0x0f) as usize),
        0x90..=0x9f => mp_array(data, pos, (byte & 0x0f) as usize),
        0xa0..=0xbf => mp_str(data, pos, (byte & 0x1f) as usize),
        0xc0 => Ok(Value::Nil),
        0xc2 => Ok(Value::Bool(false)),
        0xc3 => Ok(Value::Bool(true)),
        0xc4 => {
            let n = read_u8(data, pos)? as usize;
            mp_bin(data, pos, n)
        }
        0xc5 => {
            let n = read_u16(data, pos)? as usize;
            mp_bin(data, pos, n)
        }
        0xc6 => {
            let n = read_u32(data, pos)? as usize;
            mp_bin(data, pos, n)
        }
        0xca => {
            let b = read_bytes(data, pos, 4)?;
            Ok(Value::F64(f32::from_be_bytes(b.try_into().unwrap()) as f64))
        }
        0xcb => {
            let b = read_bytes(data, pos, 8)?;
            Ok(Value::F64(f64::from_be_bytes(b.try_into().unwrap())))
        }
        0xcc => Ok(Value::Int(read_u8(data, pos)? as i64)),
        0xcd => Ok(Value::Int(read_u16(data, pos)? as i64)),
        0xce => Ok(Value::Int(read_u32(data, pos)? as i64)),
        0xcf => Ok(Value::Int(read_u64(data, pos)? as i64)),
        0xd0 => Ok(Value::Int(read_bytes(data, pos, 1)?[0] as i8 as i64)),
        0xd1 => Ok(Value::Int(i16::from_be_bytes(read_bytes(data, pos, 2)?.try_into().unwrap()) as i64)),
        0xd2 => Ok(Value::Int(i32::from_be_bytes(read_bytes(data, pos, 4)?.try_into().unwrap()) as i64)),
        0xd3 => Ok(Value::Int(i64::from_be_bytes(read_bytes(data, pos, 8)?.try_into().unwrap()))),
        0xd9 => {
            let n = read_u8(data, pos)? as usize;
            mp_str(data, pos, n)
        }
        0xda => {
            let n = read_u16(data, pos)? as usize;
            mp_str(data, pos, n)
        }
        0xdb => {
            let n = read_u32(data, pos)? as usize;
            mp_str(data, pos, n)
        }
        0xdc => {
            let n = read_u16(data, pos)? as usize;
            mp_array(data, pos, n)
        }
        0xdd => {
            let n = read_u32(data, pos)? as usize;
            mp_array(data, pos, n)
        }
        0xde => {
            let n = read_u16(data, pos)? as usize;
            mp_map(data, pos, n)
        }
        0xdf => {
            let n = read_u32(data, pos)? as usize;
            mp_map(data, pos, n)
        }
        0xe0..=0xff => Ok(Value::Int(byte as i8 as i64)),
        other => Err(Error::Other(format!(
            "msgpack: unsupported type byte {other:#04x}"
        ))),
    }
}

fn read_bytes<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    if *pos + n > data.len() {
        return Err(Error::Other("msgpack: truncated input".into()));
    }
    let out = &data[*pos..*pos + n];
    *pos += n;
    Ok(out)
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8> {
    Ok(read_bytes(data, pos, 1)?[0])
}

fn read_u16(data: &[u8], pos: &mut usize) -> Result<u16> {
    Ok(u16::from_be_bytes(read_bytes(data, pos, 2)?.try_into().unwrap()))
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32> {
    Ok(u32::from_be_bytes(read_bytes(data, pos, 4)?.try_into().unwrap()))
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
    Ok(u64::from_be_bytes(read_bytes(data, pos, 8)?.try_into().unwrap()))
}

fn mp_str(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let raw = read_bytes(data, pos, n)?;
    String::from_utf8(raw.to_vec())
        .map(Value::Str)
        .map_err(|_| Error::Other("msgpack: invalid utf-8 in string".into()))
}

fn mp_bin(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    read_bytes(data, pos, n).map(|b| Value::Bin(b.to_vec()))
}

fn mp_array(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let mut items = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        items.push(mp_value(data, pos)?);
    }
    Ok(Value::Array(items))
}

fn mp_map(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let mut entries = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let k = mp_value(data, pos)?;
        let v = mp_value(data, pos)?;
        entries.push((k, v));
    }
    Ok(Value::Map(entries))
}

/// Convert a decoded msgpack value into an `AttrValue`, recognizing the srsly
/// numpy map shape.
fn attr_from_value(v: Value) -> Result<AttrValue> {
    match v {
        Value::Nil => Ok(AttrValue::Null),
        Value::Bool(b) => Ok(AttrValue::Bool(b)),
        Value::Int(i) => Ok(AttrValue::Int(i)),
        Value::F64(f) => Ok(AttrValue::Float(f)),
        Value::Str(s) => Ok(AttrValue::Str(s)),
        Value::Bin(b) => Ok(AttrValue::Bytes(b)),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(attr_from_value(item)?);
            }
            Ok(AttrValue::Array(out))
        }
        Value::Map(entries) => {
            // numpy map: {b"nd": true/false, b"type": str, b"kind": b"",
            // b"shape": [dims], b"data": bin}
            fn get_bin<'a>(entries: &'a [(Value, Value)], key: &[u8]) -> Option<&'a Value> {
                entries
                    .iter()
                    .find(|(k, _)| k == &Value::Bin(key.to_vec()))
                    .map(|(_, v)| v)
            }
            if get_bin(&entries, b"nd").is_some() {
                let nd = matches!(get_bin(&entries, b"nd"), Some(Value::Bool(true)));
                let type_str = match get_bin(&entries, b"type") {
                    Some(Value::Str(s)) => s.clone(),
                    Some(Value::Bin(b)) => String::from_utf8_lossy(&b).to_string(),
                    _ => String::new(),
                };
                if !nd {
                    // scalar numpy: 1 element of the dtype
                    let data = match get_bin(&entries, b"data") {
                        Some(Value::Bin(b)) => b.clone(),
                        _ => Vec::new(),
                    };
                    let (itemsize, type_str) = itemsize_of(&type_str);
                    let mut vals = Vec::new();
                    for chunk in data.chunks(itemsize.max(1)) {
                        vals.push(read_f32_le(chunk, &type_str));
                    }
                    return Ok(AttrValue::NumpyArray { type_str, shape: vec![vals.len()], data: vals });
                }
                let shape: Vec<usize> = match get_bin(&entries, b"shape") {
                    Some(Value::Array(items)) => items
                        .iter()
                        .map(|v| match v {
                            Value::Int(i) => *i.max(&0) as usize,
                            _ => 0,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                let data = match get_bin(&entries, b"data") {
                    Some(Value::Bin(b)) => b.clone(),
                    _ => Vec::new(),
                };
                let (itemsize, type_str) = itemsize_of(&type_str);
                let mut vals = Vec::with_capacity(data.len() / itemsize.max(1));
                for chunk in data.chunks(itemsize.max(1)) {
                    vals.push(read_f32_le(chunk, &type_str));
                }
                Ok(AttrValue::NumpyArray { type_str, shape, data: vals })
            } else {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let key = match k {
                        Value::Str(s) => s,
                        Value::Bin(b) => String::from_utf8_lossy(&b).to_string(),
                        other => format!("{other:?}"),
                    };
                    out.push((key, attr_from_value(v)?));
                }
                Ok(AttrValue::Map(out))
            }
        }
    }
}

/// numpy typestring -> (itemsize, normalized type kept for re-encoding).
fn itemsize_of(type_str: &str) -> (usize, String) {
    let size = type_str
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse::<usize>()
        .unwrap_or(4);
    (size.max(1), type_str.to_string())
}

fn read_f32_le(chunk: &[u8], type_str: &str) -> f32 {
    match chunk.len() {
        4 => f32::from_le_bytes(chunk.try_into().unwrap()),
        8 => f64::from_le_bytes(chunk.try_into().unwrap()) as f32,
        _ if type_str.ends_with('1') => chunk[0] as i8 as f32,
        _ => 0.0,
    }
}
