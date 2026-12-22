//! Port of `dawg_python` (DAWG-Python 0.9): the pure-Python reader for the
//! DAWG (darts-clone) binary format that pymorphy3 2.0.6 uses when the C
//! `DAWG` extension is absent. Only the read paths pymorphy3 exercises are
//! ported:
//!   - `Dictionary` (units array; follow/has_value/value/find)
//!   - `Guide` + `Completer` (key completion, used to enumerate payloads)
//!   - `BytesDAWG.similar_items/similar_keys` with compiled char replaces
//!     (the ё/е and г/ґ fuzzy traversal)
//!   - `RecordDAWG` payload decoding (base64 + big-endian structs)
//!   - `IntCompletionDAWG.find` (P(t|w) conditional prob-dist lookup)
//!
//! Units array and guide are read in the machine's native little-endian
//! order (`array.array("I").fromfile` semantics; dictionaries are shipped
//! little-endian). All word-walking is over UTF-8 bytes, exactly like the
//! Python code which encodes each character before `follow_bytes`.

use std::collections::HashMap;

use crate::Error;
use crate::Result;

const PRECISION_MASK: u32 = 0xFFFF_FFFF;
const IS_LEAF_BIT: u32 = 1 << 31;
const HAS_LEAF_BIT: u32 = 1 << 8;
const EXTENSION_BIT: u32 = 1 << 9;
pub const PAYLOAD_SEPARATOR: u8 = 0x01;

// dawg_python.units helpers -------------------------------------------------

fn unit_has_leaf(unit: u32) -> bool {
    unit & HAS_LEAF_BIT != 0
}

fn unit_value(unit: u32) -> u32 {
    unit & !IS_LEAF_BIT
}

fn unit_label(unit: u32) -> u32 {
    unit & (IS_LEAF_BIT | 0xFF)
}

fn unit_offset(unit: u32) -> u32 {
    let shift = (unit & EXTENSION_BIT) >> 6; // 0 or 1<<3 = 8
    ((unit >> 10) << shift) & PRECISION_MASK
}

/// `DAWG.compile_replaces({'е': 'ё'})`: input char -> list of replacement
/// chars tried in addition to the input char at that position.
pub type CompiledReplaces = HashMap<char, Vec<char>>;

/// Read a `u32` array prefixed by its length (4-byte LE count), as written by
/// `array.array("I").tofile` on little-endian.
fn read_u32_array(bytes: &[u8], pos: &mut usize) -> Result<Vec<u32>> {
    if bytes.len() < *pos + 4 {
        return Err(Error::BadDictionary("truncated DAWG (header)".into()));
    }
    let base_size = u32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]) as usize;
    *pos += 4;
    let end = *pos + base_size * 4;
    if bytes.len() < end {
        return Err(Error::BadDictionary("truncated DAWG (units)".into()));
    }
    let units = bytes[*pos..end]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    *pos = end;
    Ok(units)
}

/// darts-clone double-array units (`dawg_python.wrapper.Dictionary`).
#[derive(Debug, Clone)]
pub struct DawgDictionary {
    units: Vec<u32>,
}

impl DawgDictionary {
    pub const ROOT: usize = 0;

    pub fn read(bytes: &[u8], pos: &mut usize) -> Result<DawgDictionary> {
        Ok(DawgDictionary {
            units: read_u32_array(bytes, pos)?,
        })
    }

    pub fn load(path: &std::path::Path) -> Result<DawgDictionary> {
        let bytes = std::fs::read(path).map_err(Error::Io)?;
        let mut pos = 0usize;
        DawgDictionary::read(&bytes, &mut pos)
    }

    pub fn has_value(&self, index: usize) -> bool {
        unit_has_leaf(self.units[index])
    }

    pub fn value(&self, index: usize) -> u32 {
        let offset = unit_offset(self.units[index]);
        let value_index = (index ^ offset as usize) & PRECISION_MASK as usize;
        unit_value(self.units[value_index])
    }

    /// Follows a transition by a single byte.
    pub fn follow_byte(&self, label: u8, index: usize) -> Option<usize> {
        let offset = unit_offset(self.units[index]);
        let next_index = (index ^ offset as usize ^ label as usize) & PRECISION_MASK as usize;
        if unit_label(self.units[next_index]) != label as u32 {
            return None;
        }
        Some(next_index)
    }

    pub fn follow_bytes(&self, s: &[u8], index: usize) -> Option<usize> {
        let mut index = index;
        for &b in s {
            index = self.follow_byte(b, index)?;
        }
        Some(index)
    }

    /// Follows a whole character's UTF-8 encoding.
    fn follow_char(&self, ch: char, index: usize) -> Option<usize> {
        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf).as_bytes();
        self.follow_bytes(encoded, index)
    }

    /// Exact matching returning the value (`IntDAWG.find`; -1 in Python
    /// becomes None here).
    pub fn find(&self, key: &[u8]) -> Option<u32> {
        let index = self.follow_bytes(key, Self::ROOT)?;
        if !self.has_value(index) {
            return None;
        }
        Some(self.value(index))
    }
}

/// `dawg_python.wrapper.Guide` — completion guide bytes.
#[derive(Debug, Clone)]
pub struct DawgGuide {
    units: Vec<u8>,
}

impl DawgGuide {
    pub const ROOT: usize = 0;

    pub fn read(bytes: &[u8], pos: &mut usize) -> Result<DawgGuide> {
        if bytes.len() < *pos + 4 {
            return Err(Error::BadDictionary("truncated guide (header)".into()));
        }
        let base_size = u32::from_le_bytes([
            bytes[*pos],
            bytes[*pos + 1],
            bytes[*pos + 2],
            bytes[*pos + 3],
        ]) as usize;
        *pos += 4;
        let end = *pos + base_size * 2;
        if bytes.len() < end {
            return Err(Error::BadDictionary("truncated guide (units)".into()));
        }
        let units = bytes[*pos..end].to_vec();
        *pos = end;
        Ok(DawgGuide { units })
    }

    fn child(&self, index: usize) -> u8 {
        self.units[index * 2]
    }

    fn sibling(&self, index: usize) -> u8 {
        self.units[index * 2 + 1]
    }

    fn size(&self) -> usize {
        self.units.len()
    }
}

/// `dawg_python.wrapper.Completer` — enumerates keys (and their values)
/// under a dictionary node, in guide order.
pub struct Completer<'a> {
    dic: &'a DawgDictionary,
    guide: &'a DawgGuide,
    key: Vec<u8>,
    index_stack: Vec<usize>,
    last_index: usize,
}

impl<'a> Completer<'a> {
    pub fn new(dic: &'a DawgDictionary, guide: &'a DawgGuide) -> Completer<'a> {
        Completer {
            dic,
            guide,
            key: Vec::new(),
            index_stack: Vec::new(),
            last_index: DawgDictionary::ROOT,
        }
    }

    pub fn start(&mut self, index: usize, prefix: &[u8]) {
        self.key = prefix.to_vec();
        if self.guide.size() != 0 {
            self.index_stack = vec![index];
            self.last_index = DawgDictionary::ROOT; // dic.ROOT
        } else {
            self.index_stack = Vec::new();
        }
    }

    pub fn value(&self) -> u32 {
        self.dic.value(self.last_index)
    }

    fn follow(&mut self, label: u8, index: usize) -> Option<usize> {
        let next_index = self.dic.follow_byte(label, index)?;
        self.key.push(label);
        self.index_stack.push(next_index);
        Some(next_index)
    }

    fn find_terminal(&mut self, mut index: usize) -> bool {
        while !self.dic.has_value(index) {
            let label = self.guide.child(index);
            index = match self.dic.follow_byte(label, index) {
                Some(i) => i,
                None => return false,
            };
            self.key.push(label);
            self.index_stack.push(index);
        }
        self.last_index = index;
        true
    }

    /// Gets the next key; false when enumeration ends.
    pub fn next_key(&mut self) -> bool {
        if self.index_stack.is_empty() {
            return false;
        }

        let mut index = *self.index_stack.last().unwrap();

        if self.last_index != DawgDictionary::ROOT {
            let child_label = self.guide.child(index);

            if child_label != 0 {
                // Follows a transition to the first child.
                index = match self.follow(child_label, index) {
                    Some(i) => i,
                    None => return false,
                };
            } else {
                loop {
                    let sibling_label = self.guide.sibling(index);
                    // Moves to the previous node.
                    if !self.key.is_empty() {
                        self.key.pop();
                    }
                    self.index_stack.pop();
                    match self.index_stack.last() {
                        None => return false,
                        Some(&top) => {
                            index = top;
                            if sibling_label != 0 {
                                // Follows a transition to the next sibling.
                                index = match self.follow(sibling_label, index) {
                                    Some(i) => i,
                                    None => return false,
                                };
                                break;
                            }
                        }
                    }
                }
            }
        }

        self.find_terminal(index)
    }

    /// Current key (valid after `next_key` returned true).
    pub fn current_key(&self) -> &[u8] {
        &self.key
    }

    /// Enumerate all keys (with values) under `index`, optionally with a
    /// prefix already consumed. Values only make sense when the dictionary
    /// stores terminal values (IntCompletionDAWG).
    pub fn enum_keys(&mut self, index: usize, prefix: &[u8]) -> Vec<(Vec<u8>, u32)> {
        let mut out = Vec::new();
        self.start(index, prefix);
        while self.next_key() {
            out.push((self.key.clone(), self.value()));
        }
        out
    }
}

/// A completion DAWG: dictionary + guide in one file.
#[derive(Debug, Clone)]
pub struct CompletionDawg {
    pub dic: DawgDictionary,
    pub guide: DawgGuide,
}

impl CompletionDawg {
    pub fn load(path: &std::path::Path) -> Result<CompletionDawg> {
        let bytes = std::fs::read(path).map_err(Error::Io)?;
        let mut pos = 0usize;
        let dic = DawgDictionary::read(&bytes, &mut pos)?;
        let guide = DawgGuide::read(&bytes, &mut pos)?;
        Ok(CompletionDawg { dic, guide })
    }

    /// `BytesDAWG._follow_key`: follow the key bytes, then the payload
    /// separator.
    fn follow_key(&self, key: &[u8]) -> Option<usize> {
        let index = self.dic.follow_bytes(key, DawgDictionary::ROOT)?;
        self.dic.follow_bytes(&[PAYLOAD_SEPARATOR], index)
    }

    /// `BytesDAWG._value_for_index`: all base64 payloads under the node.
    fn values_at(&self, index: usize) -> Vec<Vec<u8>> {
        let mut completer = Completer::new(&self.dic, &self.guide);
        completer
            .enum_keys(index, b"")
            .into_iter()
            .map(|(k, _)| base64_decode(&k))
            .collect()
    }

    /// `RecordDAWG.items()`: (key_chars, decoded records) for all payload
    /// variants of `key`, in completer order.
    pub fn record_values<const N: usize>(&self, key: &[char]) -> Vec<(Vec<char>, [u32; N])> {
        let mut bytes_key = Vec::new();
        for &ch in key {
            let mut buf = [0u8; 4];
            bytes_key.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
        let mut out = Vec::new();
        if let Some(index) = self.follow_key(&bytes_key) {
            for payload in self.values_at(index) {
                if let Some(rec) = unpack_be::<N>(&payload) {
                    out.push((key.to_vec(), rec));
                }
            }
        }
        out
    }

    /// `BytesDAWG._similar_items` with compiled char replaces. `unpack`
    /// decodes each payload record.
    pub fn similar_items_with_replaces<T>(
        &self,
        key: &[char],
        replaces: &CompiledReplaces,
        unpack: &dyn Fn(&[u8]) -> Option<T>,
    ) -> Vec<(Vec<char>, Vec<T>)> {
        let mut res: Vec<(Vec<char>, Vec<T>)> = Vec::new();
        self.similar_items_rec(
            &[],
            key,
            0,
            DawgDictionary::ROOT,
            replaces,
            &mut res,
            unpack,
        );
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn similar_items_rec<T>(
        &self,
        current_prefix: &[char],
        key: &[char],
        start_pos: usize,
        index: usize,
        replaces: &CompiledReplaces,
        res: &mut Vec<(Vec<char>, Vec<T>)>,
        unpack: &dyn Fn(&[u8]) -> Option<T>,
    ) {
        let end_pos = key.len();
        let mut word_pos = start_pos;
        let mut index = index;

        while word_pos < end_pos {
            let step_char = key[word_pos];

            if let Some(replace_chars) = replaces.get(&step_char) {
                for &replace_char in replace_chars {
                    let next_index = self.dic.follow_char(replace_char, index);
                    if let Some(next_index) = next_index {
                        if next_index != 0 {
                            let mut prefix = current_prefix.to_vec();
                            prefix.extend_from_slice(&key[start_pos..word_pos]);
                            prefix.push(replace_char);
                            self.similar_items_rec(
                                &prefix,
                                key,
                                prefix.len(),
                                next_index,
                                replaces,
                                res,
                                unpack,
                            );
                        }
                    }
                }
            }

            match self.dic.follow_char(step_char, index) {
                Some(next) if next != 0 => index = next,
                _ => return, // `break` in Python: skips the else clause
            }
            word_pos += 1;
        }

        // while-else: the loop completed without break
        if let Some(payload_index) = self.dic.follow_bytes(&[PAYLOAD_SEPARATOR], index) {
            if payload_index != 0 {
                let mut found_key = current_prefix.to_vec();
                found_key.extend_from_slice(&key[start_pos..]);
                let values = self
                    .values_at(payload_index)
                    .iter()
                    .filter_map(|p| unpack(p))
                    .collect::<Vec<_>>();
                res.insert(0, (found_key, values));
            }
        }
    }

    /// `BytesDAWG._similar_keys` — like the above but only keys (used by
    /// `word_is_known`).
    pub fn similar_keys_exist(&self, key: &[char], replaces: &CompiledReplaces) -> bool {
        self.similar_keys_rec(&[], key, 0, DawgDictionary::ROOT, replaces)
    }

    fn similar_keys_rec(
        &self,
        current_prefix: &[char],
        key: &[char],
        start_pos: usize,
        index: usize,
        replaces: &CompiledReplaces,
    ) -> bool {
        let end_pos = key.len();
        let mut word_pos = start_pos;
        let mut index = index;

        while word_pos < end_pos {
            let step_char = key[word_pos];

            if let Some(replace_chars) = replaces.get(&step_char) {
                for &replace_char in replace_chars {
                    let next_index = self.dic.follow_char(replace_char, index);
                    if let Some(next_index) = next_index {
                        if next_index != 0 {
                            let mut prefix = current_prefix.to_vec();
                            prefix.extend_from_slice(&key[start_pos..word_pos]);
                            prefix.push(replace_char);
                            if self.similar_keys_rec(&prefix, key, prefix.len(), next_index, replaces)
                            {
                                return true;
                            }
                        }
                    }
                }
            }

            match self.dic.follow_char(step_char, index) {
                Some(next) if next != 0 => index = next,
                _ => return false,
            }
            word_pos += 1;
        }

        // while-else: a full key match exists (payload separator present)
        self.dic
            .follow_bytes(&[PAYLOAD_SEPARATOR], index)
            .is_some_and(|i| i != 0)
    }

    /// `IntCompletionDAWG.find` over "word:tag" keys (`ConditionalProbDistDAWG`).
    pub fn find_int(&self, key: &[u8]) -> Option<u32> {
        self.dic.find(key)
    }
}

/// Standard-alphabet base64 decode (`binascii.a2b_base64` on values produced
/// by `base64.b64encode`). Padding '=' is tolerated/ignored.
pub fn base64_decode(input: &[u8]) -> Vec<u8> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut nbits = 0u32;
    for &b in input {
        if b == b'=' {
            break;
        }
        if let Some(v) = val(b) {
            acc = (acc << 6) | v;
            nbits += 6;
            if nbits >= 8 {
                nbits -= 8;
                out.push(((acc >> nbits) & 0xFF) as u8);
            }
        }
    }
    out
}

/// Unpack big-endian record payloads into `[u32; N]`:
/// N=2 is WordsDawg '>HH' (para_id, idx); N=3 is PredictionSuffixesDAWG
/// '>IHH' (count, para_id, idx).
fn unpack_be<const N: usize>(data: &[u8]) -> Option<[u32; N]> {
    let mut out = [0u32; N];
    match N {
        2 => {
            if data.len() < 4 {
                return None;
            }
            out[0] = u16::from_be_bytes([data[0], data[1]]) as u32;
            out[1] = u16::from_be_bytes([data[2], data[3]]) as u32;
        }
        3 => {
            if data.len() < 8 {
                return None;
            }
            out[0] = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            out[1] = u16::from_be_bytes([data[4], data[5]]) as u32;
            out[2] = u16::from_be_bytes([data[6], data[7]]) as u32;
        }
        _ => return None,
    }
    Some(out)
}
