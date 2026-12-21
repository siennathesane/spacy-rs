//! Minimal msgpack decoder for the payloads spaCy writes with
//! `srsly.msgpack_dumps` (use_bin_type=False, raw=False): the `tokenizer`
//! file, `attribute_ruler/patterns`, `lookups.bin`, component `moves` files
//! and thinc `model` blobs are all msgpack.
//!
//! srsly encodes Python `bytes` as msgpack STR and `str` as STR, and
//! `srsly.msgpack_loads` decodes both back to `str` (utf-8). So decoded Bin
//! values are surfaced as strings here as well, mirroring Python's view.
//!
//! Hand-rolled on purpose (no new deps, full control over non-string map
//! keys, which lookups.bin uses for POS-hash keys).

use crate::{Error, Result};

/// A decoded msgpack value. Map keys keep their original type (lookups.bin
/// has u64 keys hashing POS strings).
#[derive(Debug, Clone, PartialEq)]
pub enum MsgValue {
    Nil,
    Bool(bool),
    /// Unsigned or negative integer.
    Int(i128),
    F64(f64),
    Str(String),
    Array(Vec<MsgValue>),
    Map(Vec<(MsgValue, MsgValue)>),
}

impl MsgValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MsgValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MsgValue]> {
        match self {
            MsgValue::Array(xs) => Some(xs),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(MsgValue, MsgValue)]> {
        match self {
            MsgValue::Map(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MsgValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Integer value (fits i64), for hash keys and counts.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MsgValue::Int(n) => i64::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Look up a map entry by string key.
    pub fn get(&self, key: &str) -> Option<&MsgValue> {
        self.as_map()?.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v)
    }

    /// Look up a map entry by integer key (u64 string-hash keys).
    pub fn get_int(&self, key: u64) -> Option<&MsgValue> {
        self.as_map()?.iter().find(|(k, _)| matches!(k, MsgValue::Int(n) if *n == key as i128)).map(|(_, v)| v)
    }
}

struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(Error::BadModel("msgpack: unexpected end of data".into()));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn value(&mut self) -> Result<MsgValue> {
        let b = self.byte()?;
        match b {
            0xc0 => Ok(MsgValue::Nil),
            0xc2 => Ok(MsgValue::Bool(false)),
            0xc3 => Ok(MsgValue::Bool(true)),
            0xc4 => {
                let n = self.byte()? as usize;
                self.bin(n)
            }
            0xc5 => {
                let n = self.u16()? as usize;
                self.bin(n)
            }
            0xc6 => {
                let n = self.u32()? as usize;
                self.bin(n)
            }
            0xca => Ok(MsgValue::F64(f32::from_be_bytes(
                self.take(4)?.try_into().unwrap(),
            ) as f64)),
            0xcb => Ok(MsgValue::F64(f64::from_be_bytes(
                self.take(8)?.try_into().unwrap(),
            ))),
            0xcc => Ok(MsgValue::Int(self.byte()? as i128)),
            0xcd => Ok(MsgValue::Int(self.u16()? as i128)),
            0xce => Ok(MsgValue::Int(self.u32()? as i128)),
            0xcf => Ok(MsgValue::Int(self.u64()? as i128)),
            0xd0 => Ok(MsgValue::Int(self.byte()? as i8 as i128)),
            0xd1 => Ok(MsgValue::Int(self.u16()? as u16 as i16 as i128)),
            0xd2 => Ok(MsgValue::Int(self.u32()? as i32 as i128)),
            0xd3 => Ok(MsgValue::Int(self.u64()? as i64 as i128)),
            // positive fixint 0x00..=0x7f, negative fixnum 0xe0..=0xff
            0x00..=0x7f => Ok(MsgValue::Int(b as i128)),
            0xe0..=0xff => Ok(MsgValue::Int(b as i8 as i128)),
            0xa0..=0xbf => self.str_body(b as usize & 0x1f),
            0xd9 => {
                let n = self.byte()? as usize;
                self.str_body(n)
            }
            0xda => {
                let n = self.u16()? as usize;
                self.str_body(n)
            }
            0xdb => {
                let n = self.u32()? as usize;
                self.str_body(n)
            }
            0x90..=0x9f => self.array_body(b as usize & 0x0f),
            0xdc => {
                let n = self.u16()? as usize;
                self.array_body(n)
            }
            0xdd => {
                let n = self.u32()? as usize;
                self.array_body(n)
            }
            0x80..=0x8f => self.map_body(b as usize & 0x0f),
            0xde => {
                let n = self.u16()? as usize;
                self.map_body(n)
            }
            0xdf => {
                let n = self.u32()? as usize;
                self.map_body(n)
            },
            // ext / timestamp / fixext: skip payloads; not used by spaCy files
            0xc7 => {
                let len = self.byte()? as usize;
                let _type = self.byte()?;
                let _ = self.take(len)?;
                Ok(MsgValue::Nil)
            }
            0xc8 => {
                let len = self.u16()? as usize;
                let _type = self.byte()?;
                let _ = self.take(len)?;
                Ok(MsgValue::Nil)
            }
            0xc9 => {
                let len = self.u32()? as usize;
                let _type = self.byte()?;
                let _ = self.take(len)?;
                Ok(MsgValue::Nil)
            }
            0xd4..=0xd8 => {
                let len = 1 << (b - 0xd4);
                let _type = self.byte()?;
                let _ = self.take(len)?;
                Ok(MsgValue::Nil)
            }
            _ => Err(Error::BadModel(format!(
                "msgpack: unsupported marker byte 0x{b:02x} at offset {}",
                self.pos - 1
            ))),
        }
    }

    /// Decode a str or bin payload. Mirrors srsly.msgpack_loads(raw=False):
    /// both come back as utf-8 strings (bytes -> str happens in Python
    /// because srsly dumps bytes with use_bin_type=False as msgpack str).
    fn str_body(&mut self, len: usize) -> Result<MsgValue> {
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map(MsgValue::Str)
            .map_err(|_| Error::BadModel("msgpack: invalid utf-8 in string".into()))
    }

    fn bin(&mut self, len: usize) -> Result<MsgValue> {
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map(MsgValue::Str)
            .map_err(|_| Error::BadModel("msgpack: invalid utf-8 in bin".into()))
    }

    fn array_body(&mut self, len: usize) -> Result<MsgValue> {
        let mut items = Vec::with_capacity(len.min(4096));
        for _ in 0..len {
            items.push(self.value()?);
        }
        Ok(MsgValue::Array(items))
    }

    fn map_body(&mut self, len: usize) -> Result<MsgValue> {
        let mut entries = Vec::with_capacity(len.min(4096));
        for _ in 0..len {
            let k = self.value()?;
            let v = self.value()?;
            entries.push((k, v));
        }
        Ok(MsgValue::Map(entries))
    }
}

/// Decode a complete msgpack document (one top-level value).
pub fn decode(data: &[u8]) -> Result<MsgValue> {
    let mut d = Decoder { data, pos: 0 };
    let v = d.value()?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_scalars_and_containers() {
        // {"k": [1, "a", true, nil], -2: 3.5}
        let bytes: Vec<u8> = vec![
            0x82, 0xa1, b'k', 0x94, 0x01, 0xa1, b'a', 0xc3, 0xc0, 0xd1, 0xff, 0xfe, 0xcb,
            0x40, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let v = decode(&bytes).unwrap();
        let entries = v.as_map().unwrap();
        assert_eq!(entries[0].0.as_str(), Some("k"));
        let arr = entries[0].1.as_array().unwrap();
        assert_eq!(arr[0].as_i64(), Some(1));
        assert_eq!(arr[1].as_str(), Some("a"));
        assert_eq!(arr[2].as_bool(), Some(true));
        assert_eq!(arr[3], MsgValue::Nil);
        assert_eq!(entries[1].0.as_i64(), Some(-2));
        assert_eq!(entries[1].1, MsgValue::F64(3.5));
    }

    #[test]
    fn decodes_u64_keys_and_fixstr_edge() {
        // empty map, u64 max key
        let bytes: Vec<u8> = vec![0x81, 0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xa0];
        let v = decode(&bytes).unwrap();
        assert_eq!(v.as_map().unwrap().len(), 1);
        assert_eq!(v.as_map().unwrap()[0].0.as_i64(), None); // u64::MAX overflows i64 view
        assert_eq!(v.get_int(u64::MAX).unwrap().as_str(), Some(""));
    }
}
