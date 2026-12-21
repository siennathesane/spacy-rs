//! Minimal msgpack reader sufficient for thinc/srsly model blobs.
//!
//! srsly's msgpack (`srsly.msgpack`, a vendored msgpack-python) encodes numpy
//! arrays as plain maps with byte-string keys (see `crate::blob`), so a generic
//! recursive `Value` decoder over `rmp` primitives is all we need. We deliberately
//! do not use `rmp-serde`: byte-string map keys and raw array payloads do not map
//! cleanly onto serde data models.

use crate::{Error, Result};
use rmp::Marker;
use rmp::decode::RmpRead;

/// A decoded msgpack value. Integers are stored widened in `i128` so both
/// signed and unsigned wire encodings round-trip losslessly.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i128),
    F32(f32),
    F64(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
    Ext(i8, Vec<u8>),
}

impl Value {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => i64::try_from(*v).ok(),
            Value::F32(v) if v.fract() == 0.0 => Some(*v as i64),
            Value::F64(v) if v.fract() == 0.0 => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bin(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(Value, Value)]> {
        match self {
            Value::Map(entries) => Some(entries),
            _ => None,
        }
    }

    /// Look up a map entry by byte-string key.
    pub fn map_get_bytes(&self, key: &[u8]) -> Option<&Value> {
        self.as_map()?.iter().find_map(|(k, v)| {
            let kb = match k {
                Value::Bin(b) => b.as_slice(),
                Value::Str(s) => s.as_bytes(),
                _ => return None,
            };
            (kb == key).then_some(v)
        })
    }
}

/// Decode one msgpack value from the front of `buf`. Returns the value and the
/// number of bytes consumed.
pub fn decode(buf: &[u8]) -> Result<(Value, usize)> {
    let mut rd = buf;
    let value = read_value(&mut rd)?;
    let consumed = buf.len() - rd.len();
    Ok((value, consumed))
}

fn read_value<'a>(rd: &mut &'a [u8]) -> Result<Value> {
    let marker =
        rmp::decode::read_marker(rd).map_err(|e| Error::Msgpack(format!("{e:?}")))?;
    match marker {
        Marker::Null => Ok(Value::Nil),
        Marker::True => Ok(Value::Bool(true)),
        Marker::False => Ok(Value::Bool(false)),
        Marker::FixPos(v) => Ok(Value::Int(v as i128)),
        Marker::FixNeg(v) => Ok(Value::Int(v as i128)),
        Marker::U8 => read_u8_int(rd),
        Marker::U16 => read_uint(rd, 2),
        Marker::U32 => read_uint(rd, 4),
        Marker::U64 => read_uint(rd, 8),
        Marker::I8 => read_sint(rd, 1),
        Marker::I16 => read_sint(rd, 2),
        Marker::I32 => read_sint(rd, 4),
        Marker::I64 => read_sint(rd, 8),
        Marker::F32 => {
            let v = rd
                .read_data_f32()
                .map_err(|e| Error::Msgpack(format!("{e:?}")))?;
            Ok(Value::F32(v))
        }
        Marker::F64 => {
            let v = rd
                .read_data_f64()
                .map_err(|e| Error::Msgpack(format!("{e:?}")))?;
            Ok(Value::F64(v))
        }
        Marker::FixStr(len) => read_str_data(rd, len as u32),
        Marker::Str8 => {
            let len = rd.read_data_u8().map_err(trip)?;
            read_str_data(rd, len as u32)
        }
        Marker::Str16 => {
            let len = rd.read_data_u16().map_err(trip)?;
            read_str_data(rd, len as u32)
        }
        Marker::Str32 => {
            let len = rd.read_data_u32().map_err(trip)?;
            read_str_data(rd, len)
        }
        Marker::Bin8 => {
            let len = rd.read_data_u8().map_err(trip)?;
            read_bin_data(rd, len as u32)
        }
        Marker::Bin16 => {
            let len = rd.read_data_u16().map_err(trip)?;
            read_bin_data(rd, len as u32)
        }
        Marker::Bin32 => {
            let len = rd.read_data_u32().map_err(trip)?;
            read_bin_data(rd, len)
        }
        Marker::FixArray(len) => read_array_data(rd, len as u32),
        Marker::Array16 => {
            let len = rd.read_data_u16().map_err(trip)?;
            read_array_data(rd, len as u32)
        }
        Marker::Array32 => {
            let len = rd.read_data_u32().map_err(trip)?;
            read_array_data(rd, len)
        }
        Marker::FixMap(len) => read_map_data(rd, len as u32),
        Marker::Map16 => {
            let len = rd.read_data_u16().map_err(trip)?;
            read_map_data(rd, len as u32)
        }
        Marker::Map32 => {
            let len = rd.read_data_u32().map_err(trip)?;
            read_map_data(rd, len)
        }
        Marker::FixExt1 => read_ext_body(rd, 1),
        Marker::FixExt2 => read_ext_body(rd, 2),
        Marker::FixExt4 => read_ext_body(rd, 4),
        Marker::FixExt8 => read_ext_body(rd, 8),
        Marker::FixExt16 => read_ext_body(rd, 16),
        Marker::Ext8 => {
            let type_id = rd.read_data_i8().map_err(trip)?;
            let len = rd.read_data_u8().map_err(trip)?;
            read_ext_payload(rd, type_id, len as u32)
        }
        Marker::Ext16 => {
            let type_id = rd.read_data_i8().map_err(trip)?;
            let len = rd.read_data_u16().map_err(trip)?;
            read_ext_payload(rd, type_id, len as u32)
        }
        Marker::Ext32 => {
            let type_id = rd.read_data_i8().map_err(trip)?;
            let len = rd.read_data_u32().map_err(trip)?;
            read_ext_payload(rd, type_id, len)
        }
        Marker::Reserved => Err(Error::Msgpack("reserved msgpack marker 0xc1".into())),
    }
}

/// Map an rmp data-read error into our flat error type.
fn trip<E: std::fmt::Debug>(e: E) -> Error {
    Error::Msgpack(format!("{e:?}"))
}

fn read_u8_int(rd: &mut &[u8]) -> Result<Value> {
    let v = rd.read_data_u8().map_err(|e| Error::Msgpack(format!("{e:?}")))?;
    Ok(Value::Int(v as i128))
}

fn read_uint(rd: &mut &[u8], n: usize) -> Result<Value> {
    if rd.len() < n {
        return Err(Error::Msgpack("truncated msgpack uint".into()));
    }
    let (chunk, rest) = rd.split_at(n);
    *rd = rest;
    let v = match n {
        1 => chunk[0] as u64,
        2 => u16::from_be_bytes([chunk[0], chunk[1]]) as u64,
        4 => u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64,
        8 => u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]),
        _ => return Err(Error::Msgpack("bad msgpack uint width".into())),
    };
    Ok(Value::Int(v as i128))
}

fn read_sint(rd: &mut &[u8], n: usize) -> Result<Value> {
    if rd.len() < n {
        return Err(Error::Msgpack("truncated msgpack int".into()));
    }
    let (chunk, rest) = rd.split_at(n);
    *rd = rest;
    // msgpack stores two's-complement of the given width: sign-extend.
    let v = match n {
        1 => i8::from_be_bytes([chunk[0]]) as i64,
        2 => i16::from_be_bytes([chunk[0], chunk[1]]) as i64,
        4 => i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
        8 => i64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]),
        _ => return Err(Error::Msgpack("bad msgpack int width".into())),
    };
    Ok(Value::Int(v as i128))
}

fn read_str_data(rd: &mut &[u8], len: u32) -> Result<Value> {
    let len = len as usize;
    if rd.len() < len {
        return Err(Error::Msgpack("truncated msgpack str".into()));
    }
    let (data, rest) = rd.split_at(len);
    let s = std::str::from_utf8(data)
        .map_err(|e| Error::Msgpack(format!("invalid utf-8 in msgpack str: {e}")))?
        .to_owned();
    *rd = rest;
    Ok(Value::Str(s))
}

fn read_bin_data(rd: &mut &[u8], len: u32) -> Result<Value> {
    let len = len as usize;
    if rd.len() < len {
        return Err(Error::Msgpack("truncated msgpack bin".into()));
    }
    let (data, rest) = rd.split_at(len);
    let bin = data.to_vec();
    *rd = rest;
    Ok(Value::Bin(bin))
}

fn read_array_data(rd: &mut &[u8], len: u32) -> Result<Value> {
    let mut items = Vec::with_capacity(len as usize);
    for _ in 0..len {
        items.push(read_value(rd)?);
    }
    Ok(Value::Array(items))
}

fn read_map_data(rd: &mut &[u8], len: u32) -> Result<Value> {
    let mut entries = Vec::with_capacity(len as usize);
    for _ in 0..len {
        let key = read_value(rd)?;
        let value = read_value(rd)?;
        entries.push((key, value));
    }
    Ok(Value::Map(entries))
}

fn read_ext_body(rd: &mut &[u8], len: usize) -> Result<Value> {
    let type_id = rd.read_data_i8().map_err(trip)?;
    read_ext_payload(rd, type_id, len as u32)
}

fn read_ext_payload(rd: &mut &[u8], type_id: i8, len: u32) -> Result<Value> {
    let len = len as usize;
    if rd.len() < len {
        return Err(Error::Msgpack("truncated msgpack ext".into()));
    }
    let (data, rest) = rd.split_at(len);
    let ext = data.to_vec();
    *rd = rest;
    Ok(Value::Ext(type_id, ext))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_scalars_and_containers() {
        // {"a": 1, "b": true, "c": [-2.5, "hi"], "d": <bin>}
        let bytes = [
            0x84, 0xa1, b'a', 0x01, 0xa1, b'b', 0xc3, 0xa1, b'c', 0x92, 0xcb, 0xc0, 0x04, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0xa2, b'h', b'i', 0xa1, b'd', 0xc4, 0x03, 0x01, 0x02,
            0x03,
        ];
        let (value, used) = decode(&bytes).unwrap();
        assert_eq!(used, bytes.len());
        let entries = value.as_map().unwrap();
        assert_eq!(entries[0].1, Value::Int(1));
        assert_eq!(entries[1].1, Value::Bool(true));
        let pair = entries[2].1.as_array().unwrap();
        assert_eq!(pair[0], Value::F64(-2.5));
        assert_eq!(pair[1], Value::Str("hi".into()));
        assert_eq!(entries[3].1.as_bytes().unwrap(), &[1, 2, 3]);
    }

    #[test]
    fn uint64_and_negative() {
        let (v, _) = decode(&[0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]).unwrap();
        assert_eq!(v, Value::Int(u64::MAX as i128));
        let (v, _) = decode(&[0xd1, 0x80, 0x00]).unwrap();
        assert_eq!(v, Value::Int(-32768));
    }
}
