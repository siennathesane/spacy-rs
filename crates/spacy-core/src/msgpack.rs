//! Minimal msgpack codec with srsly.msgpack byte-exact semantics
//! (`srsly.msgpack.dumps(data, use_bin_type=True)` / `loads(data,
//! raw=False)`), used by `Doc.to_bytes`/`from_bytes` and `DocBin`.
//!
//! This mirrors the encoder already shipped in `span_group.rs` for the
//! SpanGroup wire format, plus:
//! - full-width integer encodings (msgpack-python picks the smallest
//!   representation: fixint/negative fixint, int8/16/32/64, uint8/16/32/64),
//! - lossless u64 values (hashes can exceed i64::MAX),
//! - the srsly numpy-array map `{b"nd": true, b"type": "<u8", b"kind": b"",
//!   b"shape": [dims...], b"data": bin}` (`srsly/msgpack/_msgpack_numpy.py`).
//!   On the wire the map keys are bin format, `type` is a msgpack *str*
//!   (numpy `dtype.str`, little-endian "<u8"/"<f4" on this platform),
//!   `kind` is an empty bin (non-structured dtypes), `shape` a msgpack
//!   array of ints and `data` a bin of the C-order payload.

use crate::{Error, Result};

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// msgpack str (fixstr/str8/str16/str32) — srsly `use_bin_type=True` writes
/// Python `str` as msgpack str.
pub fn write_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n < 32 {
        buf.push(0xa0 | n as u8);
    } else if n < 256 {
        buf.push(0xd9);
        buf.push(n as u8);
    } else if n < 65536 {
        buf.push(0xda);
        buf.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        buf.push(0xdb);
        buf.extend_from_slice(&(n as u32).to_be_bytes());
    }
    buf.extend_from_slice(bytes);
}

/// msgpack bin (bin8/bin16/bin32) — Python bytes / memoryview.
pub fn write_bin(buf: &mut Vec<u8>, b: &[u8]) {
    let n = b.len();
    if n < 256 {
        buf.push(0xc4);
        buf.push(n as u8);
    } else if n < 65536 {
        buf.push(0xc5);
        buf.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        buf.push(0xc6);
        buf.extend_from_slice(&(n as u32).to_be_bytes());
    }
    buf.extend_from_slice(b);
}

/// Smallest-int encoding (msgpack-python `Packer._pack`: non-negative
/// values go through `pack_uint` — positive fixint / uint8/16/32/64 —
/// negatives through `pack_int` — negative fixint / int8/16/32/64).
pub fn write_int(buf: &mut Vec<u8>, v: i64) {
    if v >= 0 {
        write_uint(buf, v as u64);
    } else if (-32..=-1).contains(&v) {
        buf.push(0xe0 | (v as u8 & 0x1f));
    } else if (-128..=-33).contains(&v) {
        buf.push(0xd0);
        buf.push(v as i8 as u8);
    } else if (-32768..=-129).contains(&v) {
        buf.push(0xd1);
        buf.extend_from_slice(&(v as i16).to_be_bytes());
    } else if (i32::MIN as i64..=-32769).contains(&v) {
        buf.push(0xd2);
        buf.extend_from_slice(&(v as i32).to_be_bytes());
    } else {
        buf.push(0xd3);
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

/// Smallest-int encoding of a non-negative value (`Packer.pack_uint`);
/// values < 128 share the positive fixint range.
pub fn write_uint(buf: &mut Vec<u8>, v: u64) {
    if v < 128 {
        buf.push(v as u8);
    } else if v < 256 {
        buf.push(0xcc);
        buf.push(v as u8);
    } else if v < 65536 {
        buf.push(0xcd);
        buf.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v < 1 << 32 {
        buf.push(0xce);
        buf.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        buf.push(0xcf);
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

/// Python float — msgpack-python always writes float64 (0xcb).
pub fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.push(0xcb);
    buf.extend_from_slice(&v.to_be_bytes());
}

pub fn write_bool(buf: &mut Vec<u8>, v: bool) {
    buf.push(if v { 0xc3 } else { 0xc2 });
}

pub fn write_nil(buf: &mut Vec<u8>) {
    buf.push(0xc0);
}

pub fn write_array_len(buf: &mut Vec<u8>, n: usize) {
    if n < 16 {
        buf.push(0x90 | n as u8);
    } else if n < 65536 {
        buf.push(0xdc);
        buf.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        buf.push(0xdd);
        buf.extend_from_slice(&(n as u32).to_be_bytes());
    }
}

pub fn write_map_len(buf: &mut Vec<u8>, n: usize) {
    if n < 16 {
        buf.push(0x80 | n as u8);
    } else if n < 65536 {
        buf.push(0xde);
        buf.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        buf.push(0xdf);
        buf.extend_from_slice(&(n as u32).to_be_bytes());
    }
}

/// srsly `encode_numpy` map for an ndarray. `data` is the C-order payload in
/// the dtype's byte order (little-endian on this platform).
pub fn write_ndarray(buf: &mut Vec<u8>, type_str: &str, shape: &[usize], data: &[u8]) {
    write_map_len(buf, 5);
    write_bin(buf, b"nd");
    write_bool(buf, true);
    write_bin(buf, b"type");
    write_str(buf, type_str);
    write_bin(buf, b"kind");
    write_bin(buf, b"");
    write_bin(buf, b"shape");
    write_array_len(buf, shape.len());
    for d in shape {
        write_uint(buf, *d as u64);
    }
    write_bin(buf, b"data");
    write_bin(buf, data);
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// A decoded msgpack value (srsly `msgpack_loads(..., raw=False)` view).
/// Unsigned values that exceed `i64::MAX` keep the `UInt` variant so hash
/// values round-trip losslessly.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    F64(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
}

impl Value {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::UInt(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(i) => u64::try_from(*i).ok(),
            Value::UInt(u) => Some(*u),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::UInt(u) => Some(*u as f64),
            Value::F64(f) => Some(*f),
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

    /// Map lookup by bytes-typed key (`Value::Bin`).
    pub fn map_get_bytes(&self, key: &[u8]) -> Option<&Value> {
        self.as_map()?.iter().find_map(|(k, v)| match k {
            Value::Bin(b) if b == key => Some(v),
            _ => None,
        })
    }

    /// Map lookup by str-typed key (`Value::Str`).
    pub fn map_get_str(&self, key: &str) -> Option<&Value> {
        self.as_map()?.iter().find_map(|(k, v)| match k {
            Value::Str(s) if s == key => Some(v),
            _ => None,
        })
    }
}

/// Decode a complete msgpack message. Trailing bytes are an error.
pub fn decode(data: &[u8]) -> Result<Value> {
    let mut pos = 0usize;
    let v = decode_value(data, &mut pos)?;
    if pos != data.len() {
        return Err(Error::Other(format!(
            "msgpack: {n} trailing bytes after value",
            n = data.len() - pos
        )));
    }
    Ok(v)
}

fn decode_value(data: &[u8], pos: &mut usize) -> Result<Value> {
    if *pos >= data.len() {
        return Err(Error::Other("msgpack: truncated input".into()));
    }
    let byte = data[*pos];
    *pos += 1;
    match byte {
        0x00..=0x7f => Ok(Value::Int(byte as i64)),
        0xe0..=0xff => Ok(Value::Int(byte as i8 as i64)),
        0x80..=0x8f => decode_map(data, pos, (byte & 0x0f) as usize),
        0x90..=0x9f => decode_array(data, pos, (byte & 0x0f) as usize),
        0xa0..=0xbf => decode_str(data, pos, (byte & 0x1f) as usize),
        0xc0 => Ok(Value::Nil),
        0xc1 => Err(Error::Other("msgpack: reserved type byte 0xc1".into())),
        0xc2 => Ok(Value::Bool(false)),
        0xc3 => Ok(Value::Bool(true)),
        0xc4 => read_n_u8(data, pos).and_then(|n| read_bin(data, pos, n as usize)),
        0xc5 => read_n_u16(data, pos).and_then(|n| read_bin(data, pos, n as usize)),
        0xc6 => read_n_u32(data, pos).and_then(|n| read_bin(data, pos, n as usize)),
        0xc7 => Err(Error::Other("msgpack: ext types not supported".into())),
        0xc8 => Err(Error::Other("msgpack: ext types not supported".into())),
        0xc9 => Err(Error::Other("msgpack: ext types not supported".into())),
        0xca => {
            let b = read_bytes(data, pos, 4)?;
            Ok(Value::F64(f32::from_be_bytes(b.try_into().unwrap()) as f64))
        }
        0xcb => {
            let b = read_bytes(data, pos, 8)?;
            Ok(Value::F64(f64::from_be_bytes(b.try_into().unwrap())))
        }
        0xcc => read_n_u8(data, pos).map(|v| Value::UInt(v as u64)),
        0xcd => read_n_u16(data, pos).map(|v| Value::UInt(v as u64)),
        0xce => read_n_u32(data, pos).map(|v| Value::UInt(v as u64)),
        0xcf => read_bytes(data, pos, 8).map(|b| Value::UInt(u64::from_be_bytes(b.try_into().unwrap()))),
        0xd0 => read_bytes(data, pos, 1).map(|b| Value::Int(b[0] as i8 as i64)),
        0xd1 => read_bytes(data, pos, 2).map(|b| Value::Int(i16::from_be_bytes(b.try_into().unwrap()) as i64)),
        0xd2 => read_bytes(data, pos, 4).map(|b| Value::Int(i32::from_be_bytes(b.try_into().unwrap()) as i64)),
        0xd3 => read_bytes(data, pos, 8).map(|b| Value::Int(i64::from_be_bytes(b.try_into().unwrap()))),
        0xd4..=0xd8 => Err(Error::Other("msgpack: fixext types not supported".into())),
        0xd9 => read_n_u8(data, pos).and_then(|n| decode_str(data, pos, n as usize)),
        0xda => read_n_u16(data, pos).and_then(|n| decode_str(data, pos, n as usize)),
        0xdb => read_n_u32(data, pos).and_then(|n| decode_str(data, pos, n as usize)),
        0xdc => read_n_u16(data, pos).and_then(|n| decode_array(data, pos, n as usize)),
        0xdd => read_n_u32(data, pos).and_then(|n| decode_array(data, pos, n as usize)),
        0xde => read_n_u16(data, pos).and_then(|n| decode_map(data, pos, n as usize)),
        0xdf => read_n_u32(data, pos).and_then(|n| decode_map(data, pos, n as usize)),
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

fn read_n_u8(data: &[u8], pos: &mut usize) -> Result<u8> {
    Ok(read_bytes(data, pos, 1)?[0])
}

fn read_n_u16(data: &[u8], pos: &mut usize) -> Result<u16> {
    Ok(u16::from_be_bytes(read_bytes(data, pos, 2)?.try_into().unwrap()))
}

fn read_n_u32(data: &[u8], pos: &mut usize) -> Result<u32> {
    Ok(u32::from_be_bytes(read_bytes(data, pos, 4)?.try_into().unwrap()))
}

fn decode_str(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let raw = read_bytes(data, pos, n)?;
    String::from_utf8(raw.to_vec())
        .map(Value::Str)
        .map_err(|_| Error::Other("msgpack: invalid utf-8 in string".into()))
}

fn read_bin(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    read_bytes(data, pos, n).map(|b| Value::Bin(b.to_vec()))
}

fn decode_array(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let mut items = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        items.push(decode_value(data, pos)?);
    }
    Ok(Value::Array(items))
}

fn decode_map(data: &[u8], pos: &mut usize, n: usize) -> Result<Value> {
    let mut entries = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let k = decode_value(data, pos)?;
        let v = decode_value(data, pos)?;
        entries.push((k, v));
    }
    Ok(Value::Map(entries))
}

/// Recognize + decode a srsly numpy map (encode_numpy output). Returns
/// `(dtype.str, shape, C-order data bytes)` — matching both the array form
/// (`nd == true`) and the scalar form (`nd == false`, single element).
pub fn decode_ndarray(v: &Value) -> Result<(String, Vec<usize>, Vec<u8>)> {
    let entries = v
        .as_map()
        .ok_or_else(|| Error::Other("msgpack: expected numpy nd map".into()))?;
    let get = |key: &[u8]| -> Option<&Value> {
        entries.iter().find_map(|(k, v)| match k {
            Value::Bin(b) if b == key => Some(v),
            _ => None,
        })
    };
    let nd = match get(b"nd") {
        Some(Value::Bool(b)) => *b,
        _ => return Err(Error::Other("msgpack: numpy map missing b\"nd\"".into())),
    };
    let type_str = match get(b"type") {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Bin(b)) => String::from_utf8_lossy(b).to_string(),
        _ => return Err(Error::Other("msgpack: numpy map missing b\"type\"".into())),
    };
    let data = match get(b"data") {
        Some(Value::Bin(b)) => b.clone(),
        _ => return Err(Error::Other("msgpack: numpy map missing b\"data\"".into())),
    };
    if !nd {
        // scalar: dtype.str of the single element; expose as 1-D
        return Ok((type_str, vec![1], data));
    }
    let shape: Vec<usize> = match get(b"shape") {
        Some(Value::Array(items)) => items
            .iter()
            .map(|d| d.as_u64().unwrap_or(0) as usize)
            .collect(),
        _ => return Err(Error::Other("msgpack: numpy map missing b\"shape\"".into())),
    };
    Ok((type_str, shape, data))
}

/// Itemsize for the numpy typestrings this port produces or consumes
/// ("<u8" = 8 bytes, "<i4" = 4, "|b1" = 1, "<f4" = 4 — numpy `dtype.str`
/// digits are byte widths).
pub fn dtype_itemsize(type_str: &str) -> Result<usize> {
    let digits: String = type_str.chars().filter(|c| c.is_ascii_digit()).collect();
    let size: usize = digits.parse().map_err(|_| {
        Error::Other(format!("msgpack: cannot parse numpy typestring {type_str:?}"))
    })?;
    Ok(size.max(1))
}

/// Read a `<u8` uint64 array payload (the Doc/DocBin token arrays).
pub fn uint64_rows(data: &[u8], type_str: &str, shape: &[usize]) -> Result<Vec<Vec<u64>>> {
    if shape.len() != 2 {
        return Err(Error::Other(format!(
            "msgpack: expected 2-D uint64 array, got shape {shape:?}"
        )));
    }
    let itemsize = dtype_itemsize(type_str)?;
    if itemsize != 8 {
        return Err(Error::Other(format!(
            "msgpack: expected 8-byte dtype, got {type_str:?}"
        )));
    }
    let (n, m) = (shape[0], shape[1]);
    if data.len() != n * m * 8 {
        return Err(Error::Other(format!(
            "msgpack: array data length {} does not match shape {n}x{m} x u8",
            data.len()
        )));
    }
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(m);
        for j in 0..m {
            let mut b = [0u8; 8];
            b.copy_from_slice(&data[i * m * 8 + j * 8..i * m * 8 + j * 8 + 8]);
            row.push(match type_str.starts_with('>') {
                true => u64::from_be_bytes(b),
                false => u64::from_le_bytes(b),
            });
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Read a flat little-endian `<u8` uint64 buffer (DocBin "tokens").
pub fn uint64_flat(data: &[u8]) -> Vec<u64> {
    data.chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// Read a little-endian `<i4` int32 buffer (DocBin "lengths").
pub fn int32_flat(data: &[u8]) -> Result<Vec<i32>> {
    if data.len() % 4 != 0 {
        return Err(Error::Other("msgpack: int32 buffer length not a multiple of 4".into()));
    }
    Ok(data
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_encodings_match_msgpack_python() {
        // reference bytes produced by srsly.msgpack.dumps in the venv
        let mut buf = Vec::new();
        write_int(&mut buf, 0);
        write_int(&mut buf, 127);
        write_int(&mut buf, 128);
        write_int(&mut buf, 255);
        write_int(&mut buf, 256);
        write_int(&mut buf, 65535);
        write_int(&mut buf, 65536);
        write_int(&mut buf, -1);
        write_int(&mut buf, -32);
        write_int(&mut buf, -33);
        write_int(&mut buf, -128);
        write_int(&mut buf, -32768);
        write_int(&mut buf, 452);
        assert_eq!(
            buf,
            [
                0x00, 0x7f, 0xcc, 0x80, 0xcc, 0xff, 0xcd, 0x01, 0x00, 0xcd, 0xff, 0xff, 0xce,
                0x00, 0x01, 0x00, 0x00, 0xff, 0xe0, 0xd0, 0xdf, 0xd0, 0x80, 0xd1, 0x80, 0x00,
                0xcd, 0x01, 0xc4,
            ]
        );
        let mut buf = Vec::new();
        write_uint(&mut buf, u64::MAX);
        assert_eq!(buf, [0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    }

    #[test]
    fn roundtrip_uint64_hashes() {
        let mut buf = Vec::new();
        let h = 0x852b_a87f_0f79_188au64; // > i64::MAX
        write_uint(&mut buf, h);
        let v = decode(&buf).unwrap();
        assert_eq!(v.as_u64(), Some(h));
    }

    #[test]
    fn ndarray_map_shape() {
        let mut buf = Vec::new();
        let data: Vec<u8> = (0..8u8).collect();
        write_ndarray(&mut buf, "<u8", &[1, 1], &data);
        // reference bytes from srsly encode_numpy
        assert_eq!(
            buf,
            [
                0x85, 0xc4, 0x02, b'n', b'd', 0xc3, 0xc4, 0x04, b't', b'y', b'p', b'e', 0xa3,
                b'<', b'u', b'8', 0xc4, 0x04, b'k', b'i', b'n', b'd', 0xc4, 0x00, 0xc4, 0x05,
                b's', b'h', b'a', b'p', b'e', 0x92, 0x01, 0x01, 0xc4, 0x04, b'd', b'a', b't',
                b'a', 0xc4, 0x08, 0, 1, 2, 3, 4, 5, 6, 7,
            ]
        );
        let (type_str, shape, data) = decode_ndarray(&decode(&buf).unwrap()).unwrap();
        assert_eq!(type_str, "<u8");
        assert_eq!(shape, vec![1, 1]);
        assert_eq!(data, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
