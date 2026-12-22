//! Minimal msgpack helpers for the `key2row` file. spaCy writes it with
//! `srsly.write_msgpack(path, self.key2row)` where `key2row` is a plain
//! `{int: int}` dict (`vectors.pyx::to_disk`), i.e. a msgpack map with
//! unsigned integer keys and values. The map order is the dict's insertion
//! order, which `Vectors` row2key semantics (last key wins per row) depend
//! on, so entries are decoded in stream order.

use rmp::decode::{read_int, read_map_len};
use rmp::encode::{write_map_len, ValueWriteError};

use crate::{Error, Result};

/// Decode a msgpack map of `{uint64: uint64}` into insertion-ordered pairs.
pub fn read_u64_map(bytes: &[u8]) -> Result<Vec<(u64, u64)>> {
    let mut rd = std::io::Cursor::new(bytes);
    let len = read_map_len(&mut rd).map_err(|e| Error::Msgpack(e.to_string()))?;
    let mut out = Vec::with_capacity(len as usize);
    for _ in 0..len {
        let key: u64 = read_int(&mut rd).map_err(|e| Error::Msgpack(e.to_string()))?;
        let value: u64 = read_int(&mut rd).map_err(|e| Error::Msgpack(e.to_string()))?;
        out.push((key, value));
    }
    Ok(out)
}

/// Encode pairs as a msgpack map `{uint64: uint64}`, preserving order.
/// Minimal-length integer encodings are emitted; srsly's decoder accepts any
/// valid representation, so the exact byte layout does not need to match
/// Python's.
pub fn write_u64_map(out: &mut Vec<u8>, pairs: &[(u64, u64)]) -> Result<()> {
    write_map_len(out, pairs.len() as u32).map_err(write_err)?;
    for (k, v) in pairs {
        write_uint_min(out, *k)?;
        write_uint_min(out, *v)?;
    }
    Ok(())
}

/// Write a u64 with the smallest msgpack positive-int encoding
/// (positive fixint / uint8 / uint16 / uint32 / uint64).
fn write_uint_min(out: &mut Vec<u8>, v: u64) -> Result<()> {
    if v <= 0x7f {
        out.push(v as u8); // positive fixint
    } else if v <= u8::MAX as u64 {
        out.push(0xcc);
        out.push(v as u8);
    } else if v <= u16::MAX as u64 {
        out.push(0xcd);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= u32::MAX as u64 {
        out.push(0xce);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&v.to_be_bytes());
    }
    Ok(())
}

fn write_err(e: ValueWriteError<std::io::Error>) -> Error {
    Error::Msgpack(e.to_string())
}
