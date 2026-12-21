//! npy/npz helpers (thinc stores some arrays in npz inside model archives).

use crate::{Error, Result};
use ndarray_npy::ReadNpyExt;

/// Parse a bare .npy float32 array from bytes.
pub fn load_npy_f32(bytes: &[u8]) -> Result<ndarray::ArrayD<f32>> {
    let reader = std::io::Cursor::new(bytes);
    let arr = ndarray::ArrayD::<f32>::read_npy(reader).map_err(|e| Error::Npy(e.to_string()))?;
    Ok(arr)
}

/// Read the first array from an in-memory .npz archive.
pub fn load_npz_first_f32(bytes: &[u8]) -> Result<ndarray::ArrayD<f32>> {
    let reader = std::io::Cursor::new(bytes);
    let mut npz = ndarray_npy::NpzReader::new(reader).map_err(|e| Error::Npy(e.to_string()))?;
    let name = npz
        .names()
        .map_err(|e| Error::Npy(e.to_string()))?
        .into_iter()
        .next()
        .ok_or_else(|| Error::Npy("empty npz archive".into()))?;
    let arr: ndarray::ArrayD<f32> = npz.by_name(&name).map_err(|e| Error::Npy(e.to_string()))?;
    Ok(arr)
}
