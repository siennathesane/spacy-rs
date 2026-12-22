//! Numeric helpers mirroring thinc's `NumpyOps` forward kernels
//! (thinc/backends/ops.py + numpy_ops.pyx + cpu_kernels.hh), f32 only.

use crate::{Error, Result};
use ndarray::Array2;

/// `ops.flatten(list, pad=pad)`: concatenate a list of (Ni, C) arrays into one
/// (N, C) array, inserting `pad` zero rows before each array and after the
/// last one. Empty arrays (size 0) are dropped, exactly like the numpy code.
pub fn flatten_with_pad(list: &[Array2<f32>], pad: usize) -> Array2<f32> {
    let nonempty: Vec<&Array2<f32>> = list.iter().filter(|x| x.len() != 0).collect();
    let n_cols = match nonempty.first() {
        Some(first) => first.ncols(),
        None => match list.first() {
            Some(x) => x.ncols(),
            None => 0,
        },
    };
    let total: usize = nonempty.iter().map(|x| x.nrows()).sum::<usize>() + pad * (nonempty.len() + 1);
    let mut out = Array2::<f32>::zeros((total, n_cols));
    let mut row = pad;
    for x in &nonempty {
        out.slice_mut(ndarray::s![row..row + x.nrows(), ..])
            .assign(x);
        row += x.nrows() + pad;
    }
    out
}

/// `ops.unflatten(X, lengths, pad=pad)`: inverse of [`flatten_with_pad`].
/// With pad>0 each positive length grows by `pad` before splitting, and the
/// first `pad` rows of each piece are stripped afterwards.
pub fn unflatten_with_pad(x: &Array2<f32>, lengths: &[usize], pad: usize) -> Result<Vec<Array2<f32>>> {
    let padded_lengths: Vec<usize> = lengths
        .iter()
        .map(|l| if pad > 0 && *l > 0 { l + pad } else { *l })
        .collect();
    // flatten_with_pad appends one trailing pad block after the last doc.
    let sum: usize = padded_lengths.iter().sum::<usize>() + pad;
    if sum != x.nrows() {
        return Err(Error::ShapeMismatch {
            expected: vec![sum, x.ncols()],
            got: vec![x.nrows(), x.ncols()],
        });
    }
    let mut out = Vec::with_capacity(lengths.len());
    let mut start = 0usize;
    for l in &padded_lengths {
        let piece = x.slice(ndarray::s![start..start + l, ..]).to_owned();
        out.push(if pad > 0 && piece.nrows() >= pad {
            piece.slice(ndarray::s![pad.., ..]).to_owned()
        } else {
            piece
        });
        start += l;
    }
    Ok(out)
}

/// Plain concatenation along axis 0 (`ops.flatten` with pad=0 on lists of
/// equal width).
pub fn concat_rows(list: &[Array2<f32>]) -> Array2<f32> {
    let nonempty: Vec<&Array2<f32>> = list.iter().filter(|x| x.len() != 0).collect();
    match nonempty.len() {
        0 => Array2::<f32>::zeros((0, list.first().map_or(0, |x| x.ncols()))),
        1 => nonempty[0].clone(),
        _ => {
            let n_cols = nonempty[0].ncols();
            let total: usize = nonempty.iter().map(|x| x.nrows()).sum();
            let mut out = Array2::<f32>::zeros((total, n_cols));
            let mut row = 0usize;
            for x in &nonempty {
                out.slice_mut(ndarray::s![row..row + x.nrows(), ..])
                    .assign(x);
                row += x.nrows();
            }
            out
        }
    }
}

/// Horizontal stack (`xp.hstack`) of (N, Ci) arrays into (N, sum(Ci)).
pub fn hstack(list: &[Array2<f32>]) -> Array2<f32> {
    if list.len() == 1 {
        return list[0].clone();
    }
    let n_rows = list.first().map_or(0, |x| x.nrows());
    let total_cols: usize = list.iter().map(|x| x.ncols()).sum();
    let mut out = Array2::<f32>::zeros((n_rows, total_cols));
    let mut col = 0usize;
    for x in list {
        out.slice_mut(ndarray::s![.., col..col + x.ncols()])
            .assign(x);
        col += x.ncols();
    }
    out
}

/// `ops.seq2col(X, nW, lengths)` from cpu_kernels.hh: each output row
/// concatenates the nW preceding and succeeding input rows, clipped to
/// sequence boundaries (rows outside any sequence become zero).
pub fn seq2col(x: &Array2<f32>, n_w: usize, lengths: Option<&[usize]>) -> Array2<f32> {
    let b = x.nrows();
    let i = x.ncols();
    let n_f = n_w * 2 + 1;
    let mut out = Array2::<f32>::zeros((b, n_f * i));
    let lens: Vec<usize> = lengths.map(|l| l.to_vec()).unwrap_or_else(|| vec![b]);
    let x_flat = x.as_slice().expect("seq2col input must be contiguous");
    let out_flat = out.as_slice_mut().expect("contiguous");
    let n_w = n_w as isize;
    let mut seq_start = 0usize;
    for len in &lens {
        let seq_end = seq_start + len;
        for j in seq_start..seq_end {
            // The unconstrained window may start before the sequence; clip it
            // and place the copied block at the matching output offset.
            let window_start = j as isize - n_w;
            let window_end = j as isize + n_w + 1;
            let x_start = (seq_start as isize).max(window_start);
            let x_end = (seq_end as isize).min(window_end);
            if x_end > x_start {
                let out_offset = (x_start - window_start) as usize;
                let n_elems = (x_end - x_start) as usize;
                let dst_base = j * n_f * i + out_offset * i;
                let src_base = x_start as usize * i;
                out_flat[dst_base..dst_base + n_elems * i]
                    .copy_from_slice(&x_flat[src_base..src_base + n_elems * i]);
            }
        }
        seq_start = seq_end;
    }
    out
}

/// Row-wise softmax with temperature (`ops.softmax` for Floats2d):
/// divide by temperature, subtract the row max, exponentiate, normalize.
pub fn softmax_rows(mut x: Array2<f32>, temperature: f32) -> Array2<f32> {
    if temperature != 1.0 {
        x.mapv_inplace(|v| v / temperature);
    }
    for mut row in x.rows_mut() {
        let max = row.fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        let mut sum = 0.0f32;
        row.mapv_inplace(|v| {
            let e = (v - max).exp();
            sum += e;
            e
        });
        if sum > 0.0 {
            row.mapv_inplace(|v| v / sum);
        }
    }
    x
}

/// `X @ W^T + b` (`ops.affine` / gemm(trans2=True)): X (N, nI), W (nO, nI),
/// b (nO,) → (N, nO).
pub fn affine(x: &Array2<f32>, w: &Array2<f32>, b: &[f32]) -> Array2<f32> {
    let mut y = x.dot(&w.t());
    for mut row in y.rows_mut() {
        for (o, v) in b.iter().enumerate() {
            row[o] += v;
        }
    }
    y
}

/// Row-wise maxout over `pieces` contiguous slices: input (N, nO*pieces),
/// output (N, nO) plus the argmax piece per (row, col). Ties resolve to the
/// lowest piece index, matching `cpu_maxout`.
pub fn maxout_rows(cands: &Array2<f32>, n_o: usize, pieces: usize) -> (Array2<f32>, Vec<u32>) {
    let n = cands.nrows();
    let mut best = Array2::<f32>::zeros((n, n_o));
    let mut which = vec![0u32; n * n_o];
    for r in 0..n {
        for o in 0..n_o {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for p in 0..pieces {
                let v = cands[[r, o * pieces + p]];
                if p == 0 || v > bv {
                    bi = p;
                    bv = v;
                }
            }
            best[[r, o]] = bv;
            which[r * n_o + o] = bi as u32;
        }
    }
    (best, which)
}

/// Population variance per row plus `eps`, matching
/// `thinc.layers.layernorm._get_moments` (eps = 1e-8).
pub fn layernorm(x: &Array2<f32>, g: &[f32], b: &[f32]) -> Array2<f32> {
    let mut y = Array2::<f32>::zeros(x.dim());
    for (mut out_row, row) in y.rows_mut().into_iter().zip(x.rows()) {
        let n = row.len() as f32;
        let mu = row.sum() / n;
        let var = row.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / n + 1e-8;
        let inv = var.powf(-0.5);
        for (c, v) in row.iter().enumerate() {
            out_row[c] = (v - mu) * inv * g[c] + b[c];
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn seq2col_matches_docstring_example() {
        // 3 rows of [a, b, c] style data, nW=1: middle row gets all three,
        // edge rows get one zero block.
        let x = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
        let y = seq2col(&x, 1, None);
        assert_eq!(y.dim(), (3, 6));
        assert_eq!(y.row(0).to_vec(), vec![0.0, 0.0, 1.0, 10.0, 2.0, 20.0]);
        assert_eq!(y.row(1).to_vec(), vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0]);
        assert_eq!(y.row(2).to_vec(), vec![2.0, 20.0, 3.0, 30.0, 0.0, 0.0]);
    }

    #[test]
    fn seq2col_respects_lengths() {
        let x = array![[1.0], [2.0], [3.0], [4.0]];
        let y = seq2col(&x, 1, Some(&[3, 1]));
        assert_eq!(y.row(2).to_vec(), vec![2.0, 3.0, 0.0]); // doc boundary
        assert_eq!(y.row(3).to_vec(), vec![0.0, 4.0, 0.0]);
    }

    #[test]
    fn flatten_unflatten_with_pad_roundtrip() {
        let docs = vec![
            array![[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            array![[4.0, 4.0], [5.0, 5.0]],
        ];
        let flat = flatten_with_pad(&docs, 1);
        // pad-doc1-pad-doc2-pad = 1 + 3 + 1 + 2 + 1 rows
        assert_eq!(flat.nrows(), 8);
        assert!(flat.row(0).iter().all(|v| *v == 0.0));
        assert_eq!(flat.row(1).to_vec(), vec![1.0, 1.0]);
        assert!(flat.row(4).iter().all(|v| *v == 0.0));
        assert_eq!(flat.row(5).to_vec(), vec![4.0, 4.0]);
        let back = unflatten_with_pad(&flat, &[3, 2], 1).unwrap();
        assert_eq!(back[0], docs[0]);
        assert_eq!(back[1], docs[1]);
    }

    #[test]
    fn maxout_first_index_wins_on_ties() {
        let cands = array![[1.0, 2.0, 2.0], [5.0, 1.0, 1.0]];
        let (best, which) = maxout_rows(&cands, 1, 3);
        assert_eq!(best.row(0).to_vec(), vec![2.0]);
        assert_eq!(which[0], 1); // tie between pieces 1 and 2 -> lowest
        assert_eq!(best.row(1).to_vec(), vec![5.0]);
        assert_eq!(which[1], 0);
    }
}

/// thinc `NumpyOps.reduce_first` (ops.py + starts_ends): one output row per
/// sequence — the FIRST row of each. All lengths must be > 0.
pub fn reduce_first(x: &Array2<f32>, lengths: &[usize]) -> Result<Array2<f32>> {
    if lengths.is_empty() {
        return Ok(Array2::zeros((0, x.ncols())));
    }
    if lengths.iter().any(|&l| l == 0) {
        return Err(Error::Unsupported("reduce_first: all sequence lengths must be > 0".into()));
    }
    let mut out = Array2::<f32>::zeros((lengths.len(), x.ncols()));
    let mut start = 0usize;
    for (i, &l) in lengths.iter().enumerate() {
        out.row_mut(i).assign(&x.row(start));
        start += l;
    }
    Ok(out)
}

/// thinc `NumpyOps.reduce_last`: one output row per sequence — the LAST row.
pub fn reduce_last(x: &Array2<f32>, lengths: &[usize]) -> Result<Array2<f32>> {
    if lengths.is_empty() {
        return Ok(Array2::zeros((0, x.ncols())));
    }
    if lengths.iter().any(|&l| l == 0) {
        return Err(Error::Unsupported("reduce_last: all sequence lengths must be > 0".into()));
    }
    let mut out = Array2::<f32>::zeros((lengths.len(), x.ncols()));
    let mut start = 0usize;
    for (i, &l) in lengths.iter().enumerate() {
        out.row_mut(i).assign(&x.row(start + l - 1));
        start += l;
    }
    Ok(out)
}

/// thinc `NumpyOps.reduce_mean` via `cpu_reduce_mean` (cpu_kernels.hh): the
/// accumulator starts at zero and adds `scale * row` per row with
/// `scale = (1. / length)` computed IN f32 — i.e. mean via scaled
/// accumulation, NOT sum-then-divide. Zero-length rows are skipped
/// (accumulate nothing; row stays zero). B == 0 or O == 0 -> zeros((B, O)).
pub fn reduce_mean(x: &Array2<f32>, lengths: &[usize]) -> Result<Array2<f32>> {
    let mut out = Array2::<f32>::zeros((lengths.len(), x.ncols()));
    let mut start = 0usize;
    for (i, &l) in lengths.iter().enumerate() {
        if start + l > x.nrows() {
            return Err(Error::Unsupported("reduce_mean: lengths must sum up to the number of rows".into()));
        }
        if l > 0 {
            let scale = 1.0f32 / (l as f32);
            let mut acc = out.row_mut(i);
            for r in start..start + l {
                let row = x.row(r);
                for c in 0..acc.len() {
                    acc[c] += scale * row[c];
                }
            }
        }
        start += l;
    }
    Ok(out)
}

/// thinc `NumpyOps.reduce_max` via `cpu_reduce_max` (cpu_kernels.hh): the
/// first row seeds the max; strictly-greater replaces (first index wins
/// ties). Zero-length sequences raise (all lengths must be > 0).
pub fn reduce_max(x: &Array2<f32>, lengths: &[usize]) -> Result<Array2<f32>> {
    let mut out = Array2::<f32>::zeros((lengths.len(), x.ncols()));
    let mut start = 0usize;
    for (i, &l) in lengths.iter().enumerate() {
        if l == 0 {
            return Err(Error::Unsupported("reduce_max: all sequence lengths must be > 0".into()));
        }
        if start + l > x.nrows() {
            return Err(Error::Unsupported("reduce_max: lengths must sum up to the number of rows".into()));
        }
        {
            let mut acc = out.row_mut(i);
            acc.assign(&x.row(start));
            for r in start + 1..start + l {
                let row = x.row(r);
                for c in 0..acc.len() {
                    if row[c] > acc[c] {
                        acc[c] = row[c];
                    }
                }
            }
        }
        start += l;
    }
    Ok(out)
}

/// thinc `Ops.sigmoid` (not inplace): clip to [-20, 20], then
/// `1 / (1 + exp(-x))`.
pub fn sigmoid(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|v| {
        let v = v.clamp(-20.0, 20.0);
        1.0 / (1.0 + (-v).exp())
    })
}
