//! spaCy's PrecomputableAffine (spacy/ml/_precomputable_affine.py) + the
//! parser state-to-hidden step from spacy/ml/parser_model.pyx. Forward only.
//!
//! The syntax/parse crates should use [`PrecomputableAffine::hidden_for_states`]
//! together with the tok2vec sub-network and the upper `Linear` layer exposed by
//! `Layer::ParserModel` (see `from_thinc_bytes`).

use crate::ops;
use crate::{Error, Result};
use ndarray::Array2;

#[derive(Debug, Clone)]
pub struct PrecomputableAffine {
    /// (nF*nO*nP, nI): C-order flatten of the serialized (nF, nO, nP, nI) W.
    pub w: Array2<f32>,
    /// (nO*nP): C-order flatten of the serialized (nO, nP) bias.
    pub b: Vec<f32>,
    /// (nF*nO*nP): flatten of the serialized (1, nF, nO, nP) padding row.
    pub pad: Vec<f32>,
    pub n_f: usize,
    pub n_o: usize,
    pub n_p: usize,
    pub n_i: usize,
}

impl PrecomputableAffine {
    /// `PrecomputableAffine.forward`: tokvecs (nB, nI) -> cached (nB+1, nF*nO*nP).
    /// Row 0 is the padding row; row (t+1) is token t's feature weights, i.e.
    /// cached[t+1] reshaped to (nF, nO*nP) holds per-feature weight slices.
    pub fn precompute(&self, tokvecs: &Array2<f32>) -> Result<Array2<f32>> {
        if tokvecs.ncols() != self.n_i {
            return Err(Error::ShapeMismatch {
                expected: vec![tokvecs.nrows(), self.n_i],
                got: vec![tokvecs.nrows(), tokvecs.ncols()],
            });
        }
        let width = self.n_f * self.n_o * self.n_p;
        let mut out = Array2::<f32>::zeros((tokvecs.nrows() + 1, width));
        out.slice_mut(ndarray::s![1.., ..])
            .assign(&ops::affine(tokvecs, &self.w, &[]));
        let mut pad_row = out.row_mut(0);
        for (dst, src) in pad_row.iter_mut().zip(&self.pad) {
            *dst = *src;
        }
        Ok(out)
    }

    /// parser_model.pyx `precompute_hiddens.__call__` (predict path):
    /// for each state, sum cached feature slices selected by `state_ids`
    /// (shape nS x nF, entries are token indices, -1 selects the padding row),
    /// add the bias, then apply the nonlinearity (`maxout` for nP>=2,
    /// identity otherwise; use `relu=false` to skip the ReLU variant used
    /// when nP<2 and there is no upper layer).
    ///
    /// NOTE: this recomputes the cached table from `tokvecs` on every call.
    /// The greedy loop calls this once per round — hoist the table with
    /// [`precompute`](Self::precompute) +
    /// [`hidden_for_states_with_table`](Self::hidden_for_states_with_table)
    /// (or [`precompute_hiddens`](Self::precompute_hiddens)) instead.
    pub fn hidden_for_states(
        &self,
        tokvecs: &Array2<f32>,
        state_ids: &[Vec<i64>],
        maxout: bool,
        relu: bool,
    ) -> Result<Array2<f32>> {
        let cached = self.precompute(tokvecs)?;
        self.hidden_for_states_with_table(&cached, state_ids, maxout, relu)
    }

    /// Gather variant over an already-built table — the per-parse form for
    /// the greedy loop (thousands of rounds must not rebuild the table).
    pub fn hidden_for_states_with_table(
        &self,
        cached: &Array2<f32>,
        state_ids: &[Vec<i64>],
        maxout: bool,
        relu: bool,
    ) -> Result<Array2<f32>> {
        let width = self.n_o * self.n_p;
        let row_stride = self.n_f * width; // cached row width (nF*nO*nP)
        let mut states = Array2::<f32>::zeros((state_ids.len(), width));
        for (s, ids) in state_ids.iter().enumerate() {
            if ids.len() != self.n_f {
                return Err(Error::ShapeMismatch {
                    expected: vec![self.n_f],
                    got: vec![ids.len()],
                });
            }
            let mut acc = vec![0.0f32; width];
            for (f, id) in ids.iter().enumerate() {
                let row: &[f32] = if *id < 0 {
                    &self.pad[f * width..(f + 1) * width]
                } else {
                    let tok = *id as usize;
                    if tok + 1 >= cached.nrows() {
                        return Err(Error::Unsupported(format!(
                            "state feature token index {tok} out of range"
                        )));
                    }
                    let base = (tok + 1) * row_stride + f * width;
                    &cached.as_slice().expect("contiguous")[base..base + width]
                };
                for (k, v) in row.iter().enumerate() {
                    acc[k] += v;
                }
            }
            for (k, v) in self.b.iter().enumerate() {
                acc[k] += v;
            }
            states
                .row_mut(s)
                .iter_mut()
                .zip(&acc)
                .for_each(|(dst, src)| *dst = *src);
        }
        if self.n_p >= 2 && maxout {
            let (best, _) = ops::maxout_rows(&states, self.n_o, self.n_p);
            Ok(best)
        } else if relu {
            states.mapv_inplace(|v| if v >= 0.0 { v } else { 0.0 });
            Ok(states)
        } else {
            Ok(states)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn precompute_pad_row_and_states() {
        // nF=2, nO=1, nP=2, nI=1: feature f has weights (t=f)/piece over (o,p)
        let w = Array2::from_shape_vec((2 * 1 * 2, 1), vec![0.0, 1.0, 2.0, 3.0]).unwrap();
        let pa = PrecomputableAffine {
            w,
            b: vec![10.0, 20.0],
            pad: vec![-1.0, -1.0, -2.0, -2.0],
            n_f: 2,
            n_o: 1,
            n_p: 2,
            n_i: 1,
        };
        let tokvecs = array![[1.0], [2.0]];
        let cached = pa.precompute(&tokvecs).unwrap();
        assert_eq!(cached.nrows(), 3);
        assert_eq!(cached.row(0).to_vec(), vec![-1.0, -1.0, -2.0, -2.0]);
        // token 0 (x=1): cached row = x * w rows [0, 1, 2, 3]
        assert_eq!(cached.row(1).to_vec(), vec![0.0, 1.0, 2.0, 3.0]);
        // token 1 (x=2)
        assert_eq!(cached.row(2).to_vec(), vec![0.0, 2.0, 4.0, 6.0]);

        // states: [-1, 0] -> pad f0 slice [-1,-1] + token0 f1 slice [2,3]
        // + bias [10,20] -> [11,22]; maxout over 2 pieces -> 22
        let h = pa
            .hidden_for_states(&tokvecs, &[vec![-1, 0]], true, false)
            .unwrap();
        assert_eq!(h.row(0).to_vec(), vec![22.0]);
    }
}
