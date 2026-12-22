//! Port of the inference path of `spacy/ml/parser_model.pyx` +
//! `PrecomputableAffine` (`spacy/ml/_precomputable_affine.py`) +
//! `build_tb_parser_model` (`spacy/ml/models/parser.py`), spaCy v3.8.21.
//!
//! The faithful shape of the parser/NER step model (replacing the scaffold's
//! `model: Arc<Layer>` placeholder — see crate docs):
//!
//! ```text
//! docs ──tok2vec──> tokvecs (n_tokens, nI)          [Arc<Layer>, pending spacy-nn]
//!        ──PrecomputableAffine──> cached (n_tokens+1, nF, nO*nP)  [pad + tokvecs @ W_flat.T]
//! per state: gather nF rows + bias -> maxout/relu -> [upper Linear] -> scores (n_classes)
//! unseen classes -> global min score
//! ```
//!
//! `tok2vec` stays an `Option<Arc<spacy_nn::Layer>>` because spacy-nn's
//! `Layer::forward` is not ported yet; everything below it is exact and
//! differentially tested against the real `ParserStepModel`.

use crate::{Error, Result};
use crate::state::State;
use ndarray::{Array1, Array2, Array3};
use spacy_nn::Layer;
use std::sync::Arc;

/// Nonlinearity between the state vector and the scores, chosen at model
/// build time (`ParserStepModel.__init__`): `nP >= 2` -> maxout;
/// `nP == 1 && has_upper` -> identity; `nP == 1 && !has_upper` -> relu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Activation {
    #[default]
    Maxout,
    Relu,
    Identity,
}

/// Choose the activation exactly as `ParserStepModel.__init__` does.
pub fn activation_for(n_p: usize, has_upper: bool) -> Activation {
    if n_p >= 2 {
        Activation::Maxout
    } else if has_upper {
        Activation::Identity
    } else {
        Activation::Relu
    }
}

/// The transition-based parser step model (parser and NER share it).
#[derive(Debug, Clone, Default)]
pub struct ParserModel {
    /// tok2vec graph (`chain(tok2vec, list2array, Linear(hidden))`). `None`
    /// while spacy-nn cannot deserialize/run it.
    pub tok2vec: Option<Arc<Layer>>,
    /// Number of state feature tokens (`nF`: 8 parser / 3 NER without
    /// `extra_state_tokens`; 13 / 6 with).
    pub n_f: usize,
    /// Hidden width (`nO`).
    pub n_o: usize,
    /// Maxout pieces (`nP`).
    pub n_p: usize,
    /// `PrecomputableAffine` W, flattened (nF*nO*nP, nI) row-major — i.e.
    /// Python's `W.reshape((nF*nO*nP, nI))` of the (nF, nO, nP, nI) param.
    pub lower_w: Option<Array2<f32>>,
    /// `PrecomputableAffine` pad, (nF, nO*nP) — the row used for missing
    /// (id == -1) features. Row 0 of `cached`.
    pub lower_pad: Option<Array2<f32>>,
    /// `PrecomputableAffine` bias, (nO, nP); flattened row-major when added.
    pub lower_b: Option<Array2<f32>>,
    pub activation: Activation,
    /// Upper classification Linear: W is (n_classes, nO) (`nO` = hidden
    /// width), b (n_classes). `scores = hiddens @ W.T + b`.
    pub upper_w: Option<Array2<f32>>,
    pub upper_b: Option<Vec<f32>>,
    /// Per-class seen mask (1.0 = seen). Unseen classes are floored to the
    /// global minimum score each step.
    pub seen_classes: Vec<f32>,
    pub n_classes: usize,
    /// Precomputed per-(token, feature) rows, shape
    /// (n_tokens + 1, nF, nO*nP): row 0 is the pad, token t lives at row
    /// t + 1. Built by [`ParserModel::precompute`], or injected directly
    /// (tests / when tokvecs come from an upstream tok2vec pipe).
    pub cached: Option<Array3<f32>>,
}

impl ParserModel {
    /// Assemble a model from raw parameters (the deserialization seam for
    /// spacy-pipeline).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tok2vec: Option<Arc<Layer>>,
        n_f: usize,
        n_o: usize,
        n_p: usize,
        lower_w: Array2<f32>,
        lower_pad: Array2<f32>,
        lower_b: Array2<f32>,
        upper_w: Option<Array2<f32>>,
        upper_b: Option<Vec<f32>>,
        seen_classes: Vec<f32>,
        n_classes: usize,
    ) -> ParserModel {
        let activation = activation_for(n_p, upper_w.is_some());
        ParserModel {
            tok2vec,
            n_f,
            n_o,
            n_p,
            lower_w: Some(lower_w),
            lower_pad: Some(lower_pad),
            lower_b: Some(lower_b),
            activation,
            upper_w,
            upper_b,
            seen_classes,
            n_classes,
            cached: None,
        }
    }

    /// Run the tok2vec graph. Requires `tok2vec` to be set; errors clearly
    /// while spacy-nn has not ported `Layer::forward` (which itself is
    /// `todo!()` — call sites behind this path will panic until then).
    pub fn tokvecs(&self, input: &spacy_nn::Input) -> Result<Array2<f32>> {
        let layer = self
            .tok2vec
            .as_ref()
            .ok_or_else(|| Error::Unsupported("ParserModel has no tok2vec layer".into()))?;
        let out = layer.forward(input)?;
        match out {
            spacy_nn::Input::Array2(a) => Ok(a),
            other => Err(Error::Unsupported(format!(
                "tok2vec forward returned {other:?}; expected Array2"
            ))),
        }
    }

    /// Port of `PrecomputableAffine.forward` + `precompute_hiddens` setup:
    /// `cached = concat(pad_row, tokvecs @ W_flat.T)` reshaped to
    /// (n_tokens + 1, nF, nO*nP).
    pub fn precompute(&mut self, tokvecs: &Array2<f32>) -> Result<()> {
        let w = self
            .lower_w
            .as_ref()
            .ok_or_else(|| Error::Unsupported("ParserModel has no lower weights".into()))?;
        let pad = self
            .lower_pad
            .as_ref()
            .ok_or_else(|| Error::Unsupported("ParserModel has no lower pad".into()))?;
        if w.ncols() != tokvecs.ncols() {
            return Err(Error::ShapeMismatch {
                expected: vec![w.nrows(), w.ncols()],
                got: vec![tokvecs.nrows(), tokvecs.ncols()],
            });
        }
        let n_tok = tokvecs.nrows();
        let flat = w.nrows(); // nF * nO * nP
        let mut cached = Array3::<f32>::zeros((n_tok + 1, self.n_f, self.n_o * self.n_p));
        // tokens @ W.T
        let body = tokvecs.dot(&w.t());
        // body is (n_tokens, nF*nO*nP); reshape into (n_tokens, nF, nO*nP)
        for t in 0..n_tok {
            for r in 0..flat {
                let f = r / (self.n_o * self.n_p);
                let c = r % (self.n_o * self.n_p);
                cached[[t + 1, f, c]] = body[[t, r]];
            }
        }
        // pad row
        for f in 0..self.n_f.min(pad.nrows()) {
            for c in 0..(self.n_o * self.n_p).min(pad.ncols()) {
                cached[[0, f, c]] = pad[[f, c]];
            }
        }
        self.cached = Some(cached);
        Ok(())
    }

    fn cached(&self) -> Result<&Array3<f32>> {
        let _g = crate::prof::Guard::new(&crate::prof::T_CACHED);
        self.cached
            .as_ref()
            .ok_or_else(|| Error::Unsupported(
                "ParserModel feature table not precomputed: call precompute(tokvecs) first"
                    .into(),
            ))
    }

    /// Port of `predict_states` (parser_model.pyx): per state gather the nF
    /// feature rows (missing ids use the pad row 0), sum + bias, apply the
    /// nonlinearity, optionally project through the upper Linear, then floor
    /// unseen classes to the global minimum. Returns (n_states, n_classes).
    pub fn predict_scores(&self, states: &[&State]) -> Result<Array2<f32>> {
        let _gp = crate::prof::Guard::new(&crate::prof::T_SCORE);
        let cached = self.cached()?;
        let n_states = states.len();
        let n_op = self.n_o * self.n_p;
        let mut hiddens = Array2::<f32>::zeros((n_states, self.n_o));
        let mut ids = vec![0i32; self.n_f];
        for (b, st) in states.iter().enumerate() {
            st.set_context_tokens(&mut ids);
            // sum_state_features: one row-slice per feature, plus bias.
            let mut acc = Array1::<f32>::zeros(n_op);
            for (f, &id) in ids.iter().enumerate() {
                let row = if id < 0 { 0usize } else { id as usize + 1 };
                if row >= cached.shape()[0] {
                    return Err(Error::BadState(format!(
                        "feature token id {id} out of range for cached table ({} rows)",
                        cached.shape()[0]
                    )));
                }
                let feat = cached.slice(ndarray::s![row, f, ..]);
                acc += &feat;
            }
            if let Some(bias) = &self.lower_b {
                for c in 0..n_op.min(bias.len()) {
                    acc[c] += bias.as_slice().unwrap()[c];
                }
            }
            match self.activation {
                Activation::Maxout => {
                    for j in 0..self.n_o {
                        let mut best = acc[j * self.n_p];
                        for p in 1..self.n_p {
                            let v = acc[j * self.n_p + p];
                            if v > best {
                                best = v;
                            }
                        }
                        hiddens[[b, j]] = best;
                    }
                }
                Activation::Relu => {
                    for j in 0..self.n_o {
                        hiddens[[b, j]] = acc[j].max(0.0);
                    }
                }
                Activation::Identity => {
                    for j in 0..self.n_o {
                        hiddens[[b, j]] = acc[j];
                    }
                }
            }
        }
        self.scores_from_hiddens(&hiddens)
    }

    /// Upper projection + unseen-class masking, shared by `predict_scores`.
    pub fn scores_from_hiddens(&self, hiddens: &Array2<f32>) -> Result<Array2<f32>> {
        let scores = match (&self.upper_w, &self.upper_b) {
            (Some(w), Some(b)) => {
                if w.ncols() != hiddens.ncols() {
                    return Err(Error::ShapeMismatch {
                        expected: vec![w.nrows(), w.ncols()],
                        got: vec![hiddens.nrows(), hiddens.ncols()],
                    });
                }
                let mut s = hiddens.dot(&w.t());
                for mut row in s.rows_mut() {
                    for (c, &bias) in b.iter().enumerate() {
                        if c < row.len() {
                            row[c] += bias;
                        }
                    }
                }
                s
            }
            _ => {
                // No upper layer: the state vector *is* the score vector.
                hiddens.clone()
            }
        };
        // Set unseen classes to the minimum score (numpy.nanmin semantics:
        // ignore NaNs; plain min when none present).
        if self.seen_classes.len() >= self.n_classes
            && self.seen_classes[..self.n_classes].iter().any(|&m| m == 0.0)
        {
            let mut min_ = f32::INFINITY;
            for &v in scores.iter() {
                if !v.is_nan() && v < min_ {
                    min_ = v;
                }
            }
            if min_.is_infinite() {
                min_ = f32::NAN;
            }
            let mut scores = scores;
            for (j, &seen) in self.seen_classes[..self.n_classes].iter().enumerate() {
                if seen == 0.0 {
                    let mut col = scores.column_mut(j);
                    for v in col.iter_mut() {
                        *v = min_;
                    }
                }
            }
            return Ok(scores);
        }
        Ok(scores)
    }
}
