//! Port of `spacy/pipeline/senter.pyx` (SentenceRecognizer, inference).
//! `SentenceRecognizer.labels` is the fixed pair ("I", "S") — tag_id 1
//! ("S") marks a sentence start; `predict` is the per-token argmax of the
//! Tagger.v2 model and `set_annotations` (senter.pyx 96-127) writes
//! `sent_start = 1`/`-1` per token: a token's existing boundary only
//! survives when `cfg["overwrite"]` is false and it was already set
//! (`doc.c[j].sent_start == 0 or overwrite`). There is NO doc-level
//! has_annotation guard — predict always runs.
//!
//! No released v3 core package ships senter enabled: every * core _sm/md/lg
//! carries `disabled = ["senter"]` (the parser sets sentence boundaries) and
//! trf packages have no senter at all, so `load_model_dir` normally never
//! constructs it. Coverage: `tests/senter.rs` replays a trained
//! enabled-senter package (sv tokenizer), and
//! `scratch/textcat_spanruler_senter/verify_senter_realmodel.sh` runs the
//! enabled-senter copy of sv_core_news_sm against Python (6/6 texts exact,
//! tok2vec->tagger->morphologizer->parser->lemmatizer->senter->
//! attribute_ruler->ner pipeline shape).

use crate::{Doc, Error, Pipe, Result};
use std::sync::Arc;

pub struct Senter {
    pub name: String,
    pub overwrite: bool,
    pub model: Arc<spacy_nn::Layer>,
}

impl Senter {
    pub fn new(name: &str, model: Arc<spacy_nn::Layer>, overwrite: bool) -> Senter {
        Senter {
            name: name.to_string(),
            overwrite,
            model,
        }
    }

    /// True when the serialized model is a Tok2VecListener graph (no
    /// FeatureExtractor): `Language::pipe` must feed the shared upstream
    /// tensor through [`Senter::process_with_tensor`] instead of running the
    /// embedded-tok2vec feature-id path in [`Senter::process`].
    pub fn is_listener(&self) -> bool {
        crate::nn_seam::feature_columns(&self.model).is_none()
    }
}

impl Pipe for Senter {
    fn name(&self) -> &str {
        &self.name
    }

    /// `__call__` = predict + set_annotations (no doc-level annotation
    /// guard — the overwrite check is per-token inside set_annotations).
    fn process(&self, doc: &mut Doc) -> Result<()> {
        // predict: argmax per token through the NN seam (spacy-nn forward)
        let tag_ids = crate::nn_seam::argmax_scores(&self.model, doc)?;
        self.set_annotations(doc, &tag_ids)
    }
}

impl Senter {
    /// Listener seam: score the doc through the Tok2VecListener graph with
    /// the shared upstream tensor, then `set_annotations`.
    pub fn process_with_tensor(&self, doc: &mut Doc, tokvecs: &ndarray::Array2<f32>) -> Result<()> {
        let scores = self.model.forward(&spacy_nn::Input::Array2(tokvecs.clone()))?;
        let scores = match scores {
            spacy_nn::Input::Array2(a) => a,
            spacy_nn::Input::List2(mut xs) if xs.len() == 1 => xs.remove(0),
            other => {
                return Err(Error::Unsupported(format!(
                    "senter forward returned {other:?}; expected per-doc Array2"
                )))
            }
        };
        let tag_ids: Vec<usize> = scores
            .rows()
            .into_iter()
            .map(|row| {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best = j;
                    }
                }
                best
            })
            .collect();
        self.set_annotations(doc, &tag_ids)
    }

    /// `SentenceRecognizer.set_annotations`: tag_id == 1 -> start, else
    /// explicit non-start; only unset boundaries change without overwrite.
    fn set_annotations(&self, doc: &mut Doc, tag_ids: &[usize]) -> Result<()> {
        for (j, tag_id) in tag_ids.iter().enumerate() {
            if doc.is_sent_start(j).is_none() || self.overwrite {
                doc.set_sent_start(j, Some(*tag_id == 1));
            }
        }
        Ok(())
    }
}
