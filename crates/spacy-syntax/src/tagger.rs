//! Port of the inference path of `spacy/pipeline/tagger.pyx` (predict +
//! `_scores2guesses` + `set_annotations`) combined with the tag-map
//! application the pipeline performs through the attribute ruler
//! (`spacy/pipeline/attributeruler.py::load_from_tag_map` /
//! `set_annotations`), spaCy v3.8.21.
//!
//! In the Python pipeline the tagger only writes `token.tag`
//! (`doc.c[j].tag = strings[labels[tag_id]]`); the fine-tag -> POS + morph
//! mapping from `tagger/tag_map.json` is applied afterwards by the attribute
//! ruler, pattern-matching the final TAG of every token. This module fuses
//! both steps into `Tagger::tag` / `Tagger::tag_with_scores` — the observable
//! Doc result is identical: tag hash, then POS + morph hashes for every token
//! whose final tag has a tag-map entry (morph hashes are already canonical
//! `Field=Value|...` ids produced by `Morphology.add`).
//!
//! Label order comes from the model file (`Tagger.labels` == cfg["labels"],
//! written at training time), never from the config — callers must pass the
//! model's own label list.

use crate::{Error, Result};
use spacy_core::{Doc, HashT, TagMap, UNSET};
use ndarray::Array2;
use spacy_nn::Layer;
use std::sync::Arc;

/// Tagger component (inference).
#[derive(Debug, Clone, Default)]
pub struct Tagger {
    /// Full tagger model (`spacy.Tagger.v2`: chain(tok2vec, softmax)).
    /// `None` (or a Layer whose forward is still `todo!()` in spacy-nn)
    /// means callers must use [`Tagger::tag_with_scores`].
    pub model: Option<Arc<Layer>>,
    /// Fine tags in model-output order (from the model file).
    pub labels: Vec<String>,
    /// `vocab.strings[label]` for each label, parallel to `labels`.
    pub label_hashes: Vec<HashT>,
    /// tag_map from `tagger/tag_map.json` (via spacy-core `Morphology`):
    /// tag hash -> (POS hash, canonical morph hash).
    pub tag_map: TagMap,
    /// `cfg["overwrite"]`: overwrite preset tags (default false in v3).
    pub overwrite: bool,
}

impl Tagger {
    /// Production construction: intern each label through the vocab.
    pub fn new(model: Option<Arc<Layer>>, labels: Vec<String>, vocab: &spacy_core::Vocab) -> Tagger {
        let label_hashes = labels.iter().map(|l| vocab.strings.add(l)).collect();
        Tagger {
            model,
            labels,
            label_hashes,
            tag_map: TagMap::default(),
            overwrite: false,
        }
    }

    /// Fixture path: precomputed label hashes (order preserved).
    pub fn with_label_hashes(
        labels: Vec<String>,
        label_hashes: Vec<HashT>,
        tag_map: TagMap,
        overwrite: bool,
    ) -> Tagger {
        assert_eq!(labels.len(), label_hashes.len());
        Tagger {
            model: None,
            labels,
            label_hashes,
            tag_map,
            overwrite,
        }
    }

    /// Run the tagger model on a batch input (the serialized graph is
    /// chain(tok2vec, softmax), whose forward yields the concatenated
    /// (n_tokens, n_labels) score matrix). Errors if no model is set; the
    /// forward itself is pending in spacy-nn (`Layer::forward` is `todo!()`),
    /// so until that lands use [`Tagger::tag_with_scores`].
    pub fn scores(&self, input: &spacy_nn::Input) -> Result<Array2<f32>> {
        let layer = self
            .model
            .as_ref()
            .ok_or_else(|| Error::Unsupported("Tagger has no model; use tag_with_scores".into()))?;
        match layer.forward(input)? {
            spacy_nn::Input::Array2(a) => Ok(a),
            other => Err(Error::Unsupported(format!(
                "tagger forward returned {other:?}; expected Array2"
            ))),
        }
    }

    /// Port of `Tagger.predict` + `set_annotations` + attribute-ruler tag-map
    /// application, on a precomputed (n_tokens, n_labels) score matrix.
    pub fn tag_with_scores(&self, doc: &mut Doc, scores: &Array2<f32>) -> Result<()> {
        if scores.nrows() != doc.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![doc.len(), self.labels.len()],
                got: vec![scores.nrows(), scores.ncols()],
            });
        }
        // _scores2guesses: numpy argmax per row (first maximum wins).
        let mut guesses = vec![0usize; doc.len()];
        for (i, row) in scores.rows().into_iter().enumerate() {
            let mut best = 0usize;
            for j in 1..row.len() {
                if row[j] > row[best] {
                    best = j;
                }
            }
            guesses[i] = best;
        }
        self.apply_guesses(doc, &guesses)
    }

    /// Port of `Tagger.set_annotations` (tags only) + tag-map application.
    pub fn apply_guesses(&self, doc: &mut Doc, guesses: &[usize]) -> Result<()> {
        if guesses.len() != doc.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![doc.len()],
                got: vec![guesses.len()],
            });
        }
        for (j, &tag_id) in guesses.iter().enumerate() {
            if tag_id >= self.label_hashes.len() {
                return Err(Error::UnknownLabel(format!(
                    "tag id {tag_id} out of range ({} labels)",
                    self.label_hashes.len()
                )));
            }
            // `if doc.c[j].tag == 0 or overwrite: doc.c[j].tag = strings[labels[tag_id]]`
            if doc.tags[j] == UNSET || self.overwrite {
                doc.tags[j] = self.label_hashes[tag_id];
            }
        }
        // Attribute ruler: pattern [{"TAG": <final tag>}] -> POS + MORPH.
        for j in 0..doc.len() {
            if let Some(&(pos, morph)) = self.tag_map.entries.get(&doc.tags[j]) {
                doc.pos[j] = pos;
                doc.morphs[j] = morph;
            }
        }
        Ok(())
    }
}
