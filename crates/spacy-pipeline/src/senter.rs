//! Port of `spacy/pipeline/senter.pyx` (SentenceRecognizer, inference).
//! A Tagger.v2-style model with labels ["", "true"]: per-token binary
//! prediction of sentence starts; `set_annotations` writes sent_start
//! (tag_id == 1 -> True, else False) unless the doc already has an
//! annotation and overwrite is false.
//!
//! en_core_web_sm ships the senter DISABLED (config [nlp] disabled =
//! ["senter"]; the parser sets sentence boundaries), so load_model_dir
//! never constructs it — this type is wired for packages that enable it.

use crate::{Doc, Pipe, Result};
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
}

impl Pipe for Senter {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        if !self.overwrite && doc.has_annotation(spacy_core::doc::DocAttr::SentStart, false) {
            // has_annotation("SENT_START") and no overwrite: leave as-is
            return Ok(());
        }
        // predict: argmax per token through the NN seam (spacy-nn forward)
        let tag_ids = crate::nn_seam::argmax_scores(&self.model, doc)?;
        // set_annotations (senter.pyx): tag_id == 1 -> start, else explicit
        // non-start; already-set boundaries are only replaced with overwrite
        for (j, tag_id) in tag_ids.iter().enumerate() {
            if doc.is_sent_start(j).is_none() || self.overwrite {
                doc.set_sent_start(j, Some(*tag_id == 1));
            }
        }
        Ok(())
    }
}
