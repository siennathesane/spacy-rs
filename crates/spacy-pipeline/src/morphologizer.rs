//! Port of `spacy/pipeline/morphologizer.pyx` (inference). The morphologizer
//! is a Tagger subclass: per-token argmax over morph+POS labels, then
//! `set_annotations` maps the label to morph features and POS via
//! `labels_morph` / `labels_pos` loaded from the component `cfg` JSON.
//!
//! NOT present in en_core_web_sm (it uses tagger + attribute_ruler), but
//! present in other packages, so construction is fully wired: `cfg` JSON in
//! the component dir supplies labels_morph (label -> morph features string)
//! and labels_pos (label -> POS hash), and `model` bytes go to the NN layer.

use crate::{Component, Doc, Error, Pipe, Result};
use std::sync::Arc;

pub struct Morphologizer {
    pub name: String,
    /// Label list in model output order (`labels_morph` keys).
    pub labels: Vec<String>,
    /// label -> morph features string (canonicalized on apply).
    pub labels_morph: Vec<String>,
    /// label -> POS hash (`labels_pos` values, interned at load).
    pub labels_pos: Vec<spacy_strings::HashT>,
    pub overwrite: bool,
    pub extend: bool,
    /// Scoring model seam (Tagger.v2 architecture): forward + argmax per
    /// token lives in the NN/syntax layer.
    pub model: Arc<spacy_nn::Layer>,
}

impl Morphologizer {
    /// Parse the component `cfg` JSON file
    /// ({"labels_morph": {label: morph}, "labels_pos": {label: POS}, ...}).
    /// Label order must match the model output dimension order, which is the
    /// insertion order of labels_morph as saved.
    pub fn from_cfg_model(name: &str, cfg_json: &serde_json::Value, model: Arc<spacy_nn::Layer>) -> Result<Morphologizer> {
        let mut labels = Vec::new();
        let mut labels_morph = Vec::new();
        let mut labels_pos = Vec::new();
        let empty = serde_json::Map::new();
        let lm = cfg_json
            .get("labels_morph")
            .and_then(|v| v.as_object())
            .unwrap_or(&empty);
        let lp = cfg_json
            .get("labels_pos")
            .and_then(|v| v.as_object())
            .unwrap_or(&empty);
        // Python serializes cfg with sorted keys; the MODEL's label order is
        // the order labels were added during training. The saved cfg dict
        // order IS that order for labels_morph/labels_pos (json object
        // preserves the Python dict insertion order; srsly.write_json does
        // not sort unless asked).
        for (label, morph) in lm {
            labels.push(label.clone());
            labels_morph.push(morph.as_str().unwrap_or("").to_string());
            let pos = lp.get(label).and_then(|p| p.as_str()).unwrap_or("");
            labels_pos.push(spacy_strings::hash_string(pos.as_bytes()));
        }
        let overwrite = cfg_json.get("overwrite").and_then(|v| v.as_bool()).unwrap_or(true);
        let extend = cfg_json.get("extend").and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(Morphologizer {
            name: name.to_string(),
            labels,
            labels_morph,
            labels_pos,
            overwrite,
            extend,
            model,
        })
    }
}

impl Pipe for Morphologizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        // predict: forward + argmax per token. The Layer forward pass is
        // owned by spacy-nn (still todo there); this call is the seam.
        let scores = self.predict(doc)?;
        for (j, tag_id) in scores.iter().enumerate() {
            if *tag_id >= self.labels.len() {
                return Err(Error::Component(format!(
                    "morphologizer label id {tag_id} out of range"
                )));
            }
            if doc.morphs[j] == spacy_core::UNSET || self.overwrite || self.extend {
                let existing = doc
                    .vocab
                    .strings
                    .get(doc.morphs[j])
                    .unwrap_or("")
                    .to_string();
                let new_morph = if self.overwrite && self.extend {
                    // morphologizer morph overwrites while extending
                    extend_morph(existing, self.labels_morph[*tag_id].clone())
                } else if self.extend {
                    // existing features preserved, new features added
                    extend_morph(self.labels_morph[*tag_id].clone(), existing)
                } else {
                    // clobber
                    self.labels_morph[*tag_id].clone()
                };
                let canonical = crate::morph::canonicalize_morph(&new_morph)?;
                doc.morphs[j] = doc.vocab.strings.add(&canonical);
            }
            if doc.pos[j] == spacy_core::UNSET || self.overwrite {
                doc.pos[j] = self.labels_pos[*tag_id];
            }
        }
        Ok(())
    }
}

impl Morphologizer {
    /// Seam: per-token argmax over the model scores (spacy-nn forward).
    fn predict(&self, doc: &Doc) -> Result<Vec<usize>> {
        crate::nn_seam::argmax_scores(&self.model, doc)
    }
}

fn extend_morph(base: String, extra: String) -> String {
    // merge two morph feature strings: base first, extra fills in
    let mut fields = crate::morph::feats_to_dict(&base).unwrap_or_default();
    for (f, v) in crate::morph::feats_to_dict(&extra).unwrap_or_default() {
        if !fields.iter().any(|(bf, _)| bf == &f) {
            fields.push((f, v));
        }
    }
    crate::morph::dict_to_feats(fields)
}

impl From<Morphologizer> for Component {
    fn from(m: Morphologizer) -> Component {
        Component::Morphologizer(m)
    }
}
