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
            // labels_pos values are `POS_IDS[pos]` string-store ids (ints in
            // the serialized cfg; e.g. PUNCT -> 97). Older handsaved files
            // could carry the POS string — hash those.
            let pos = lp
                .get(label)
                .map(|p| match p {
                    serde_json::Value::Number(_) => p
                        .as_u64()
                        .ok_or_else(|| Error::BadModel("morphologizer labels_pos id negative".into())),
                    serde_json::Value::String(s) => Ok(spacy_strings::hash_string(s.as_bytes())),
                    _ => Err(Error::BadModel("morphologizer labels_pos value must be an id or string".into())),
                })
                .transpose()?
                .unwrap_or_else(|| spacy_strings::hash_string(b""));
            labels_pos.push(pos);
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
        // owned by spacy-nn; this call is the embedded-tok2vec seam.
        let scores = self.predict(doc)?;
        self.process_with_scores(doc, &scores)
    }
}

impl Morphologizer {
    /// True when the serialized model is a Tok2VecListener graph (no
    /// FeatureExtractor): it needs the shared upstream tensor fed through
    /// [`Morphologizer::scores_from_tensor`] by `Language::pipe` instead of
    /// doc feature ids.
    pub fn is_listener(&self) -> bool {
        crate::nn_seam::feature_columns(&self.model).is_none()
    }

    /// Seam: per-token argmax over the model scores (spacy-nn forward), for
    /// models whose graph embeds a FeatureExtractor (runs its own tok2vec
    /// over doc feature ids).
    fn predict(&self, doc: &Doc) -> Result<Vec<usize>> {
        crate::nn_seam::argmax_scores(&self.model, doc)
    }

    /// Listener seam: score the doc through the Tok2VecListener graph with
    /// the shared upstream tensor (`Tagger.predict` on a batch-of-one list
    /// of tokvecs), then argmax per token.
    pub fn scores_from_tensor(&self, tokvecs: &ndarray::Array2<f32>) -> Result<Vec<usize>> {
        let scores = self.model.forward(&spacy_nn::Input::Array2(tokvecs.clone()))?;
        let scores = match scores {
            spacy_nn::Input::Array2(a) => a,
            spacy_nn::Input::List2(mut xs) if xs.len() == 1 => xs.remove(0),
            other => {
                return Err(Error::Unsupported(format!(
                    "morphologizer forward returned {other:?}; expected per-doc Array2"
                )))
            }
        };
        Ok(scores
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
            .collect())
    }

    /// `predict` (argmax ids) + `set_annotations` — morph features (via the
    /// Morphology canonicalization) and POS per token.
    pub fn process_with_scores(&self, doc: &mut Doc, scores: &[usize]) -> Result<()> {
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
