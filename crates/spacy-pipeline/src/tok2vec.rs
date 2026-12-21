//! The shared tok2vec pipeline component (factory "tok2vec"). In spaCy it
//! is a real pipeline entry whose predict pass encodes each doc once and
//! feeds Tok2VecListener-based models downstream (tagger/parser in
//! en_core_web_sm share the upstream named "tok2vec"; ner and senter embed
//! their own tok2vec chains instead).
//!
//! `process` runs the encoded graph (spacy-nn forward) over the doc's
//! feature ids and caches the (n_tokens, width) tensor — the doc.tensor
//! equivalent that listener models consume downstream.

use crate::{Doc, Pipe, Result};
use std::sync::{Arc, Mutex};

pub struct Tok2Vec {
    pub name: String,
    pub model: Arc<spacy_nn::Layer>,
    /// Most recent doc encoding (single-doc inference, like spaCy's
    /// batch-of-one); consumed by listener models via Language.upstreams.
    pub cache: Mutex<Option<ndarray::Array2<f32>>>,
}

impl Tok2Vec {
    pub fn new(name: &str, model: Arc<spacy_nn::Layer>) -> Tok2Vec {
        Tok2Vec {
            name: name.to_string(),
            model,
            cache: Mutex::new(None),
        }
    }

    /// Encoded tensor for the most recently processed doc.
    pub fn last_tensor(&self) -> Option<ndarray::Array2<f32>> {
        self.cache.lock().ok().and_then(|c| c.clone())
    }
}

impl Pipe for Tok2Vec {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        let tensor = crate::nn_seam::encode_docs(&self.model, doc)?;
        *self
            .cache
            .lock()
            .map_err(|_| crate::Error::Component("tok2vec cache poisoned".into()))? =
            Some(tensor);
        Ok(())
    }
}
