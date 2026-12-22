//! The transformer pipeline component (factory "curated_transformer",
//! en_core_web_trf et al.). Wraps [`spacy_trf::TransformerPipe`] — the pure
//! Rust RoBERTa/ByteBPE encoder — and adapts [`Doc`] tokens to
//! [`spacy_trf::pipeline::TokenInput`].
//!
//! spacy-trf deliberately does NOT depend on spacy-core, so the adapter
//! lives here (per `byte_bpe_encoder_forward` in spacy-curated-transformers):
//! - `is_space`: the lexeme flag (token text is all whitespace — Python's
//!   `token.is_space` reads the same flag);
//! - `prev_trailing_ws`: the FULL trailing-whitespace text of the previous
//!   token (`doc[idx - 1].whitespace_`, not just the boolean space flag),
//!   "" for token 0 — GPT-2/RoBERTa tokenization keeps the preceding space.
//!
//! `process` stores the mean-pooled per-token vectors (n_tokens, 768) in the
//! same cache the Tok2Vec component uses; downstream Tagger/Parser/Ner
//! models are Tok2VecListener-shaped (LastTransformerLayerListener) and
//! consume it through the shared-tensor seam in `Language::pipe`.

use crate::{Doc, Error, Pipe, Result};
use std::sync::{Arc, Mutex};

pub struct Transformer {
    pub name: String,
    pub model: Arc<spacy_trf::pipeline::TransformerPipe>,
    /// Per-token vectors of the most recently processed doc
    /// (`doc._.trf_data` pooled equivalent; listener seam input).
    pub cache: Mutex<Option<ndarray::Array2<f32>>>,
}

impl Transformer {
    pub fn new(name: &str, model: spacy_trf::pipeline::TransformerPipe) -> Transformer {
        Transformer {
            name: name.to_string(),
            model: Arc::new(model),
            cache: Mutex::new(None),
        }
    }

    /// Pooled token vectors for the most recently processed doc.
    pub fn last_tensor(&self) -> Option<ndarray::Array2<f32>> {
        self.cache.lock().ok().and_then(|c| c.clone())
    }
}

/// Doc -> TokenInput adapter (see module docs). Returns an error only for
/// lexeme lookups failing, which cannot happen for tokenized words.
pub fn token_inputs(doc: &Doc) -> Vec<spacy_trf::pipeline::TokenInput<'_>> {
    let n = doc.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lex = doc.vocab.get_lexeme(doc.words[i]);
        let prev_trailing_ws = if i == 0 {
            ""
        } else {
            doc.token(i - 1).whitespace_()
        };
        out.push(spacy_trf::pipeline::TokenInput::new(
            doc.word(i),
            lex.flags.is_space,
            prev_trailing_ws,
        ));
    }
    out
}

impl Pipe for Transformer {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        let inputs = token_inputs(doc);
        let out = self.model.process(&inputs).map_err(Error::Trf)?;
        *self
            .cache
            .lock()
            .map_err(|_| Error::Component("transformer cache poisoned".into()))? =
            Some(out.token_vectors);
        Ok(())
    }
}

impl From<Transformer> for crate::Component {
    fn from(t: Transformer) -> crate::Component {
        crate::Component::Transformer(t)
    }
}
