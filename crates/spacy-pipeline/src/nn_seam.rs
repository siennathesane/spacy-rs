//! The doc -> feature-id glue between spacy-pipeline components and
//! spacy-nn model graphs for components owned HERE (tok2vec, Senter,
//! Morphologizer). Tagger/Parser/Ner scoring logic lives in spacy-syntax.
//!
//! spaCy's serialized `Tagger.v2` / `Tok2Vec.v2` graphs begin with a
//! `FeatureExtractor` layer whose `attrs` name the per-token columns
//! (e.g. NORM/PREFIX/SUFFIX/SHAPE/SPACY for MultiHashEmbed). thinc forwards
//! `Doc` objects into that layer; in Rust the equivalent seam is building
//! the (n_tokens, n_cols) int matrix here, exactly mirroring
//! `Doc.to_array` column semantics: string attributes carry their lexeme
//! hashes (NORM/PREFIX/SUFFIX/SHAPE/LOWER/ORTH), boolean flags encode as
//! 1/0 (SPACY, IS_SPACE, IS_*).

use crate::{Doc, Error, Result};
use spacy_nn::{Input, Ints2, Layer};

/// Find the FeatureExtractor columns in a graph (first match, DFS).
pub fn feature_columns(layer: &Layer) -> Option<Vec<String>> {
    match layer {
        Layer::ExtractFeatures { columns } => Some(columns.clone()),
        Layer::Chain(xs) => xs.iter().find_map(feature_columns),
        Layer::Concat(xs) => xs.iter().find_map(feature_columns),
        Layer::WithArray { inner, .. } => feature_columns(inner),
        Layer::Residual(inner) => feature_columns(inner),
        Layer::ParserModel { tok2vec, .. } => feature_columns(tok2vec),
        _ => None,
    }
}

/// (n_tokens, n_cols) feature ids for one doc, mirroring Doc.to_array.
pub fn feature_ids(doc: &Doc, columns: &[String]) -> Result<Ints2> {
    let mut data = Vec::with_capacity(doc.len() * columns.len());
    for i in 0..doc.len() {
        let lex = doc.vocab.get_lexeme(doc.words[i]);
        for col in columns {
            data.push(match col.as_str() {
                "ORTH" => doc.words[i],
                "LOWER" => lex.lower,
                // token.pyx norm: the token-level override wins when set
                // (c.norm != 0 else c.lex.norm) — the tokenizer's fused
                // exception tokens write it via Doc::set_norm_override;
                // FeatureExtractor sees Doc.to_array, which honors it.
                "NORM" | "NORM_" | "NORM (with exceptions)" => {
                    let override_norm = doc.norms_override.get(i).copied().unwrap_or(0);
                    if override_norm != 0 {
                        override_norm
                    } else {
                        lex.norm
                    }
                }
                "SHAPE" => lex.shape,
                "PREFIX" => lex.prefix,
                "SUFFIX" => lex.suffix,
                "LENGTH" => lex.length as u64,
                "ID" => i as u64,
                "SPACY" => doc.spaces[i] as u64,
                // IS_SPACE is the lexeme flag (token text is all whitespace),
                // NOT the trailing-space bool — token.pyx reads the flag.
                "IS_SPACE" => lex.flags.is_space as u64,
                "IS_ALPHA" => lex.flags.is_alpha as u64,
                "IS_ASCII" => lex.flags.is_ascii as u64,
                "IS_DIGIT" => lex.flags.is_digit as u64,
                "IS_LOWER" => lex.flags.is_lower as u64,
                "IS_PUNCT" => lex.flags.is_punct as u64,
                "IS_TITLE" => lex.flags.is_title as u64,
                "IS_UPPER" => lex.flags.is_upper as u64,
                "LIKE_URL" => lex.flags.like_url as u64,
                "LIKE_NUM" => lex.flags.like_num as u64,
                "LIKE_EMAIL" => lex.flags.like_email as u64,
                "IS_STOP" => lex.flags.is_stop as u64,
                "IS_BRACKET" => lex.flags.is_bracket as u64,
                "IS_QUOTE" => lex.flags.is_quote as u64,
                "IS_LEFT_PUNCT" => lex.flags.is_left_punct as u64,
                "IS_RIGHT_PUNCT" => lex.flags.is_right_punct as u64,
                "IS_CURRENCY" => lex.flags.is_currency as u64,
                other => {
                    return Err(Error::Unsupported(format!(
                        "feature column '{other}' not mapped"
                    )))
                }
            });
        }
    }
    let n_cols = columns.len();
    Ok(Ints2 { data, n_cols })
}

/// Run a Tagger.v2-style graph (FeatureExtractor -> embed -> encode ->
/// output) over one doc and return the argmax label per token. This is the
/// predict seam for Senter and Morphologizer (and any single-doc tagging
/// model owned here).
pub fn argmax_scores(model: &Layer, doc: &Doc) -> Result<Vec<usize>> {
    let columns = feature_columns(model)
        .ok_or_else(|| Error::Unsupported("model graph has no FeatureExtractor".into()))?;
    let input = Input::ListInts2(vec![feature_ids(doc, &columns)?]);
    match model.forward(&input)? {
        Input::Array2(scores) => {
            let n_labels = scores.ncols();
            let mut out = Vec::with_capacity(scores.nrows());
            for row in scores.rows() {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best = j;
                    }
                }
                let _ = n_labels;
                out.push(best);
            }
            Ok(out)
        }
        other => Err(Error::Unsupported(format!(
            "tagging model forward returned {other:?}; expected Array2"
        ))),
    }
}

/// Run a Tok2Vec.v2 graph over one doc, returning the encoded tensor
/// (n_tokens, width) — the doc.tensor equivalent handed to listener models.
pub fn encode_docs(model: &Layer, doc: &Doc) -> Result<ndarray::Array2<f32>> {
    let columns = feature_columns(model)
        .ok_or_else(|| Error::Unsupported("tok2vec graph has no FeatureExtractor".into()))?;
    let input = Input::ListInts2(vec![feature_ids(doc, &columns)?]);
    match model.forward(&input)? {
        Input::Array2(out) => Ok(out),
        Input::List2(mut xs) if xs.len() == 1 => Ok(xs.remove(0)),
        Input::Ragged { data, lengths } if lengths == [doc.len()] => Ok(data),
        other => Err(Error::Unsupported(format!(
            "tok2vec forward returned {other:?}; expected per-doc Array2"
        ))),
    }
}
