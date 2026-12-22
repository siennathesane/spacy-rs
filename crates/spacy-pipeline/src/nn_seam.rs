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
        Layer::WithGetItem { inner, .. } => feature_columns(inner),
        Layer::ParserModel { tok2vec, .. } => feature_columns(tok2vec),
        _ => None,
    }
}

/// Input width (nI) of the TERMINAL dense layer of a listener graph — the
/// upstream tok2vec width the listener consumes. Used for the zero-tensor
/// fallback when the upstream component did not run (runtime-disabled
/// tok2vec): Tok2VecListener.forward zero-fills empty doc.tensor at the
/// width stored as the listener's nO dim; the port derives the same width
/// from the graph's last Linear/Softmax weight matrix (its nI column count).
pub fn listener_width(layer: &Layer) -> Option<usize> {
    match layer {
        Layer::Linear { w, .. } | Layer::Softmax { w, .. } => Some(w.ncols()),
        Layer::Chain(xs) => xs.iter().rev().find_map(listener_width),
        Layer::WithArray { inner, .. } => listener_width(inner),
        Layer::Residual(inner) => listener_width(inner),
        Layer::Concat(xs) => xs.iter().rev().find_map(listener_width),
        _ => None,
    }
}

/// The feature columns to build for one graph: the FeatureExtractor attrs,
/// with ORTH appended as an extra LAST column when the graph carries a
/// `StaticVectors` node (spaCy reads `doc.to_array(key_attr)` inside
/// StaticVectors.forward; the seam packs the key ids as the final column so
/// the sibling HashEmbed column indices are unaffected — see
/// `Layer::set_static_vectors`, whose orth_column is exactly this index).
pub fn columns_for(layer: &Layer) -> Result<Vec<String>> {
    let mut columns = feature_columns(layer)
        .ok_or_else(|| Error::Unsupported("model graph has no FeatureExtractor".into()))?;
    if layer.has_static_vectors() {
        columns.push("ORTH".to_string());
    }
    Ok(columns)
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
    let scores = tag_scores(model, doc)?;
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
        out.push(best);
    }
    Ok(out)
}

/// Full score matrix for a Tagger.v2-style graph over one doc — the predict
/// seam for Senter/Morphologizer/EditTreeLemmatizer (argmax callers use
/// [`argmax_scores`]). `chain(tok2vec, with_array(softmax))` yields one
/// per-doc score matrix (thinc's List[Floats2d]); the batch-of-one list is
/// unwrapped.
pub fn tag_scores(model: &Layer, doc: &Doc) -> Result<ndarray::Array2<f32>> {
    let columns = columns_for(model)?;
    let input = Input::ListInts2(vec![feature_ids(doc, &columns)?]);
    single_doc_scores(model.forward(&input)?)
}

/// Unwrap a Tagger.v2 forward output over a batch-of-one input: thinc chains
/// ending in `with_array(softmax)` yield `List[Floats2d]` (one per doc — the
/// pl taggers), while a softmax over the flattened listener tensor yields a
/// flat `Array2` (en/de style). Both represent the same (n_tokens, n_labels)
/// score matrix.
pub fn single_doc_scores(out: Input) -> Result<ndarray::Array2<f32>> {
    match out {
        Input::Array2(scores) => Ok(scores),
        Input::List2(mut xs) if xs.len() == 1 => Ok(xs.remove(0)),
        other => Err(Error::Unsupported(format!(
            "tagging model forward returned {other:?}; expected per-doc Array2"
        ))),
    }
}

/// Run a Tok2Vec.v2 graph over one doc, returning the encoded tensor
/// (n_tokens, width) — the doc.tensor equivalent handed to listener models.
pub fn encode_docs(model: &Layer, doc: &Doc) -> Result<ndarray::Array2<f32>> {
    let columns = columns_for(model)?;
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

/// Batched tok2vec forward (Language.pipe over a batch): the same seam as
/// [`encode_docs`] with one feature matrix per doc in a single
/// `List[Ints2d]` input — thinc's with_array flattens with inter-doc pad
/// rows (preserving window boundaries), embed/window layers are row-wise,
/// so batched == per-doc to the float. Columns are computed once for the
/// batch. Returns one (n_tokens, width) tensor per doc, in input order.
pub fn encode_docs_batch(model: &Layer, docs: &[&Doc]) -> Result<Vec<ndarray::Array2<f32>>> {
    let columns = columns_for(model)?;
    let mut ids = Vec::with_capacity(docs.len());
    let mut lengths = Vec::with_capacity(docs.len());
    for doc in docs {
        let f = feature_ids(doc, &columns)?;
        lengths.push(f.n_rows());
        ids.push(f);
    }
    match model.forward(&Input::ListInts2(ids))? {
        Input::List2(xs) if xs.len() == docs.len() => Ok(xs),
        Input::Ragged { data, lengths: out_lengths } if out_lengths == lengths => {
            Ok(unflatten_rows(&data, &lengths))
        }
        Input::Array2(data) if lengths == vec![data.nrows()] => Ok(vec![data]),
        other => Err(Error::Unsupported(format!(
            "tok2vec forward returned {other:?}; expected one tensor per doc"
        ))),
    }
}

/// Split a concatenated (sum n_i, C) array into per-doc (n_i, C) views
/// (row slicing; each view copies nothing — ndarray views own a shared
/// buffer, callers needing owned arrays call .to_owned()).
fn unflatten_rows(data: &ndarray::Array2<f32>, lengths: &[usize]) -> Vec<ndarray::Array2<f32>> {
    let mut out = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for &len in lengths {
        out.push(data.slice(ndarray::s![offset..offset + len, ..]).to_owned());
        offset += len;
    }
    out
}

/// Unpack a tagger-style forward output over a BATCH of docs into per-doc
/// (n_tokens, n_labels) score matrices. `chain(..., with_array(softmax))`
/// yields `List[Floats2d]` (one per doc); a softmax over the flattened
/// (list2array'd) listener tensor yields one flat `Array2` — split it by
/// the per-doc token counts. Row-softmax is row-independent, so both
/// shapes encode the same per-doc scores.
pub fn batch_scores(out: Input, lengths: &[usize]) -> Result<Vec<ndarray::Array2<f32>>> {
    match out {
        Input::List2(xs) if xs.len() == lengths.len() => Ok(xs),
        Input::Array2(data) if data.nrows() == lengths.iter().sum::<usize>() => {
            Ok(unflatten_rows(&data, lengths))
        }
        Input::List2(mut xs) if xs.len() == 1 && lengths.len() == 1 => Ok(vec![xs.remove(0)]),
        other => Err(Error::Unsupported(format!(
            "tagging model forward returned {other:?}; expected one score matrix per doc"
        ))),
    }
}
