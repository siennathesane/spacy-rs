//! Port of `spacy/pipeline/entity_linker.py` (EntityLinker — factory
//! "entity_linker", spaCy v3.8.21), inference only.
//!
//! Model graph (`spacy.EntityLinker.v2` = `build_nel_encoder`):
//! `chain(tuple(chain(tok2vec, list2ragged), span_maker), extract_spans,
//! reduce_mean, residual(maxout), linear)` — the tok2vec encodes tokens,
//! `span_maker` derives each entity's context-window (start, end) token
//! range from doc.ents + doc.sents, `extract_spans` gathers the window's
//! token vectors and `reduce_mean` pools them; a residual Maxout + Linear
//! produce one nO-wide ENCODING per entity. There is NO softmax over
//! candidates: this is a cosine-similarity encoder, trained with
//! CosineDistance against the KB entity vectors.
//!
//! `predict` (entity_linker.py:338) per entity (in doc.ents order, batched
//! by `candidates_batch_size`):
//! 1. sentence indices of the entity's first/last sentence (`ent.sents`,
//!    ported verbatim incl. the trailing-sentence quirk of span.pyx),
//! 2. `incl_context`: window = sentences `[first - n_sents, last + n_sents]`
//!    (clipped); `sent_doc = doc[window].as_doc()` — a fresh Doc whose
//!    words/spaces/norms/ents/sent-starts are the window's (partial ents at
//!    either edge dropped); `sentence_encoding = model.predict([sent_doc])[0]`
//!    — ROW 0 of the (n_ents_in_window, nO) matrix, i.e. the encoding of the
//!    FIRST entity inside the window (when another entity precedes the
//!    target in the window, Python scores against THAT entity's encoding —
//!    quirk ported as-is),
//! 3. `labels_discard` label → NIL; no candidates → NIL;
//!    single candidate + `threshold=None` → that candidate (shortcut);
//! 4. otherwise: scores start at the candidates' `prior_prob` (zeroed when
//!    `incl_prior=false`); with `incl_context` each candidate adds its
//!    cosine similarity to the sentence encoding:
//!    `scores = prior + sims - prior * sims`. Python SHUFFLES the candidate
//!    list with the global `random` module first (tie-breaking only — see
//!    `spacy_el::source` for the contract; this port keeps the stored
//!    order, which is observably identical whenever scores are distinct,
//!    and picks the FIRST maximum — numpy argmax semantics, NaN counts as
//!    greater). `threshold`: scores.max() >= threshold else NIL.
//!
//! `set_annotations` (entity_linker.py:460): count check (E148), then
//! `token.ent_kb_id = kb_id` for every entity token where the stored id is
//! unset (0) or `overwrite` (the entity_linker/cfg file value — the
//! from_disk cfg file REPLACES the constructor value, so it wins at load).
//!
//! The KB/candidate side is the [`CandidateSource`] trait (bundled-KB
//! [`KbCandidateSource`] default; an OpenSearch-backed source slots in via
//! the same trait — see `spacy_el::source`).

use crate::nn_seam;
use crate::{Config, Doc, Error, Pipe, Result};
use spacy_core::{DocAttr, Ent};
use spacy_el::{CandidateSource, KbCandidateSource};
use spacy_nn::{Input, Ints2, Layer};
use std::path::Path;
use std::sync::Arc;

/// `EntityLinker.NIL` — the string written to `token.ent_kb_id` when no
/// entity is linked.
pub const NIL: &str = "NIL";

/// One entity's prediction plus the intermediates the Python `predict` body
/// computes (path names match the scratch/el fixture recordings:
/// "discard" | "no_candidates" | "single_candidate_shortcut" | "scored").
#[derive(Debug, Clone)]
pub struct EntPrediction {
    /// The predicted KB ID string (or NIL).
    pub kb_id: String,
    /// Candidates in stored source order (before Python's shuffle).
    pub candidates: Vec<spacy_el::Candidate>,
    /// Prior probs as fed into the scores (zeroed when incl_prior=false).
    pub prior_probs: Vec<f32>,
    /// Cosine similarities (incl_context only).
    pub sims: Option<Vec<f32>>,
    /// Combined scores `prior + sims - prior * sims` (scored path only).
    pub scores: Option<Vec<f32>>,
    /// Row 0 of the model output over the context window (incl_context only)
    /// — the encoding of the FIRST entity inside the window.
    pub sentence_encoding: Option<Vec<f32>>,
    /// The (start_token, end_token) context window fed to the model.
    pub window: Option<(usize, usize)>,
    /// Which predict branch produced this prediction.
    pub path: &'static str,
}

/// Port of `EntityLinker` (inference parts).
pub struct EntityLinker {
    pub name: String,
    /// NER labels that automatically get a NIL prediction.
    pub labels_discard: Vec<String>,
    /// Neighbour sentences taken into account for the context window.
    pub n_sents: usize,
    /// Include KB prior probabilities in the scores.
    pub incl_prior: bool,
    /// Include the local context encoding in the scores.
    pub incl_context: bool,
    /// Overwrite existing `token.ent_kb_id` values.
    pub overwrite: bool,
    /// Candidate-generation batch size (`candidates_batch_size`; values > 1
    /// trigger Python's batch-index quirk — see `predict`).
    pub candidates_batch_size: usize,
    /// Confidence threshold below which predictions become NIL.
    pub threshold: Option<f64>,
    /// Candidate source behind the pluggability boundary (bundled KB here).
    pub kb: Arc<dyn CandidateSource>,
    /// The loaded graph, normalized to the spancat `(docs, spans)` tuple
    /// shape: the root chain's `tuple(tok2vec_half, span_maker)` node is
    /// replaced by `with_getitem(0, tok2vec_half)` so the runtime input is
    /// `Tuple(feature-ids, precomputed span table)`.
    pub model: Arc<Layer>,
    /// The blob `span_maker` node's `n_sents` attr (0 in the default
    /// architecture; governs the MODEL-INTERNAL per-entity window inside
    /// `sent_doc`, independent of the pipe-level `n_sents` above).
    pub span_maker_n_sents: usize,
    /// Feature columns of the embedded tok2vec (+ORTH when it embeds a
    /// StaticVectors node).
    feature_columns: Vec<String>,
}

impl EntityLinker {
    /// Build from a loaded model layer + KB source + config (the load-time
    /// analog of `make_entity_linker` + `EntityLinker.__init__` +
    /// `from_disk`). `cfg_json` is the component `cfg` FILE — Python's
    /// `EntityLinker.from_disk` merges it into `self.cfg`, so its
    /// `overwrite` value REPLACES the `[components.<name>]` one.
    pub fn from_config(
        name: &str,
        section: &str,
        config: &Config,
        cfg_json: Option<&serde_json::Value>,
        model: Layer,
        kb: Arc<dyn CandidateSource>,
    ) -> Result<EntityLinker> {
        // E139 validate_kb: an empty KB cannot link
        if kb.is_empty() {
            return Err(Error::BadModel(format!(
                "E139: KnowledgeBase for component '{name}' is empty"
            )));
        }
        let labels_discard = config.get_strings(section, "labels_discard").unwrap_or_default();
        let n_sents = config.get_int_or(section, "n_sents", 0).max(0) as usize;
        let incl_prior = config.get_bool_or(section, "incl_prior", true);
        let incl_context = config.get_bool_or(section, "incl_context", true);
        // overwrite: the component cfg FILE ({"overwrite": bool}) REPLACES
        // the config.cfg constructor value at load (EntityLinker.from_disk's
        // deserialize_config merge).
        let overwrite = match cfg_json.and_then(|c| c.get("overwrite")) {
            Some(serde_json::Value::Bool(b)) => *b,
            _ => config.get_bool_or(section, "overwrite", true),
        };
        let candidates_batch_size = config.get_int_or(section, "candidates_batch_size", 1);
        if candidates_batch_size < 1 {
            return Err(Error::BadConfig("E1044: candidates_batch_size must be >= 1".into()));
        }
        let threshold = match config.get(section, "threshold") {
            None | Some(crate::ConfigValue::Null) => None,
            Some(crate::ConfigValue::Float(f)) => Some(*f),
            Some(crate::ConfigValue::Int(i)) => Some(*i as f64),
            _ => None,
        };
        if let Some(t) = threshold {
            if !(0.0..=1.0).contains(&t) {
                return Err(Error::BadConfig(format!(
                    "E1043: threshold must be between 0 and 1, got {t}"
                )));
            }
        }
        let (model, span_maker_n_sents) = prepare_nel_graph(model)?;
        let tok2vec = tok2vec_half(&model)?;
        let feature_columns = nn_seam::columns_for(tok2vec)?;
        Ok(EntityLinker {
            name: name.to_string(),
            labels_discard,
            n_sents,
            incl_prior,
            incl_context,
            overwrite,
            candidates_batch_size: candidates_batch_size as usize,
            threshold,
            kb,
            model: Arc::new(model),
            span_maker_n_sents,
            feature_columns,
        })
    }

    /// Swap the candidate source (the OpenSearch-backed crate plugs in here
    /// after building its own `Arc<dyn CandidateSource>`).
    pub fn with_candidate_source(mut self, kb: Arc<dyn CandidateSource>) -> Self {
        self.kb = kb;
        self
    }

    /// `predict` for one doc: the KB ID string per entity in doc.ents order
    /// (NIL included). Port of entity_linker.py:338.
    pub fn predict(&self, doc: &Doc) -> Result<Vec<String>> {
        Ok(self
            .predict_detail(doc)?
            .into_iter()
            .map(|d| d.kb_id)
            .collect())
    }

    /// `predict` with the per-entity intermediates the Python `predict` body
    /// computes (candidates in stored order, prior probs, cosine sims,
    /// combined scores, context encoding) — the differential-test surface.
    pub fn predict_detail(&self, doc: &Doc) -> Result<Vec<EntPrediction>> {
        let mut out: Vec<EntPrediction> = Vec::new();
        if doc.len() == 0 {
            // Python: `if len(doc) == 0: continue`
            return Ok(out);
        }
        let sentences = doc
            .sents()
            .map_err(|_| Error::Component("E030: entity_linker requires doc.sents".into()))?;
        let ents = doc.ents();
        let mut batch_start = 0usize;
        while batch_start < ents.len() {
            let batch_end = (batch_start + self.candidates_batch_size).min(ents.len());
            let ent_batch = &ents[batch_start..batch_end];

            // valid entities (label not discarded) get candidates looked up
            let mut batch_candidates: Vec<Vec<spacy_el::Candidate>> = Vec::new();
            for ent in ent_batch {
                if !self.labels_discard.contains(&ent_label(doc, ent)) {
                    let alias = ent_text(doc, ent);
                    batch_candidates.push(self.kb.candidates(&alias));
                }
            }

            for (j, ent) in ent_batch.iter().enumerate() {
                // sentence indices of the entity's first/last sentence
                // (Python: sentences.index(ent.sents[0/-1])) — computed for
                // EVERY entity, discarded ones included (faithful order).
                let sents = span_sents(doc, ent.start, ent.end)?;
                let sent_indices = (
                    sentences
                        .iter()
                        .position(|&s| s == sents[0])
                        .ok_or_else(|| Error::Component("E030: ent sentence not found".into()))?,
                    sentences
                        .iter()
                        .position(|&s| s == sents[sents.len() - 1])
                        .ok_or_else(|| Error::Component("E030: ent sentence not found".into()))?,
                );
                let mut sentence_encoding: Option<Vec<f32>> = None;
                let mut window: Option<(usize, usize)> = None;
                if self.incl_context {
                    // n neighbouring sentences, clipped to the document
                    let start_sentence = sent_indices.0.saturating_sub(self.n_sents);
                    let end_sentence =
                        (sent_indices.1 + self.n_sents).min(sentences.len() - 1);
                    let start_token = sentences[start_sentence].0;
                    let end_token = sentences[end_sentence].1;
                    window = Some((start_token, end_token));
                    let sent_doc = make_sent_doc(doc, start_token, end_token);
                    sentence_encoding = Some(self.encode_context(&sent_doc)?);
                }
                let mut prediction = EntPrediction {
                    kb_id: NIL.to_string(),
                    candidates: Vec::new(),
                    prior_probs: Vec::new(),
                    sims: None,
                    scores: None,
                    sentence_encoding,
                    window,
                    path: "discard",
                };
                if self.labels_discard.contains(&ent_label(doc, ent)) {
                    // ignoring this entity - setting to NIL
                    out.push(prediction);
                    continue;
                }
                // Python indexes batch_candidates by the BATCH position j
                // while the list only carries entries for the valid entities
                // — misaligned whenever a discarded entity precedes a valid
                // one inside one batch (Python raises IndexError for j >=
                // len, and pairs the WRONG candidate list otherwise). The
                // default candidates_batch_size = 1 never misaligns; the
                // quirk is reproduced faithfully here.
                let candidates = batch_candidates.get(j).ok_or_else(|| {
                    Error::Component(format!(
                        "entity_linker candidate batch index {j} out of range \
                         ({} entries; spaCy raises IndexError here)",
                        batch_candidates.len()
                    ))
                })?;
                prediction.candidates = candidates.clone();
                if candidates.is_empty() {
                    // no prediction possible for this entity - setting to NIL
                    prediction.path = "no_candidates";
                    out.push(prediction);
                } else if candidates.len() == 1 && self.threshold.is_none() {
                    // shortcut for efficiency reasons: take the 1 candidate
                    prediction.kb_id = candidates[0].entity_string.clone();
                    prediction.path = "single_candidate_shortcut";
                    out.push(prediction);
                } else {
                    // NOTE: Python shuffles the candidates here with the
                    // global random module (tie-breaking only). This port
                    // keeps the stored order — see spacy_el::source.
                    let prior_probs: Vec<f32> = if self.incl_prior {
                        candidates.iter().map(|c| c.prior_prob).collect()
                    } else {
                        vec![0.0; candidates.len()]
                    };
                    let mut scores = prior_probs.clone();
                    if self.incl_context {
                        let sentence_encoding =
                            prediction.sentence_encoding.as_ref().ok_or_else(|| {
                                Error::Component(
                                    "entity_linker context encoding missing".into(),
                                )
                            })?;
                        let sentence_norm = l2_norm(sentence_encoding);
                        let mut sims = Vec::with_capacity(candidates.len());
                        for candidate in candidates {
                            let entity_norm = l2_norm(&candidate.entity_vector);
                            let dot = dot(candidate.entity_vector.as_slice(), sentence_encoding);
                            sims.push(dot / (sentence_norm * entity_norm));
                        }
                        for i in 0..scores.len() {
                            scores[i] = prior_probs[i] + sims[i] - (prior_probs[i] * sims[i]);
                        }
                        prediction.sims = Some(sims);
                    }
                    let argmax = scores_argmax(&scores);
                    let max = scores_max(&scores);
                    if self.threshold.is_none() || max >= self.threshold.unwrap_or(0.0) as f32 {
                        prediction.kb_id = candidates[argmax].entity_string.clone();
                    }
                    prediction.path = "scored";
                    prediction.prior_probs = prior_probs;
                    prediction.scores = Some(scores);
                    out.push(prediction);
                }
            }
            batch_start = batch_end;
        }
        Ok(out)
    }

    /// `model.predict([sent_doc])[0]`: the entity encodings of `sent_doc`
    /// (one row per entity inside it); ROW 0 is the sentence encoding Python
    /// scores against. The span table comes from the blob `span_maker`
    /// semantics (`span_maker_n_sents` window over sent_doc's sentences).
    fn encode_context(&self, sent_doc: &Doc) -> Result<Vec<f32>> {
        let ids = nn_seam::feature_ids(sent_doc, &self.feature_columns)?;
        let ents = sent_doc.ents();
        let spans = span_maker_table(sent_doc, &ents, self.span_maker_n_sents)?;
        let mut flat: Vec<u64> = Vec::with_capacity(spans.len() * 2);
        for (start, end) in &spans {
            flat.push(*start);
            flat.push(*end);
        }
        let spans_input = Input::RaggedInts {
            data: Ints2::new(flat, 2),
            lengths: vec![ents.len()],
        };
        let input = Input::Tuple(
            Box::new(Input::ListInts2(vec![ids])),
            Box::new(spans_input),
        );
        match self.model.forward(&input)? {
            Input::Array2(encodings) => {
                if encodings.nrows() == 0 {
                    // unreachable in practice: the window always contains the
                    // target entity; reduce_mean over zero rows would be NaN
                    // in Python too (numpy mean of an empty slice)
                    return Err(Error::Component(
                        "entity_linker: context window contains no entity".into(),
                    ));
                }
                Ok(encodings.row(0).to_vec())
            }
            other => Err(Error::Component(format!(
                "entity_linker model forward returned {} rows; expected a dense matrix",
                other.n_rows()
            ))),
        }
    }

    /// `set_annotations` for one doc (entity_linker.py:460): E148 count
    /// check, then write each entity's kb_id into `token.ent_kb_id` where
    /// the stored id is unset (0) or `overwrite`.
    pub fn set_annotations(&self, doc: &mut Doc, kb_ids: &[String]) -> Result<()> {
        let ents = doc.ents();
        if ents.len() != kb_ids.len() {
            return Err(Error::Component(format!(
                "E148: number of entities ({}) does not match number of kb_ids ({})",
                ents.len(),
                kb_ids.len()
            )));
        }
        for (i, ent) in ents.iter().enumerate() {
            let kb_id = &kb_ids[i];
            for token in ent.start..ent.end {
                let current = doc.token(token).ent_kb_id();
                if current == 0 || self.overwrite {
                    let hash = doc.vocab.strings.add(kb_id);
                    doc.set_ent_kb_id(token, hash);
                }
            }
        }
        Ok(())
    }
}

impl Pipe for EntityLinker {
    fn name(&self) -> &str {
        &self.name
    }

    /// `predict` + `set_annotations` for one doc.
    fn process(&self, doc: &mut Doc) -> Result<()> {
        let kb_ids = self.predict(doc)?;
        self.set_annotations(doc, &kb_ids)
    }
}

// ---------------------------------------------------------------------------
// Graph normalization (the tuple(span_maker) root -> spancat tuple shape)
// ---------------------------------------------------------------------------

/// Normalize the `spacy.EntityLinker.v2` graph to the spancat runtime shape.
/// The graph is
/// `chain(tuple(chain(tok2vec, list2ragged), span_maker), extract_spans,
///   reduce_mean, residual(maxout), linear)` (thinc composes chain names
/// hierarchically, so the Rust reconstruction nests 2-chains — the tuple
/// node is found by DFS). The tuple node runs BOTH children on the input,
/// but `span_maker` reads doc.ents/doc.sents — the pipeline seam precomputes
/// its output, so the tuple becomes `with_getitem(0, tok2vec_half)`
/// consuming the docs side while the spans side passes through (the exact
/// shape spancat's blob ships). Returns the normalized graph + the
/// span_maker n_sents attr.
fn prepare_nel_graph(layer: Layer) -> Result<(Layer, usize)> {
    let mut layer = layer;
    let n_sents = replace_tuple_with_getitem(&mut layer)?;
    let n_sents = n_sents.ok_or_else(|| {
        Error::BadModel(
            "entity_linker model: no span_maker in graph (v1 models without \
             span_maker are not supported)"
                .into(),
        )
    })?;
    Ok((layer, n_sents))
}

/// DFS for the tuplify node; replaced in place. `Ok(None)` = not found
/// (keep recursing), `Ok(Some(n_sents))` = replaced, Err = malformed.
fn replace_tuple_with_getitem(layer: &mut Layer) -> Result<Option<usize>> {
    match layer {
        Layer::Tuple(parts) => {
            if parts.len() != 2 {
                return Err(Error::BadModel(
                    "entity_linker model: tuplify node must have two children".into(),
                ));
            }
            let n_sents = match &parts[1] {
                Layer::SpanMaker { n_sents } => *n_sents,
                _ => {
                    return Err(Error::BadModel(
                        "entity_linker model: tuplify second child is not span_maker".into(),
                    ))
                }
            };
            let tok2vec_half = parts[0].clone();
            *layer = Layer::WithGetItem {
                idx: 0,
                inner: Box::new(tok2vec_half),
            };
            Ok(Some(n_sents))
        }
        Layer::Chain(xs) | Layer::Concat(xs) => {
            for x in xs {
                if let Some(n) = replace_tuple_with_getitem(x)? {
                    return Ok(Some(n));
                }
            }
            Ok(None)
        }
        Layer::WithArray { inner, .. }
        | Layer::Residual(inner)
        | Layer::WithGetItem { inner, .. } => replace_tuple_with_getitem(inner),
        _ => Ok(None),
    }
}

/// The tok2vec half of the normalized graph (for feature-column resolution):
/// the `with_getitem(0, ...)` node left by the tuple replacement (DFS).
fn tok2vec_half(model: &Layer) -> Result<&Layer> {
    fn find(layer: &Layer) -> Option<&Layer> {
        match layer {
            Layer::WithGetItem { inner, .. } => Some(inner),
            Layer::Chain(xs) | Layer::Concat(xs) => xs.iter().find_map(find),
            Layer::WithArray { inner, .. } | Layer::Residual(inner) => find(inner),
            _ => None,
        }
    }
    find(model).ok_or_else(|| {
        Error::BadModel(
            "entity_linker model: no tok2vec half after normalization".into(),
        )
    })
}

// ---------------------------------------------------------------------------
// span.pyx / span_maker_forward semantics on Doc ranges
// ---------------------------------------------------------------------------

/// `ent.text` (Span.text semantics: token texts with interior whitespace —
/// the LAST token contributes no trailing space).
fn ent_text(doc: &Doc, ent: &Ent) -> String {
    let mut text = String::new();
    for i in ent.start..ent.end {
        text.push_str(doc.token(i).text());
        if doc.spaces[i] && i + 1 != ent.end {
            text.push(' ');
        }
    }
    text
}

/// `ent.label_` string.
fn ent_label(doc: &Doc, ent: &Ent) -> String {
    doc.vocab.strings.get(ent.label).unwrap_or("").to_string()
}

/// Port of `Span.sents` (span.pyx:444, no user hooks): the sentences the
/// span overlaps, incl. the trailing-boundary quirk (a span reaching a
/// sentence-start LAST token yields that token as its own 1-token sentence
/// after the previous one).
fn span_sents(doc: &Doc, start_tok: usize, end_tok: usize) -> Result<Vec<(usize, usize)>> {
    if !doc.has_annotation(DocAttr::SentStart, false) {
        return Err(Error::Component("E030: sentence boundaries unset".into()));
    }
    // find start of the 1st sentence of the span
    let mut start = start_tok;
    while doc.is_sent_start(start) != Some(true) && start > 0 {
        start -= 1;
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut cur = start;
    let mut broke = false;
    for i in (start + 1)..doc.len() {
        if doc.is_sent_start(i) == Some(true) {
            out.push((cur, i));
            cur = i;
            if cur >= end_tok {
                broke = true;
                break;
            }
        } else if i == doc.len() - 1 {
            out.push((cur, doc.len()));
        }
    }
    if !broke && cur == doc.len() - 1 {
        // Python for/else: trailing parts included when the loop completed
        out.push((cur, doc.len()));
    }
    Ok(out)
}

/// Port of `Span.sent` (span.pyx:412): the single sentence containing
/// `token` (walk back to the sentence start, then forward from token+1 to
/// the next boundary). E030 when no sentence annotation exists.
fn span_sent_range(doc: &Doc, token: usize) -> Result<(usize, usize)> {
    if !doc.has_annotation(DocAttr::SentStart, false) {
        return Err(Error::Component("E030: sentence boundaries unset".into()));
    }
    let mut start = token;
    while doc.is_sent_start(start) != Some(true) && start > 0 {
        start -= 1;
    }
    let mut end = token + 1;
    let mut n = 0usize;
    while end < doc.len() && doc.is_sent_start(end) != Some(true) {
        end += 1;
        n += 1;
        if n >= doc.len() {
            break;
        }
    }
    Ok((start, end))
}

/// Port of `span_maker_forward` (ml/models/entity_linker.py:56): per-entity
/// (start, end) token ranges, n_sents window over the doc's sentences
/// (single-sentence fallback when boundaries are unset — the ValueError
/// branch of the Python).
fn span_maker_table(
    doc: &Doc,
    ents: &[Ent],
    n_sents: usize,
) -> Result<Vec<(u64, u64)>> {
    let sentences = match doc.sents() {
        Ok(s) => s,
        Err(_) => {
            // no sentence info: single sentence fallback
            vec![(0usize, doc.len())]
        }
    };
    let mut out = Vec::with_capacity(ents.len());
    for ent in ents {
        let sent_range = span_sent_range(doc, ent.start)?;
        let sent_index = sentences
            .iter()
            .position(|&s| s == sent_range)
            .ok_or_else(|| Error::Component("E030: sentence not found for entity".into()))?;
        let start_sentence = sent_index.saturating_sub(n_sents);
        let end_sentence = (sent_index + n_sents).min(sentences.len() - 1);
        out.push((
            sentences[start_sentence].0 as u64,
            sentences[end_sentence].1 as u64,
        ));
    }
    Ok(out)
}

/// `doc[start:end].as_doc()` for the EL context window: fresh Doc with the
/// window's words/spaces/token norms, the FULLY-contained ents (partial
/// ents at either edge are dropped by as_doc), and the original per-token
/// sentence-start values (from_array copies SENT_START verbatim).
fn make_sent_doc(doc: &Doc, start: usize, end: usize) -> Doc {
    let words: Vec<&str> = (start..end)
        .map(|i| doc.vocab.strings.get(doc.words[i]).unwrap_or(""))
        .collect();
    let spaces: Vec<bool> = doc.spaces[start..end].to_vec();
    let mut sent_doc = Doc::from_words_spaces(&doc.vocab, &words, &spaces);
    sent_doc.norms_override = doc.norms_override[start..end].to_vec();
    let spans: Vec<(usize, usize, spacy_strings::HashT)> = doc
        .ents()
        .iter()
        .filter(|e| e.start >= start && e.end <= end)
        .map(|e| (e.start - start, e.end - start, e.label))
        .collect();
    sent_doc.set_ents(&spans);
    for i in 0..sent_doc.len() {
        sent_doc.set_sent_start(i, doc.is_sent_start(start + i));
    }
    sent_doc
}

// ---------------------------------------------------------------------------
// numpy score semantics
// ---------------------------------------------------------------------------

/// L2 norm (`xp.linalg.norm` of a 1-D vector; f64 accumulation for stable
/// parity with either numpy dtype path — fixture tolerance is 1e-4).
fn l2_norm(v: &[f32]) -> f32 {
    let sum: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum.sqrt()) as f32
}

/// Dot product (f32 accumulation like BLAS sgemv).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `scores.argmax()` — numpy semantics: NaN is treated as greater than every
/// other value and the FIRST occurrence of the maximum wins.
fn scores_argmax(scores: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in scores.iter().enumerate() {
        let wins = if v.is_nan() {
            !best_v.is_nan()
        } else {
            v > best_v
        };
        if wins {
            best = i;
            best_v = v;
        }
    }
    best
}

/// `scores.max()` — NaN if any element is NaN (numpy max semantics).
fn scores_max(scores: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &v in scores {
        let wins = if v.is_nan() {
            !best.is_nan()
        } else {
            v > best
        };
        if wins {
            best = v;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Loading glue
// ---------------------------------------------------------------------------

/// Load the component from a package entity_linker dir: model blob + `kb/`
/// dir + cfg file. (Used by `package.rs`; kept here so the KB-dir layout
/// knowledge stays with the component.)
pub fn load_candidate_source(
    vocab: Arc<spacy_core::Vocab>,
    component_dir: &Path,
) -> Result<KbCandidateSource> {
    let kb_dir = component_dir.join("kb");
    if !kb_dir.is_dir() {
        return Err(Error::BadModel(format!(
            "entity_linker dir {} has no kb/ directory",
            component_dir.display()
        )));
    }
    KbCandidateSource::from_disk(vocab, &kb_dir)
        .map_err(|e| Error::BadModel(format!("entity_linker KB: {e}")))
}
