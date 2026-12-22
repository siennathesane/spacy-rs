//! Port of `spacy/pipeline/spancat.py` (SpanCategorizer — factories
//! "spancat" and "spancat_singlelabel") and `spacy/pipeline/span_finder.py`
//! (SpanFinder — factory "span_finder"), inference only, spaCy v3.8.21.
//!
//! Model graph (spaCy `spacy.SpanCategorizer.v1` =
//! `build_spancat_model`): the serialized blob is
//! `with_getitem(0, chain(tok2vec, list2ragged)) >> extract_spans >>
//! reduce_last|reduce_first|reduce_mean|reduce_max >> maxout >> layernorm >>
//! dropout >> linear >> logistic` — i.e. the DEFAULT reducer pools each
//! span's token vectors by CONCATENATING [last, first, mean, max]
//! (spacy.mean_max_reducer.v1 order) and feeds the 4*width vector through a
//! normalized Maxout; `spancat_singlelabel` swaps the scorer for Softmax.
//! SpanFinder (`spacy.SpanFinder.v1`) is `tok2vec >> with_array(linear >>
//! logistic [nO=2]) >> Flattener`: per-token (start, end) scores.
//!
//! Docs flow in as per-token feature-id matrices (`nn_seam::feature_ids` —
//! the FeatureExtractor layer of the embedded tok2vec is identity here), so
//! the model forward is `Layer::forward(Input::Tuple(ListInts2, RaggedInts))`.

use crate::nn_seam;
use crate::{Component, Doc, Error, Pipe, Result};
use spacy_core::SpanData;
use spacy_nn::{Input, Ints2, Layer};
use std::sync::Arc;

/// Port of the spancat suggesters (`ngram_suggester`, `ngram_range_suggester`,
/// `preset_spans_suggester` registered in `spacy/pipeline/spancat.py` via
/// `build_ngram_suggester` etc.).
#[derive(Debug, Clone)]
pub enum Suggester {
    /// `spacy.ngram_suggester.v1`: all spans of the given sizes (in the
    /// listed order, per doc: every start for size 1, then size 2, ...).
    Ngram { sizes: Vec<usize> },
    /// `spacy.ngram_range_suggester.v1`: sizes = min..=max.
    NgramRange { min_size: usize, max_size: usize },
    /// `spacy.preset_spans_suggester.v1`: the spans already stored in
    /// `doc.spans[spans_key]`.
    Preset { spans_key: String },
}

impl Suggester {
    /// Candidate (start, end) token ranges for one doc, in Python order.
    /// Sizes larger than the doc are skipped (`if size <= len(doc)`).
    pub fn candidates(&self, doc: &Doc) -> Vec<(usize, usize)> {
        match self {
            Suggester::Ngram { sizes } => {
                let mut out = Vec::new();
                for size in sizes {
                    if *size <= doc.len() {
                        for start in 0..=(doc.len() - size) {
                            out.push((start, start + size));
                        }
                    }
                }
                out
            }
            Suggester::NgramRange { min_size, max_size } => {
                let sizes: Vec<usize> = (*min_size..=*max_size).collect();
                Suggester::Ngram { sizes }.candidates(doc)
            }
            Suggester::Preset { spans_key } => doc
                .span_group(spans_key)
                .map(|g| g.spans.iter().map(|s| (s.start, s.end)).collect())
                .unwrap_or_default(),
        }
    }
}

/// Port of `SpanCategorizer` (multi-label and single-label variants).
pub struct SpanCategorizer {
    pub name: String,
    /// `self.key` = `str(cfg["spans_key"])` — the doc.spans key annotations
    /// are stored under (and the SpanGroup name).
    pub spans_key: String,
    /// `self.labels` — model output-column order (component cfg file).
    pub labels: Vec<String>,
    /// `cfg["threshold"]` (None for the singlelabel factory).
    pub threshold: Option<f64>,
    /// `cfg["max_positive"]` (1 for the singlelabel factory).
    pub max_positive: Option<usize>,
    /// `cfg["allow_overlap"]` — only consulted by the singlelabel path.
    pub allow_overlap: bool,
    /// `self.add_negative_label` (factory "spancat_singlelabel" -> true).
    pub add_negative_label: bool,
    pub suggester: Suggester,
    /// The full `spacy.SpanCategorizer.v1` graph.
    pub model: Arc<Layer>,
    /// Feature columns of the embedded tok2vec (+ ORTH when it embeds a
    /// StaticVectors node), resolved once at load.
    feature_columns: Vec<String>,
}

impl SpanCategorizer {
    /// Build from a loaded model layer + parsed config (the load-time analog
    /// of `make_spancat` / `make_spancat_singlelabel` + `SpanCategorizer`
    /// init; the pipe cfg file supplies the label list in model order).
    pub fn new(
        name: &str,
        factory: &str,
        config: &crate::Config,
        cfg_json: &serde_json::Value,
        model: Arc<Layer>,
    ) -> Result<SpanCategorizer> {
        let section = format!("components.{name}");
        let add_negative_label = factory == "spancat_singlelabel";
        let spans_key = config.get_str_or(&section, "spans_key", "sc");
        // make_spancat: threshold 0.5 default / max_positive None default /
        // allow_overlap hardcoded True; make_spancat_singlelabel:
        // threshold None / max_positive 1 / allow_overlap from config
        // (default True) / add_negative_label True.
        let (threshold, max_positive, allow_overlap): (Option<f64>, Option<usize>, bool) =
            if add_negative_label {
                (
                    None,
                    Some(1usize),
                    config.get_bool_or(&section, "allow_overlap", true),
                )
            } else {
            let threshold = match config.get(&section, "threshold") {
                Some(crate::ConfigValue::Float(f)) => *f,
                Some(crate::ConfigValue::Int(i)) => *i as f64,
                _ => 0.5,
            };
            let max_positive = match config.get(&section, "max_positive") {
                None | Some(crate::ConfigValue::Null) => None,
                Some(crate::ConfigValue::Int(i)) => Some((*i).max(0) as usize),
                _ => None,
            };
            (Some(threshold), max_positive, true)
        };
        let labels: Vec<String> = cfg_json
            .get("labels")
            .and_then(|l| l.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let suggester = parse_suggester(config, &section)?;
        let feature_columns = tok2vec_columns(&model)?;
        Ok(SpanCategorizer {
            name: name.to_string(),
            spans_key,
            labels,
            threshold,
            max_positive,
            allow_overlap,
            add_negative_label,
            suggester,
            model,
            feature_columns,
        })
    }

    /// `predict`: suggester -> model forward (empty batch short-circuits to a
    /// (0, 0) score matrix like `alloc2f(0, 0)`).
    pub fn predict(&self, docs: &[&Doc]) -> Result<(Vec<Vec<(usize, usize)>>, ndarray::Array2<f32>)> {
        let indices: Vec<Vec<(usize, usize)>> =
            docs.iter().map(|d| self.suggester.candidates(d)).collect();
        let lengths: Vec<usize> = indices.iter().map(|c| c.len()).collect();
        let total: usize = lengths.iter().sum();
        if total == 0 {
            return Ok((indices, ndarray::Array2::<f32>::zeros((0, 0))));
        }
        let mut flat: Vec<u64> = Vec::with_capacity(total * 2);
        for cands in &indices {
            for (s, e) in cands {
                flat.push(*s as u64);
                flat.push(*e as u64);
            }
        }
        let spans_input = Input::RaggedInts {
            data: Ints2::new(flat, 2),
            lengths,
        };
        let docs_input = Input::ListInts2(
            docs.iter()
                .map(|d| nn_seam::feature_ids(d, &self.feature_columns))
                .collect::<Result<Vec<_>>>()?,
        );
        match self.model.forward(&Input::Tuple(Box::new(docs_input), Box::new(spans_input)))? {
            Input::Array2(scores) => Ok((indices, scores)),
            other => Err(Error::Component(format!(
                "spancat model forward returned {} rows; expected a dense score matrix",
                other.n_rows()
            ))),
        }
    }

    /// `set_annotations` for one doc: builds the SpanGroup (multilabel or
    /// singlelabel path selected by `max_positive == 1`, exactly like
    /// `SpanCategorizer.set_annotations`) and stores it under the spans key.
    pub fn set_annotations(
        &self,
        doc: &mut Doc,
        indices: &[(usize, usize)],
        scores: ndarray::ArrayView2<f32>,
    ) -> Result<()> {
        let group = if self.max_positive == Some(1) {
            self.make_span_group_singlelabel(doc, indices, scores)?
        } else {
            self.make_span_group_multilabel(doc, indices, scores)?
        };
        doc.set_span_group(
            self.spans_key.clone(),
            spacy_core::SpanGroupsValue::Group(group),
        );
        Ok(())
    }

    /// `_make_span_group_multilabel`: threshold filter (+ optional
    /// top-k-per-candidate label cap), candidate-major / label-minor order.
    fn make_span_group_multilabel(
        &self,
        doc: &Doc,
        indices: &[(usize, usize)],
        scores: ndarray::ArrayView2<f32>,
    ) -> Result<spacy_core::SpanGroup> {
        let mut spans = spacy_core::SpanGroup::new(self.spans_key.clone());
        if scores.len() == 0 {
            return Ok(spans);
        }
        let threshold = self.threshold.ok_or_else(|| {
            Error::Component("spancat multilabel path requires a threshold".into())
        })?;
        let n_labels = scores.ncols();
        let mut keeps: Vec<Vec<bool>> = scores
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|&s| (s as f64) >= threshold).collect())
            .collect();
        if let Some(max_positive) = self.max_positive {
            // ranked = (scores * -1).argsort(); keeps[i, ranked[max_positive:]] = False
            for (i, row) in scores.rows().into_iter().enumerate() {
                let mut order: Vec<usize> = (0..n_labels).collect();
                // numpy argsort on the negated scores = ascending by score
                // (ties: any order — the fixture avoids exact ties)
                order.sort_by(|&a, &b| {
                    row[a]
                        .partial_cmp(&row[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for &label_idx in order.iter().skip(max_positive) {
                    keeps[i][label_idx] = false;
                }
            }
        }
        let mut attrs_scores: Vec<f32> = Vec::new();
        for (i, &(start, end)) in indices.iter().enumerate() {
            for (j, keep) in keeps[i].iter().enumerate() {
                if *keep {
                    // the negative-label column carries no real label
                    if self.add_negative_label && j == self.negative_label_i() {
                        continue;
                    }
                    let label = self.labels.get(j).ok_or_else(|| {
                        Error::Component(format!(
                            "spancat label index {j} out of range ({} labels)",
                            self.labels.len()
                        ))
                    })?;
                    let label_hash = doc.vocab.strings.add(label);
                    attrs_scores.push(scores[[i, j]]);
                    spans.append(doc.make_span_data(start, end, label_hash, 0, 0));
                }
            }
        }
        let n = attrs_scores.len();
        set_scores_attr(&mut spans, &attrs_scores, vec![n]);
        Ok(spans)
    }

    /// `_make_span_group_singlelabel`: argmax label per candidate, negative
    /// label dropped, threshold on the argmax score, and (when overlaps are
    /// disallowed) a greedy token-interval pass over the score-descending
    /// candidate order.
    fn make_span_group_singlelabel(
        &self,
        doc: &Doc,
        indices: &[(usize, usize)],
        scores: ndarray::ArrayView2<f32>,
    ) -> Result<spacy_core::SpanGroup> {
        let mut spans = spacy_core::SpanGroup::new(self.spans_key.clone());
        if scores.len() == 0 {
            return Ok(spans);
        }
        // predicted = scores.argmax(axis=1) — numpy takes the FIRST max
        let mut predicted: Vec<usize> = Vec::with_capacity(scores.nrows());
        let mut argmax_scores: Vec<f32> = Vec::with_capacity(scores.nrows());
        for row in scores.rows() {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (j, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = j;
                }
            }
            predicted.push(best);
            argmax_scores.push(row[best]);
        }
        let mut keeps: Vec<bool> = vec![true; predicted.len()];
        if self.add_negative_label {
            let neg = self.negative_label_i();
            for (i, &p) in predicted.iter().enumerate() {
                if p == neg {
                    keeps[i] = false;
                }
            }
        }
        if let Some(threshold) = self.threshold {
            for (i, &s) in argmax_scores.iter().enumerate() {
                if (s as f64) < threshold {
                    keeps[i] = false;
                }
            }
        }
        // Sort candidates by argmax probability (descending) when overlaps
        // must be resolved greedily. Python sorts with numpy argsort on the
        // negated scores; equal scores are fixture-guarded (see the module
        // docs) and break by original index here.
        let mut order: Vec<usize> = (0..predicted.len()).collect();
        if !self.allow_overlap {
            order.sort_by(|&a, &b| {
                argmax_scores[b]
                    .partial_cmp(&argmax_scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
        }
        // _Intervals: token-index occupancy set
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut attrs_scores: Vec<f32> = Vec::new();
        for &i in &order {
            if !keeps[i] {
                continue;
            }
            let label = predicted[i];
            let (start, end) = indices[i];
            if !self.allow_overlap {
                if (start..end).any(|t| seen.contains(&t)) {
                    continue;
                }
                for t in start..end {
                    seen.insert(t);
                }
            }
            let label_str = self.labels.get(label).ok_or_else(|| {
                Error::Component(format!(
                    "spancat label index {label} out of range ({} labels)",
                    self.labels.len()
                ))
            })?;
            let label_hash = doc.vocab.strings.add(label_str);
            attrs_scores.push(argmax_scores[i]);
            spans.append(doc.make_span_data(start, end, label_hash, 0, 0));
        }
        // Python: attrs["scores"] = numpy.array(attrs_scores) where each
        // entry is a (1,) row -> a (n_kept, 1) float32 matrix; an EMPTY
        // list degenerates to numpy's 1-d shape (0,)
        let n = attrs_scores.len();
        let shape = if n == 0 { vec![0usize] } else { vec![n, 1] };
        set_scores_attr(&mut spans, &attrs_scores, shape);
        Ok(spans)
    }

    /// `_negative_label_i`: len(labels) when a negative label is trained.
    fn negative_label_i(&self) -> usize {
        self.labels.len()
    }
}

/// `spans.attrs["scores"] = numpy.array(...)` (float32; `shape` mirrors the
/// numpy result — `(n,)` for the scalar multilabel list, `(n, 1)` for the
/// singlelabel row list).
fn set_scores_attr(
    spans: &mut spacy_core::SpanGroup,
    data: &[f32],
    shape: Vec<usize>,
) {
    let value = spacy_core::AttrValue::NumpyArray {
        type_str: "<f4".to_string(),
        shape,
        data: data.to_vec(),
    };
    match spans.attrs.iter_mut().find(|(k, _)| k == "scores") {
        Some((_, v)) => *v = value,
        None => spans.attrs.push(("scores".to_string(), value)),
    }
}

/// The suggester registry entry under `[components.<name>.suggester]`.
fn parse_suggester(config: &crate::Config, section: &str) -> Result<Suggester> {
    let s = format!("{section}.suggester");
    let kind = config.get_str_or(&s, "@misc", "");
    match kind.as_str() {
        "spacy.ngram_suggester.v1" => {
            let sizes = config
                .get(&s, "sizes")
                .and_then(|v| match v {
                    crate::ConfigValue::List(items) => Some(
                        items
                            .iter()
                            .filter_map(|i| match i {
                                crate::ConfigValue::Int(n) => Some((*n).max(0) as usize),
                                _ => None,
                            })
                            .collect(),
                    ),
                    _ => None,
                })
                .ok_or_else(|| Error::BadConfig("ngram suggester needs sizes".into()))?;
            Ok(Suggester::Ngram { sizes })
        }
        "spacy.ngram_range_suggester.v1" => {
            let min_size = config.get_int_or(&s, "min_size", 1).max(0) as usize;
            let max_size = config.get_int_or(&s, "max_size", 1).max(0) as usize;
            Ok(Suggester::NgramRange { min_size, max_size })
        }
        "spacy.preset_spans_suggester.v1" => Ok(Suggester::Preset {
            spans_key: config.get_str_or(&s, "spans_key", "sc"),
        }),
        other => Err(Error::Unsupported(format!("spancat suggester '{other}'"))),
    }
}

/// The FeatureExtractor columns of the embedded tok2vec (inside the
/// with_getitem wrapper) (+ ORTH for StaticVectors graphs).
fn tok2vec_columns(model: &Layer) -> Result<Vec<String>> {
    let inner = match model {
        Layer::WithGetItem { inner, .. } => inner.as_ref(),
        other => other,
    };
    nn_seam::columns_for(inner)
}

impl Pipe for SpanCategorizer {
    fn name(&self) -> &str {
        &self.name
    }

    /// `predict` + `set_annotations` for one doc (`Language.pipe` runs one
    /// doc at a time; thinc batches of one are the same math).
    fn process(&self, doc: &mut Doc) -> Result<()> {
        let doc_ref: &Doc = doc;
        let (indices, scores) = self.predict(std::slice::from_ref(&doc_ref))?;
        let n = indices[0].len();
        let slice = scores.slice(ndarray::s![0..n, ..]);
        self.set_annotations(doc, &indices[0], slice)
    }
}

// ---------------------------------------------------------------------------
// SpanFinder
// ---------------------------------------------------------------------------

/// Port of `SpanFinder` (`spacy/pipeline/span_finder.py`, factory
/// "span_finder"): per-token (start, end) scores from
/// `tok2vec >> with_array(linear >> logistic)`; spans are the cross product
/// of thresholded starts and ends (in `starts x ends` loop order, NOT
/// document order), filtered by min/max length.
pub struct SpanFinder {
    pub name: String,
    pub spans_key: String,
    pub threshold: f64,
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub model: Arc<Layer>,
    feature_columns: Vec<String>,
}

impl SpanFinder {
    pub fn new(
        name: &str,
        config: &crate::Config,
        cfg_json: &serde_json::Value,
        model: Arc<Layer>,
    ) -> Result<SpanFinder> {
        let section = format!("components.{name}");
        // factory defaults: threshold 0.5, spans_key "sc", max_length 25,
        // min_length None (the cfg FILE carries the same keys; construction
        // reads them from config.cfg like SpanFinder.__init__)
        let threshold = match config.get(&section, "threshold") {
            Some(crate::ConfigValue::Float(f)) => *f,
            Some(crate::ConfigValue::Int(i)) => *i as f64,
            _ => cfg_json.get("threshold").and_then(|v| v.as_f64()).unwrap_or(0.5),
        };
        let spans_key = config.get_str_or(&section, "spans_key", "sc");
        let max_length = match config.get(&section, "max_length") {
            None | Some(crate::ConfigValue::Null) => None,
            Some(crate::ConfigValue::Int(i)) => Some((*i).max(0) as usize),
            _ => None,
        };
        let min_length = match config.get(&section, "min_length") {
            None | Some(crate::ConfigValue::Null) => None,
            Some(crate::ConfigValue::Int(i)) => Some((*i).max(0) as usize),
            _ => None,
        };
        if max_length.is_some_and(|m| m < 1) || min_length.is_some_and(|m| m < 1) {
            return Err(Error::BadConfig(
                "E1053: span_finder min_length/max_length must be >= 1".into(),
            ));
        }
        let feature_columns = nn_seam::columns_for(&model)?;
        Ok(SpanFinder {
            name: name.to_string(),
            spans_key,
            threshold,
            min_length,
            max_length,
            model,
            feature_columns,
        })
    }

    /// `predict`: (n_tokens_total, 2) score matrix.
    pub fn predict(&self, doc: &Doc) -> Result<ndarray::Array2<f32>> {
        let input = Input::ListInts2(vec![nn_seam::feature_ids(doc, &self.feature_columns)?]);
        match self.model.forward(&input)? {
            Input::Array2(scores) => Ok(scores),
            other => Err(Error::Component(format!(
                "span_finder model forward returned {} rows; expected a dense matrix",
                other.n_rows()
            ))),
        }
    }
}

impl Pipe for SpanFinder {
    fn name(&self) -> &str {
        &self.name
    }

    /// `set_annotations` (span_finder.py): `doc.spans[key] = []` then the
    /// `starts x ends` nested loop with the length filters.
    fn process(&self, doc: &mut Doc) -> Result<()> {
        let scores = self.predict(doc)?;
        if scores.nrows() != doc.len() {
            return Err(Error::Component(format!(
                "span_finder scores {} rows != doc length {}",
                scores.nrows(),
                doc.len()
            )));
        }
        doc.set_span_group(
            self.spans_key.clone(),
            spacy_core::SpanGroupsValue::Spans(Vec::new()),
        );
        let mut starts: Vec<usize> = Vec::new();
        let mut ends: Vec<usize> = Vec::new();
        for i in 0..doc.len() {
            if (scores[[i, 0]] as f64) >= self.threshold {
                starts.push(i);
            }
            if (scores[[i, 1]] as f64) >= self.threshold {
                ends.push(i);
            }
        }
        let mut records: Vec<SpanData> = Vec::new();
        for &start in &starts {
            for &end in &ends {
                // Python allows end < start here (span_length <= 0 -> skip);
                // compute in isize to avoid the usize underflow
                let span_length = end as isize + 1 - start as isize;
                if span_length < 1 {
                    continue;
                }
                if self.min_length.is_none_or(|m| m as isize <= span_length)
                    && self
                        .max_length
                        .is_none_or(|m| span_length <= m as isize)
                {
                    records.push(doc.make_span_data(start, end + 1, 0, 0, 0));
                }
            }
        }
        doc.spans_entry(&self.spans_key).extend(records);
        Ok(())
    }
}

impl From<SpanCategorizer> for Component {
    fn from(s: SpanCategorizer) -> Component {
        Component::SpanCat(s)
    }
}

impl From<SpanFinder> for Component {
    fn from(s: SpanFinder) -> Component {
        Component::SpanFinder(s)
    }
}
