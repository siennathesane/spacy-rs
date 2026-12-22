//! Port of `spacy/scorer.py` (PRFScore + the static Scorer score
//! functions) and the per-component `score` methods (`spacy/pipeline/*.pyx`
//! default scorers): the inference-side scoring behind `nlp.evaluate`.
//!
//! Score functions ported (everything a .spacy DocBin gold corpus carries):
//! - `Scorer.score_tokenization` (Tokenizer.score): token_acc/p/r/f
//! - `Scorer.score_token_attr`: tag_acc / pos_acc / lemma_acc / morph_acc
//!   (`morph` via morph_key_getter = token.morph.key)
//! - `Scorer.score_token_attr_per_feat`: morph_micro_p/r/f + morph_per_feat
//! - `Scorer.score_deps` (parser_score): dep_uas / dep_las /
//!   dep_las_per_type (getter lowercases the dep, ignore_labels
//!   ("p", "punct"))
//! - `Scorer.score_spans` "sents" (senter_score / parser_score, with
//!   sents_per_type deleted): sents_p/r/f
//! - `get_ner_prf` (ner_score): ents_p/r/f + ents_per_type
//!
//! Out of scope (documented gaps): doc-level cats scoring (textcat
//! `score_cats`), spancat/span_ruler span scoring, ROC AUC (needs binary
//! cat labels), and spaCy's general Example DP alignment — scoring assumes
//! the predicted tokenization matches the gold tokenization (identity
//! alignment), which holds for gold corpora built from the same model's
//! parse (the `nlp.evaluate` flow this port targets).

use crate::{Component, Error, Language, Result};
use serde_json::{json, Map, Value};
use spacy_core::{Doc, DocAttr};
use std::collections::{HashMap, HashSet};

/// One scored example: the pipeline's predicted doc vs the gold reference
/// (spaCy `Example.predicted` / `Example.reference`).
pub struct Example<'a> {
    pub predicted: &'a Doc,
    pub reference: &'a Doc,
}

/// `PRFScore` (scorer.py): tp/fp/fn with 1e-100-smoothed precision/recall.
#[derive(Default, Debug, Clone)]
struct PrfScore {
    tp: usize,
    fp: usize,
    fn_: usize,
}

impl PrfScore {
    fn len(&self) -> usize {
        self.tp + self.fp + self.fn_
    }
    fn score_set<T: Clone + Eq + std::hash::Hash>(&mut self, cand: &HashSet<T>, gold: &HashSet<T>) {
        self.tp += cand.intersection(gold).count();
        self.fp += cand.difference(gold).count();
        self.fn_ += gold.difference(cand).count();
    }
    fn precision(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fp) as f64 + 1e-100
    }
    fn recall(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fn_) as f64 + 1e-100
    }
    fn fscore(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        2.0 * ((p * r) / (p + r + 1e-100))
    }
}

/// `to_dict()` for the per-type / per-feat JSON views.
fn prf_to_json(prf: &PrfScore) -> Value {
    json!({"p": prf.precision(), "r": prf.recall(), "f": prf.fscore()})
}

/// Identity `Example.alignment` gate: scoring requires the predicted
/// tokenization to match the gold tokenization (x2y 1:1, x2y[i] == [i]).
fn require_identity_alignment(predicted: &Doc, reference: &Doc) -> Result<()> {
    let same = predicted.len() == reference.len()
        && (0..predicted.len()).all(|i| predicted.word(i) == reference.word(i));
    if same {
        Ok(())
    } else {
        Err(Error::Score(format!(
            "predicted tokenization does not match the gold doc ({} vs {} tokens); \
             scoring requires gold docs built from the same model's parse",
            predicted.len(),
            reference.len()
        )))
    }
}

/// The token attribute getters behind `score_token_attr`: Python
/// `getattr(token, attr)` returns the attribute's hash id (int), so sets
/// compare ids; `morph_key_getter` returns `token.morph.key`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Attr {
    Tag,
    Pos,
    Lemma,
    /// morph_key_getter: token.morph.key (the UFEATS string-store id).
    MorphKey,
}

impl Attr {
    fn key_name(self) -> &'static str {
        match self {
            Attr::Tag => "tag",
            Attr::Pos => "pos",
            Attr::Lemma => "lemma",
            Attr::MorphKey => "morph",
        }
    }

    /// getter(token, attr) — the value id. Unset (0) maps like Python:
    /// missing for tag/pos/lemma (getattr returns 0); `token.morph.key`
    /// for an UNSET morph is the EMPTY_MORPH key (MorphAnalysis([""]) adds
    /// the normalized "_" string), so 0 maps to strings["_"] here.
    fn value(self, doc: &Doc, i: usize) -> u64 {
        match self {
            Attr::Tag => doc.tags[i],
            Attr::Pos => doc.pos[i],
            Attr::Lemma => doc.lemmas[i],
            Attr::MorphKey => {
                let key = doc.morphs[i];
                if key == 0 {
                    doc.vocab.strings.add("_")
                } else {
                    key
                }
            }
        }
    }

    /// MISSING_VALUES = frozenset([None, 0, ""]): int getters see 0.
    fn is_missing(value: u64) -> bool {
        value == 0
    }
}

/// `Scorer.score_tokenization` (Tokenizer.score).
fn score_tokenization(examples: &[Example]) -> Result<Vec<(String, Value)>> {
    let mut acc_score = PrfScore::default();
    let mut prf_score = PrfScore::default();
    for ex in examples {
        // gold_doc.has_unknown_spaces: always false in this port (the
        // DocBin flag is written false; a Doc has no such field).
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        require_identity_alignment(pred_doc, gold_doc)?;
        let mut gold_spans: HashSet<(usize, usize)> = HashSet::new();
        let mut pred_spans: HashSet<(usize, usize)> = HashSet::new();
        for i in 0..gold_doc.len() {
            let t = gold_doc.token(i);
            if t.is_space() {
                continue;
            }
            gold_spans.insert((t.idx(), t.idx() + t.text().chars().count()));
        }
        for i in 0..pred_doc.len() {
            let t = pred_doc.token(i);
            if t.is_space() {
                continue;
            }
            pred_spans.insert((t.idx(), t.idx() + t.text().chars().count()));
            // align.x2y.lengths[token.i] != 1 -> fp; identity: 1:1 -> tp
            acc_score.tp += 1;
        }
        prf_score.score_set(&pred_spans, &gold_spans);
    }
    if acc_score.len() > 0 {
        Ok(vec![
            ("token_acc".into(), json!(acc_score.precision())),
            ("token_p".into(), json!(prf_score.precision())),
            ("token_r".into(), json!(prf_score.recall())),
            ("token_f".into(), json!(prf_score.fscore())),
        ])
    } else {
        Ok(vec![
            ("token_acc".into(), Value::Null),
            ("token_p".into(), Value::Null),
            ("token_r".into(), Value::Null),
            ("token_f".into(), Value::Null),
        ])
    }
}

/// `Scorer.score_token_attr` — accuracy over a token attribute
/// (tag_acc / pos_acc / lemma_acc / morph_acc).
fn score_token_attr(examples: &[Example], attr: Attr) -> Result<Vec<(String, Value)>> {
    let mut tag_score = PrfScore::default();
    for ex in examples {
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        require_identity_alignment(pred_doc, gold_doc)?;
        let mut gold_tags: HashSet<(usize, u64)> = HashSet::new();
        let mut missing_indices: HashSet<usize> = HashSet::new();
        for gold_i in 0..gold_doc.len() {
            let value = attr.value(gold_doc, gold_i);
            if !Attr::is_missing(value) {
                gold_tags.insert((gold_i, value));
            } else {
                missing_indices.insert(gold_i);
            }
        }
        let mut pred_tags: HashSet<(usize, u64)> = HashSet::new();
        for i in 0..pred_doc.len() {
            if pred_doc.token(i).is_space() {
                continue;
            }
            // identity alignment: 1:1, gold_i == i
            let gold_i = i;
            if !missing_indices.contains(&gold_i) {
                pred_tags.insert((gold_i, attr.value(pred_doc, i)));
            }
        }
        tag_score.score_set(&pred_tags, &gold_tags);
    }
    let key = format!("{}_acc", attr.key_name());
    if tag_score.len() == 0 {
        Ok(vec![(key, Value::Null)])
    } else {
        Ok(vec![(key, json!(tag_score.fscore()))])
    }
}

/// Insertion-ordered per-field PRF entry for score_token_attr_per_feat
/// (Python dict order; JSON dict compare is order-insensitive, but keep
/// insertion order for readable output).
fn per_feat_entry<'a>(
    per_feat: &'a mut Vec<(String, PrfScore)>,
    index: &mut HashMap<String, usize>,
    field: &str,
) -> &'a mut PrfScore {
    let idx = match index.get(field) {
        Some(&i) => i,
        None => {
            per_feat.push((field.to_string(), PrfScore::default()));
            let i = per_feat.len() - 1;
            index.insert(field.to_string(), i);
            i
        }
    };
    &mut per_feat[idx].1
}

/// `Scorer.score_token_attr_per_feat` — micro PRF + per-feat PRF over the
/// UFEATS features of a token attribute (morph here).
fn score_token_attr_per_feat(examples: &[Example]) -> Result<Vec<(String, Value)>> {
    let mut micro_score = PrfScore::default();
    let mut per_feat: Vec<(String, PrfScore)> = Vec::new();
    let mut field_index: HashMap<String, usize> = HashMap::new();
    for ex in examples {
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        require_identity_alignment(pred_doc, gold_doc)?;
        let mut gold_per_feat: HashMap<String, HashSet<(usize, String)>> = HashMap::new();
        let mut missing_indices: HashSet<usize> = HashSet::new();
        for gold_i in 0..gold_doc.len() {
            let value = Attr::MorphKey.value(gold_doc, gold_i);
            let morph = gold_doc.vocab.strings.get(value).unwrap_or("");
            if !Attr::is_missing(value) && morph != spacy_core::morphology::Morphology::EMPTY_MORPH
            {
                for feat in morph.split('|') {
                    let field = feat.split('=').next().unwrap_or("");
                    per_feat_entry(&mut per_feat, &mut field_index, field);
                    gold_per_feat
                        .entry(field.to_string())
                        .or_default()
                        .insert((gold_i, feat.to_string()));
                }
            } else {
                missing_indices.insert(gold_i);
            }
        }
        let mut pred_per_feat: HashMap<String, HashSet<(usize, String)>> = HashMap::new();
        for i in 0..pred_doc.len() {
            if pred_doc.token(i).is_space() {
                continue;
            }
            let gold_i = i;
            if !missing_indices.contains(&gold_i) {
                let value = Attr::MorphKey.value(pred_doc, i);
                let morph = pred_doc.vocab.strings.get(value).unwrap_or("");
                if !Attr::is_missing(value)
                    && morph != spacy_core::morphology::Morphology::EMPTY_MORPH
                {
                    for feat in morph.split('|') {
                        let field = feat.split('=').next().unwrap_or("");
                        per_feat_entry(&mut per_feat, &mut field_index, field);
                        pred_per_feat
                            .entry(field.to_string())
                            .or_default()
                            .insert((gold_i, feat.to_string()));
                    }
                }
            }
        }
        for (field, prf) in &mut per_feat {
            let empty: HashSet<(usize, String)> = HashSet::new();
            let pred = pred_per_feat.get(field).unwrap_or(&empty);
            let gold = gold_per_feat.get(field).unwrap_or(&empty);
            micro_score.score_set(pred, gold);
            prf.score_set(pred, gold);
        }
    }
    if micro_score.len() > 0 {
        let mut per_type = Map::new();
        for (field, prf) in &per_feat {
            per_type.insert(field.clone(), prf_to_json(prf));
        }
        Ok(vec![
            ("morph_micro_p".into(), json!(micro_score.precision())),
            ("morph_micro_r".into(), json!(micro_score.recall())),
            ("morph_micro_f".into(), json!(micro_score.fscore())),
            ("morph_per_feat".into(), Value::Object(per_type)),
        ])
    } else {
        Ok(vec![
            ("morph_micro_p".into(), Value::Null),
            ("morph_micro_r".into(), Value::Null),
            ("morph_micro_f".into(), Value::Null),
            ("morph_per_feat".into(), Value::Null),
        ])
    }
}

/// The dep string getter of `parser_score`: the dep label lowercased
/// (`dep_getter`); the empty string is the missing value.
fn dep_string(doc: &Doc, i: usize) -> String {
    doc.vocab
        .strings
        .get(doc.deps[i])
        .unwrap_or("")
        .to_lowercase()
}

/// `Scorer.score_deps` with parser_score's defaults (getter lowercases,
/// ignore_labels ("p", "punct")): dep_uas / dep_las / dep_las_per_type.
fn score_deps(examples: &[Example]) -> Result<Vec<(String, Value)>> {
    const IGNORE_LABELS: [&str; 2] = ["p", "punct"];
    let mut unlabelled = PrfScore::default();
    let mut labelled = PrfScore::default();
    let mut labelled_per_dep: Vec<(String, PrfScore)> = Vec::new();
    for ex in examples {
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        require_identity_alignment(pred_doc, gold_doc)?;
        let mut gold_deps: HashSet<(usize, usize, String)> = HashSet::new();
        let mut gold_deps_per_dep: HashMap<String, HashSet<(usize, usize, String)>> =
            HashMap::new();
        let mut missing_indices: HashSet<usize> = HashSet::new();
        for gold_i in 0..gold_doc.len() {
            let dep = dep_string(gold_doc, gold_i);
            let head = gold_doc.heads[gold_i];
            if dep.is_empty() {
                missing_indices.insert(gold_i);
            } else if !IGNORE_LABELS.contains(&dep.as_str()) {
                gold_deps.insert((gold_i, head, dep.clone()));
                gold_deps_per_dep
                    .entry(dep.clone())
                    .or_default()
                    .insert((gold_i, head, dep.clone()));
                // labelled_per_dep[dep] = PRFScore() on first sight
                if !labelled_per_dep.iter().any(|(d, _)| d == &dep) {
                    labelled_per_dep.push((dep.clone(), PrfScore::default()));
                }
            }
        }
        let mut pred_deps: HashSet<(usize, usize, String)> = HashSet::new();
        let mut pred_deps_per_dep: HashMap<String, HashSet<(usize, usize, String)>> =
            HashMap::new();
        for i in 0..pred_doc.len() {
            if pred_doc.token(i).is_space() {
                continue;
            }
            // identity alignment: gold_i == i (never None)
            let gold_i = i;
            if !missing_indices.contains(&gold_i) {
                let dep = dep_string(pred_doc, i);
                let head = pred_doc.heads[i];
                if !IGNORE_LABELS.contains(&dep.as_str())
                    && !pred_doc.token(i).text().trim().is_empty()
                {
                    // identity alignment: gold_head == head
                    let gold_head = head;
                    pred_deps.insert((gold_i, gold_head, dep.clone()));
                    pred_deps_per_dep
                        .entry(dep.clone())
                        .or_default()
                        .insert((gold_i, gold_head, dep));
                }
            }
        }
        labelled.score_set(&pred_deps, &gold_deps);
        for (dep, prf) in &mut labelled_per_dep {
            let empty: HashSet<(usize, usize, String)> = HashSet::new();
            prf.score_set(
                pred_deps_per_dep.get(dep).unwrap_or(&empty),
                gold_deps_per_dep.get(dep).unwrap_or(&empty),
            );
        }
        // labels first seen on the pred side get per-dep entries too
        // (Python: labelled_per_dep[dep] = PRFScore() inside the pred loop)
        for dep in pred_deps_per_dep.keys() {
            if !labelled_per_dep.iter().any(|(d, _)| d == dep) {
                labelled_per_dep.push((dep.clone(), PrfScore::default()));
            }
        }
        unlabelled.score_set(
            &pred_deps
                .iter()
                .map(|(g, h, _)| (*g, *h))
                .collect::<HashSet<_>>(),
            &gold_deps
                .iter()
                .map(|(g, h, _)| (*g, *h))
                .collect::<HashSet<_>>(),
        );
    }
    if unlabelled.len() > 0 {
        let mut per_type = Map::new();
        for (dep, prf) in &labelled_per_dep {
            per_type.insert(dep.clone(), prf_to_json(prf));
        }
        Ok(vec![
            ("dep_uas".into(), json!(unlabelled.fscore())),
            ("dep_las".into(), json!(labelled.fscore())),
            ("dep_las_per_type".into(), Value::Object(per_type)),
        ])
    } else {
        Ok(vec![
            ("dep_uas".into(), Value::Null),
            ("dep_las".into(), Value::Null),
            ("dep_las_per_type".into(), Value::Null),
        ])
    }
}

/// `Scorer.score_spans(examples, "sents", has_annotation=has_sents)` with
/// `sents_per_type` deleted (senter_score / parser_score). Spans compare as
/// (label, start, end - 1); sentence spans carry the empty label, so the
/// sets compare (start, end - 1) pairs. Docs without sentence annotation
/// (require_complete) are skipped on the gold side; when the PRED doc lacks
/// annotation its spans are not collected (all gold spans become FN).
fn score_sents(examples: &[Example]) -> Result<Vec<(String, Value)>> {
    let mut score = PrfScore::default();
    for ex in examples {
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        // has_sents(doc) = doc.has_annotation("SENT_START")
        if !gold_doc.has_annotation(DocAttr::SentStart, true) {
            continue;
        }
        let mut gold_spans: HashSet<(usize, usize)> = HashSet::new();
        let mut pred_spans: HashSet<(usize, usize)> = HashSet::new();
        for (start, end) in gold_doc.sents().map_err(|e| Error::Score(e.to_string()))? {
            gold_spans.insert((start, end - 1));
        }
        if pred_doc.has_annotation(DocAttr::SentStart, true) {
            // example.get_aligned_spans_x2y: identity alignment keeps spans
            for (start, end) in pred_doc.sents().map_err(|e| Error::Score(e.to_string()))? {
                pred_spans.insert((start, end - 1));
            }
        }
        score.score_set(&pred_spans, &gold_spans);
    }
    if score.len() > 0 {
        Ok(vec![
            ("sents_p".into(), json!(score.precision())),
            ("sents_r".into(), json!(score.recall())),
            ("sents_f".into(), json!(score.fscore())),
        ])
    } else {
        Ok(vec![
            ("sents_p".into(), Value::Null),
            ("sents_r".into(), Value::Null),
            ("sents_f".into(), Value::Null),
        ])
    }
}

/// `get_ner_prf` (ner_score): micro-PRF and per-entity PRF over doc.ents.
fn get_ner_prf(examples: &[Example]) -> Result<Vec<(String, Value)>> {
    // insertion-ordered per-type PRF (defaultdict(PRFScore))
    let mut score_per_type: Vec<(String, PrfScore)> = Vec::new();
    for ex in examples {
        let (pred_doc, gold_doc) = (ex.predicted, ex.reference);
        if !gold_doc.has_annotation(DocAttr::EntIob, true) {
            continue;
        }
        let label_of = |vocab: &spacy_core::Vocab, id: u64| -> String {
            vocab.strings.get(id).unwrap_or("").to_string()
        };
        let mut golds: HashSet<(String, usize, usize)> = gold_doc
            .ents()
            .iter()
            .map(|e| (label_of(&gold_doc.vocab, e.label), e.start, e.end))
            .collect();
        for pred_ent in pred_doc.ents() {
            let label = label_of(&pred_doc.vocab, pred_ent.label);
            if !score_per_type.iter().any(|(l, _)| l == &label) {
                score_per_type.push((label.clone(), PrfScore::default()));
            }
            // indices = align_x2y[start:end] — identity: the span itself
            let (start, end) = (pred_ent.start, pred_ent.end);
            // skip spans missing gold annotation (neither right nor wrong)
            let annotated = (start..end).all(|t| gold_doc.ent_iob(t) != 0);
            if annotated {
                let key = (label.clone(), start, end);
                if golds.contains(&key) {
                    let prf = score_per_type
                        .iter_mut()
                        .find(|(l, _)| l == &label)
                        .map(|(_, p)| p)
                        .expect("entry created above");
                    prf.tp += 1;
                    golds.remove(&key);
                } else {
                    let prf = score_per_type
                        .iter_mut()
                        .find(|(l, _)| l == &label)
                        .map(|(_, p)| p)
                        .expect("entry created above");
                    prf.fp += 1;
                }
            }
        }
        for (label, _, _) in &golds {
            if !score_per_type.iter().any(|(l, _)| l == label) {
                score_per_type.push((label.clone(), PrfScore::default()));
            }
        }
        for (label, _, _) in &golds {
            let prf = score_per_type
                .iter_mut()
                .find(|(l, _)| l == label)
                .map(|(_, p)| p)
                .expect("entry created above");
            prf.fn_ += 1;
        }
    }
    let mut totals = PrfScore::default();
    for prf in &score_per_type {
        totals.tp += prf.1.tp;
        totals.fp += prf.1.fp;
        totals.fn_ += prf.1.fn_;
    }
    if totals.len() > 0 {
        let mut per_type = Map::new();
        for (label, prf) in &score_per_type {
            per_type.insert(label.clone(), prf_to_json(prf));
        }
        Ok(vec![
            ("ents_p".into(), json!(totals.precision())),
            ("ents_r".into(), json!(totals.recall())),
            ("ents_f".into(), json!(totals.fscore())),
            ("ents_per_type".into(), Value::Object(per_type)),
        ])
    } else {
        Ok(vec![
            ("ents_p".into(), Value::Null),
            ("ents_r".into(), Value::Null),
            ("ents_f".into(), Value::Null),
            ("ents_per_type".into(), Value::Null),
        ])
    }
}

fn merge(out: &mut Map<String, Value>, entries: Vec<(String, Value)>) {
    for (key, value) in entries {
        out.insert(key, value);
    }
}

/// `Scorer.score` over the pipeline: the tokenizer's score_tokenization
/// first, then every ACTIVE component's Python default `score` in pipeline
/// order (tagger -> tag_acc, parser -> sents + dep, ner -> ents,
/// attribute_ruler -> tag/pos/morph/lemma, morphologizer -> pos/morph,
/// lemmatizer(s) -> lemma, senter -> sents). Components without a Python
/// score (tok2vec, transformer, entity_ruler, span_ruler, spancat,
/// textcat — cats scoring is a documented gap —, entity_linker,
/// span_finder) contribute nothing.
pub fn score_pipeline(nlp: &Language, examples: &[Example]) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    merge(&mut out, score_tokenization(examples)?);
    for (_name, comp) in nlp.active_pipeline() {
        match comp {
            Component::Tagger(_) => merge(&mut out, score_token_attr(examples, Attr::Tag)?),
            Component::Parser(_) => {
                merge(&mut out, score_sents(examples)?);
                merge(&mut out, score_deps(examples)?);
            }
            Component::Ner(_) => merge(&mut out, get_ner_prf(examples)?),
            Component::AttributeRuler(_) => {
                merge(&mut out, score_token_attr(examples, Attr::Tag)?);
                merge(&mut out, score_token_attr(examples, Attr::Pos)?);
                merge(&mut out, score_token_attr(examples, Attr::MorphKey)?);
                merge(&mut out, score_token_attr_per_feat(examples)?);
                merge(&mut out, score_token_attr(examples, Attr::Lemma)?);
            }
            Component::Lemmatizer(_) | Component::EditTreeLemmatizer(_) => {
                merge(&mut out, score_token_attr(examples, Attr::Lemma)?);
            }
            Component::Morphologizer(_) => {
                merge(&mut out, score_token_attr(examples, Attr::Pos)?);
                merge(&mut out, score_token_attr(examples, Attr::MorphKey)?);
                merge(&mut out, score_token_attr_per_feat(examples)?);
            }
            Component::Senter(_) => merge(&mut out, score_sents(examples)?),
            _ => {}
        }
    }
    Ok(out)
}
