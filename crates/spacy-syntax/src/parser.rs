//! Pipe-level greedy decoding: port of the inference paths of
//! `spacy/pipeline/transition_parser.pyx` (`Parser`: `predict`, `greedy_parse`,
//! `set_annotations`, `c_transition_batch`), `dep_parser.pyx`
//! (`DependencyParser`) and `ner.pyx` (`EntityRecognizer`), spaCy v3.8.21.
//!
//! Beam decoding (`beam_parse`, `_beam_utils`) is not ported yet; the state
//! batch structure is preserved so it can be added without reshaping.

use crate::arc_eager::ArcEager;
use crate::{Error, Result};
use crate::greedy::greedy_loop;
use crate::model::ParserModel;
use crate::ner::BiluMooreNer;
use crate::state::State;
use crate::transition::TransitionSystem;
use ndarray::Array2;
use spacy_core::Doc;

/// Dependency parser component (`DependencyParser`): arc-eager system +
/// step model.
#[derive(Debug, Clone, Default)]
pub struct TransitionParser {
    pub system: ArcEager,
    /// The `TransitionBasedParser.v2` step model. `None` until the pipeline
    /// agent loads it (tok2vec forward is pending in spacy-nn); forced-move /
    /// precomputed-table paths work without it.
    pub model: Option<ParserModel>,
}

impl TransitionParser {
    pub fn new(system: ArcEager) -> TransitionParser {
        TransitionParser {
            system,
            model: None,
        }
    }

    /// Greedy parse of one doc, writing heads/deps/sent-starts onto it
    /// (`greedy_parse` + `set_annotations` + `postprocesses`). Requires a
    /// model with a precomputed feature table (`ParserModel::precompute`) —
    /// the tok2vec forward is pending in spacy-nn. Use
    /// [`TransitionParser::parse_greedy_with_scores`] to supply scores
    /// directly.
    pub fn parse_greedy(&self, doc: &mut Doc) -> Result<()> {
        let Some(model) = &self.model else {
            return Err(Error::Unsupported(
                "TransitionParser has no model; set ParserModel (with precomputed cached table) \
                 or use parse_greedy_with_scores"
                    .into(),
            ));
        };
        if model.cached.is_none() {
            return Err(Error::Unsupported(
                "ParserModel feature table not precomputed (tok2vec forward pending spacy-nn); \
                 call ParserModel::precompute(tokvecs) first"
                    .into(),
            ));
        }
        self.parse_greedy_inner(doc, |live| model.predict_scores(live))
    }

    /// Greedy parse with caller-provided per-round scores — the test seam and
    /// the seam spacy-pipeline can use until spacy-nn lands. `score` receives
    /// the live states each round and returns (n_live, n_classes) scores.
    pub fn parse_greedy_with_scores<F>(&self, doc: &mut Doc, score: F) -> Result<()>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        self.parse_greedy_inner(doc, score)
    }

    /// `Parser.set_annotations` for the dependency parser:
    /// `moves.set_annotations(state, doc)` first (arcs → heads/deps, then
    /// `set_children_from_heads` on the decorated tree), then the
    /// `postprocesses` hooks — for `DependencyParser` exactly
    /// `[nonproj.deprojectivize]` (the `merge_subtokens` hook only runs with
    /// `learn_tokens=True`, which sm does not use).
    fn parse_greedy_inner<F>(&self, doc: &mut Doc, score: F) -> Result<()>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        let mut states = vec![State::from_doc(doc)];
        states = greedy_loop(&self.system, states, score)?;
        self.system.set_annotations(&states[0], doc)?;
        // DependencyParser.postprocesses: pseudo-projective label
        // deprojection (strips `X||Y` decorations, lifting heads). Must run
        // after set_annotations (it reads the decorated labels and the edge
        // snapshot set_children_from_heads produced).
        crate::nonproj::deprojectivize(doc)?;
        Ok(())
    }
}

/// Named-entity recognizer component (`EntityRecognizer`): Bilu-Moore system.
#[derive(Debug, Clone, Default)]
pub struct EntityRecognizer {
    pub system: BiluMooreNer,
    pub model: Option<ParserModel>,
}

impl EntityRecognizer {
    pub fn new(system: BiluMooreNer) -> EntityRecognizer {
        EntityRecognizer {
            system,
            model: None,
        }
    }

    /// Greedy NER over one doc, writing `doc.ents` (`greedy_parse` +
    /// `set_annotations`). Unlike the dependency parser, `Parser`'s
    /// `_ensure_labels_are_added` is active for NER: preset entity labels in
    /// the doc extend the moves table (new rows are unseen classes). Same
    /// model preconditions as [`TransitionParser::parse_greedy`].
    pub fn recognize(&self, doc: &mut Doc) -> Result<()> {
        let Some(model) = &self.model else {
            return Err(Error::Unsupported(
                "EntityRecognizer has no model; set ParserModel (with precomputed cached table) \
                 or use recognize_with_scores"
                    .into(),
            ));
        };
        if model.cached.is_none() {
            return Err(Error::Unsupported(
                "ParserModel feature table not precomputed (tok2vec forward pending spacy-nn); \
                 call ParserModel::precompute(tokvecs) first"
                    .into(),
            ));
        }
        self.recognize_inner(doc, |live| model.predict_scores(live))
    }

    /// Greedy NER with caller-provided per-round scores.
    pub fn recognize_with_scores<F>(&self, doc: &mut Doc, score: F) -> Result<()>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        self.recognize_inner(doc, score)
    }

    fn recognize_inner<F>(&self, doc: &mut Doc, score: F) -> Result<()>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        let mut system = self.system.clone();
        // Parser._ensure_labels_are_added(docs): active for NER only.
        let resized = system.ensure_labels_are_added(&[&*doc]);
        let _ = resized; // resize_output is a training-graph concern; the
                         // greedy loop only needs the extended valid set.
        let mut states = vec![State::from_doc(doc)];
        states = greedy_loop(&system, states, score)?;
        system.set_annotations(&states[0], doc)?;
        Ok(())
    }
}
