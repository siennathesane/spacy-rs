//! Pipe-level decoding: port of the inference paths of
//! `spacy/pipeline/transition_parser.pyx` (`Parser`: `predict`, `greedy_parse`,
//! `beam_parse`, `set_annotations`, `c_transition_batch`), `dep_parser.pyx`
//! (`DependencyParser`) and `ner.pyx` (`EntityRecognizer`), spaCy v3.8.21.
//! The beam machinery itself lives in [`crate::beam`] (thinc `Beam` +
//! `_beam_utils.BeamBatch`).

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

    /// Beam parse of one doc, writing heads/deps/sent-starts onto it
    /// (`Parser.beam_parse` + `Parser.set_annotations` + postprocesses).
    /// Requires the same model preconditions as
    /// [`TransitionParser::parse_greedy`]; use
    /// [`TransitionParser::parse_beam_with_scores`] to supply per-round
    /// scores directly.
    ///
    /// `beam_width`/`beam_density` are the `Parser` cfg keys of the same
    /// names. `beam_update_prob` is accepted for signature parity with the
    /// cfg, but is a training-only knob (`Parser.update` decides beam vs
    /// greedy updates with it); the prediction path never reads it. Note
    /// `Parser.predict` routes `beam_width == 1` to the greedy path — the
    /// pipeline crate should do the same and not call this with width 1.
    pub fn parse_beam(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        beam_update_prob: f64,
    ) -> Result<()> {
        let Some(model) = &self.model else {
            return Err(Error::Unsupported(
                "TransitionParser has no model; set ParserModel (with precomputed cached table) \
                 or use parse_beam_with_scores"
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
        self.parse_beam_inner(
            doc,
            beam_width,
            beam_density,
            beam_update_prob,
            |live| model.predict_scores(live),
        )
        .map(|_| ())
    }

    /// Beam parse with caller-provided per-round scores — the test seam and
    /// the seam spacy-pipeline can use until spacy-nn lands. `score` receives
    /// the unfinished beam states of the round, flattened in beam order, and
    /// returns one (n_states, n_classes) score row per state. Returns the
    /// winning beam score (`beam.score`, the top slot's accumulated score
    /// including the finished-state path-average bumps).
    pub fn parse_beam_with_scores<F>(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        beam_update_prob: f64,
        score: F,
    ) -> Result<f32>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        self.parse_beam_inner(doc, beam_width, beam_density, beam_update_prob, score)
    }

    fn parse_beam_inner<F>(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        _beam_update_prob: f64,
        score: F,
    ) -> Result<f32>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        let states = vec![State::from_doc(doc)];
        let beams = crate::beam::beam_parse_states(
            &self.system,
            states,
            score,
            beam_width,
            beam_density,
        )?;
        // set_annotations -> collect_states: the best state of each beam is
        // beam.at(0); then the postprocesses hooks (deprojectivize — same
        // ordering as the greedy path).
        self.system.set_annotations(beams[0].best_state(), doc)?;
        crate::nonproj::deprojectivize(doc)?;
        Ok(beams[0].score())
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

    /// Beam NER over one doc (`EntityRecognizer` inherits the parser's
    /// `beam_parse`; `_ensure_labels_are_added` runs here as well). Same cfg
    /// semantics as [`TransitionParser::parse_beam`]; requires the same
    /// model preconditions as [`EntityRecognizer::recognize`].
    pub fn recognize_beam(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        beam_update_prob: f64,
    ) -> Result<()> {
        let Some(model) = &self.model else {
            return Err(Error::Unsupported(
                "EntityRecognizer has no model; set ParserModel (with precomputed cached table) \
                 or use recognize_beam_with_scores"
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
        self.recognize_beam_inner(
            doc,
            beam_width,
            beam_density,
            beam_update_prob,
            |live| model.predict_scores(live),
        )
        .map(|_| ())
    }

    /// Beam NER with caller-provided per-round scores. Returns the winning
    /// beam score, like [`TransitionParser::parse_beam_with_scores`].
    pub fn recognize_beam_with_scores<F>(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        beam_update_prob: f64,
        score: F,
    ) -> Result<f32>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        self.recognize_beam_inner(doc, beam_width, beam_density, beam_update_prob, score)
    }

    fn recognize_beam_inner<F>(
        &self,
        doc: &mut Doc,
        beam_width: usize,
        beam_density: f64,
        _beam_update_prob: f64,
        score: F,
    ) -> Result<f32>
    where
        F: FnMut(&[&State]) -> Result<Array2<f32>>,
    {
        let mut system = self.system.clone();
        let resized = system.ensure_labels_are_added(&[&*doc]);
        let _ = resized;
        let states = vec![State::from_doc(doc)];
        let beams =
            crate::beam::beam_parse_states(&system, states, score, beam_width, beam_density)?;
        system.set_annotations(beams[0].best_state(), doc)?;
        Ok(beams[0].score())
    }
}
