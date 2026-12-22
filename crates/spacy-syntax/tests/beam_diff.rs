//! Differential tests for beam decoding against the real en_core_web_sm
//! parser / NER with cfg beam_width=4 (spaCy v3.8.21 + thinc 10.0.0 Beam).
//!
//! Fixtures (scratch/beam/gen_beam_fixture.py) replicate `Parser.beam_parse`
//! via `_beam_utils.BeamBatch` and dump, per doc: tokvecs (from the shared
//! tok2vec pipe's doc.tensor), per-round unfinished-state feature ids and
//! raw ParserStepModel score rows, the beam slot structure (history /
//! accumulated score / finality / beam-level done) after every advance, and
//! final annotations (post set_annotations + deprojectivize) with the
//! winning beam score. The Python script asserts the manual beam path equals
//! the full `nlp(text)` pipeline with the same beam cfg.
//!
//! * `beam_score_fed_replay*` feed the dumped score rows (exact f32 round
//!   trips) and require bitwise-equal slot scores, equal structures and
//!   annotations, and the exact winning beam score.
//! * `beam_from_tokvecs*` run the Rust scoring path
//!   (`ParserModel::precompute` + `predict_scores`) on the dumped tokvecs —
//!   i.e. the same seams the pipeline crate will use — and require exact
//!   annotations and near-equal beam scores.

mod common;

use common::{doc_from, load_json, Statics, SystemDef};
use ndarray::Array2;
use serde::Deserialize;
use spacy_core::Doc;
use spacy_syntax::{
    beam_loop_with_observer, deprojectivize, ArcEager, BiluMooreNer, EntityRecognizer,
    State, TransitionParser, TransitionSystem, BEGIN, BREAK, IN, LAST, LEFT, MISSING, OUT,
    REDUCE, RIGHT, SHIFT, UNIT,
};

fn arc_kind(code: &str) -> u32 {
    match code {
        "S" => SHIFT,
        "D" => REDUCE,
        "L" => LEFT,
        "R" => RIGHT,
        "B" => BREAK,
        other => panic!("bad arc move {other}"),
    }
}

fn ner_kind(code: &str) -> u32 {
    match code {
        "M" => MISSING,
        "B" => BEGIN,
        "I" => IN,
        "L" => LAST,
        "U" => UNIT,
        "O" => OUT,
        other => panic!("bad ner move {other}"),
    }
}

// -- fixture schema ----------------------------------------------------------

#[derive(Deserialize)]
struct BeamFixture {
    kind: String,
    #[allow(dead_code)]
    system: SystemDef,
    statics_file: String,
    #[serde(rename = "nF")]
    n_f: usize,
    width: usize,
    density: f64,
    docs: Vec<BeamDoc>,
}

#[derive(Deserialize)]
struct BeamDoc {
    #[allow(dead_code)]
    text: String,
    words: Vec<String>,
    spaces: Vec<bool>,
    tokvecs: Vec<Vec<f32>>,
    rounds: Vec<BeamRound>,
    #[serde(rename = "final")]
    final_: FinalDef,
}

#[derive(Deserialize)]
struct BeamRound {
    /// (beam, slot) of each unfinished state, in score-row order.
    rows: Vec<[usize; 2]>,
    /// Feature token ids per unfinished state ((n_states, nF)).
    ids: Vec<Vec<i32>>,
    /// Raw model score rows ((n_states, n_classes), exact f32 round trip).
    scores: Vec<Vec<f32>>,
    /// Beam structure before the advance (per beam).
    #[allow(dead_code)]
    pre: Vec<BeamSnap>,
    /// Beam structure after advance + check_done (per beam).
    post: Vec<BeamSnap>,
}

#[derive(Deserialize)]
struct BeamSnap {
    slots: Vec<SlotSnap>,
    done: bool,
}

#[derive(Deserialize)]
struct SlotSnap {
    hist: Vec<usize>,
    score: f32,
    #[serde(rename = "final")]
    final_: bool,
}

#[derive(Deserialize)]
struct FinalDef {
    #[serde(default)]
    heads: Vec<usize>,
    #[serde(default)]
    dep_hashes: Vec<u64>,
    #[serde(default)]
    sent_starts: Vec<Option<bool>>,
    /// [start, end, label_str, label_hash]
    #[serde(default)]
    ents: Vec<[serde_json::Value; 4]>,
    beam_score: f32,
}

/// The weight dump lives in the greedy step fixture for the same pipe (same
/// model); the beam fixture references it by filename.
#[derive(Deserialize)]
struct StepFixtureLite {
    #[allow(dead_code)]
    system: SystemDef,
    statics: Statics,
}

/// Concrete transition system + the step fixture's weight dump. The beam
/// fixture's system dump and the step fixture's are the same moves table;
/// the step fixture's carries `root_label_hash` (needed by ArcEager).
fn build_fixture(fx: &BeamFixture) -> (Box<dyn TransitionSystem>, StepFixtureLite) {
    let step: StepFixtureLite = load_json(&fx.statics_file);
    assert_eq!(
        fx.system.classes.len(),
        step.system.classes.len(),
        "system dumps disagree"
    );
    let rows: Vec<(u32, u64, bool)> = fx
        .system
        .classes
        .iter()
        .map(|c| {
            (
                if fx.kind == "parser" {
                    arc_kind(&c.move_code)
                } else {
                    ner_kind(&c.move_code)
                },
                c.label_hash,
                false,
            )
        })
        .collect();
    let system: Box<dyn TransitionSystem> = if fx.kind == "parser" {
        Box::new(ArcEager::from_table(step.system.root_label_hash, rows))
    } else {
        Box::new(BiluMooreNer::from_table(rows))
    };
    (system, step)
}

fn tokvecs_matrix(doc_def: &BeamDoc) -> Array2<f32> {
    let n_tok = doc_def.tokvecs.len();
    let n_i = doc_def.tokvecs[0].len();
    Array2::from_shape_vec(
        (n_tok, n_i),
        doc_def.tokvecs.iter().flatten().copied().collect(),
    )
    .unwrap()
}

/// Assert the live beams match a dumped snapshot exactly (bitwise slot
/// scores: both sides accumulate the same f32 move scores in the same order).
fn assert_beam_structure(beams: &[spacy_syntax::Beam], want: &[BeamSnap], what: &str) {
    assert_eq!(beams.len(), want.len(), "{what}: beam count");
    for (bi, (beam, want_beam)) in beams.iter().zip(want.iter()).enumerate() {
        assert_eq!(beam.size(), want_beam.slots.len(), "{what}: beam {bi} size");
        assert_eq!(beam.is_done(), want_beam.done, "{what}: beam {bi} done");
        for (si, want_slot) in want_beam.slots.iter().enumerate() {
            assert_eq!(
                beam.history(si),
                want_slot.hist,
                "{what}: beam {bi} slot {si} history"
            );
            assert_eq!(
                beam.slot_score(si),
                want_slot.score,
                "{what}: beam {bi} slot {si} score"
            );
            assert_eq!(
                beam.state(si).is_final(),
                want_slot.final_,
                "{what}: beam {bi} slot {si} final"
            );
        }
    }
}

fn assert_final(doc: &Doc, want: &FinalDef, what: &str) {
    assert_eq!(doc.heads, want.heads, "{what}: heads");
    let deps: Vec<u64> = doc.deps.clone();
    assert_eq!(deps, want.dep_hashes, "{what}: dep hashes");
    let sents: Vec<Option<bool>> = (0..doc.len()).map(|i| doc.is_sent_start(i)).collect();
    assert_eq!(sents, want.sent_starts, "{what}: sent starts");
    let ents: Vec<(usize, usize, u64)> =
        doc.ents().iter().map(|e| (e.start, e.end, e.label)).collect();
    let want_ents: Vec<(usize, usize, u64)> = want
        .ents
        .iter()
        .map(|e| {
            (
                e[0].as_u64().unwrap() as usize,
                e[1].as_u64().unwrap() as usize,
                e[3].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(ents, want_ents, "{what}: ents");
}

// -- (a) exact score-fed replays ----------------------------------------------

/// Feed the dumped score rows and require bitwise-equal slot scores, equal
/// per-round structure, identical annotations and the exact beam score.
fn replay_score_fed(fx: &BeamFixture, doc_def: &BeamDoc, what: &str) -> f32 {
    let (system, _step) = build_fixture(fx);
    let words: Vec<&str> = doc_def.words.iter().map(|s| s.as_str()).collect();
    let doc = doc_from(&words, &doc_def.spaces);
    let rounds = &doc_def.rounds;
    let mut round_i = 0usize;
    let beams = beam_loop_with_observer(
        system.as_ref(),
        vec![State::from_doc(&doc)],
        |live| {
            let round = &rounds[round_i];
            assert_eq!(
                live.len(),
                round.rows.len(),
                "{what}: round {round_i} state count"
            );
            for (k, st) in live.iter().enumerate() {
                let [b, _s] = round.rows[k];
                assert_eq!(b, 0, "{what}: round {round_i} row {k} beam idx");
                assert_eq!(
                    st.context_tokens(fx.n_f),
                    round.ids[k],
                    "{what}: round {round_i} row {k} feature ids"
                );
            }
            let n_rows = round.scores.len();
            let n_cols = round.scores[0].len();
            let scores = Array2::from_shape_vec(
                (n_rows, n_cols),
                round.scores.iter().flatten().copied().collect(),
            )
            .unwrap();
            round_i += 1;
            Ok(scores)
        },
        fx.width,
        fx.density,
        |beams, ri| {
            assert_beam_structure(beams, &rounds[ri].post, &format!("{what}: round {ri} post"));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(round_i, rounds.len(), "{what}: consumed all rounds");

    let out_doc = annotate(fx, system.as_ref(), &beams, &doc_def.words, &doc_def.spaces);
    assert_final(&out_doc, &doc_def.final_, what);
    assert_eq!(
        beams[0].score(),
        doc_def.final_.beam_score,
        "{what}: winning beam score"
    );
    beams[0].score()
}

/// set_annotations (+ deprojectivize for the parser) of the best beam state
/// onto a fresh doc — the `collect_states` / `set_annotations` path.
fn annotate(
    fx: &BeamFixture,
    system: &dyn TransitionSystem,
    beams: &[spacy_syntax::Beam],
    words: &[String],
    spaces: &[bool],
) -> Doc {
    let words: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
    let mut out_doc = doc_from(&words, spaces);
    system
        .set_annotations(beams[0].best_state(), &mut out_doc)
        .unwrap();
    if fx.kind == "parser" {
        deprojectivize(&mut out_doc).unwrap();
    }
    out_doc
}

// -- (b) full tokvecs path (the seams spacy-pipeline will use) ------------------

/// Build the model from the step fixture's weights, precompute the dumped
/// tokvecs, run the beam on our own scores. Annotations must match exactly;
/// the beam score may drift by accumulated f32 ulps (Rust precompute vs
/// numpy cached table), so compare within tolerance. Also soft-checks our
/// own per-round score rows against the dumped ones.
fn run_from_tokvecs(fx: &BeamFixture, doc_def: &BeamDoc, what: &str) {
    let (system, step) = build_fixture(fx);
    let words: Vec<&str> = doc_def.words.iter().map(|s| s.as_str()).collect();
    let doc = doc_from(&words, &doc_def.spaces);
    if fx.kind == "ner" {
        // EntityRecognizer paths run _ensure_labels_are_added; fresh fixture
        // docs carry no preset ents, so it must not grow the table. (Do it
        // on the concrete system before trait-object dispatch below.)
        let rows: Vec<(u32, u64, bool)> = fx
            .system
            .classes
            .iter()
            .map(|c| (ner_kind(&c.move_code), c.label_hash, false))
            .collect();
        let mut concrete = BiluMooreNer::from_table(rows);
        let grown = concrete.ensure_labels_are_added(&[&doc]);
        assert!(!grown, "{what}: ensure_labels_are_added grew the table");
    }

    let mut model = common::build_model(&step.statics);
    model.precompute(&tokvecs_matrix(doc_def)).unwrap();
    assert!(model.cached.is_some());

    let mut round_i = 0usize;
    let beams = beam_loop_with_observer(
        system.as_ref(),
        vec![State::from_doc(&doc)],
        |live| {
            let scores = model.predict_scores(live)?;
            // Soft-check our own score rows against the dumped ones (the
            // score-fed replays cover exactness; this tracks scoring drift).
            let round = &doc_def.rounds[round_i];
            for (k, row) in scores.rows().into_iter().enumerate() {
                common::assert_approx(
                    &format!("{what}: round {round_i} state {k} scores (rust-computed)"),
                    &row.to_vec(),
                    &round.scores[k],
                    2e-3,
                );
            }
            round_i += 1;
            Ok(scores)
        },
        fx.width,
        fx.density,
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(round_i, doc_def.rounds.len(), "{what}: round count");

    let out_doc = annotate(fx, system.as_ref(), &beams, &doc_def.words, &doc_def.spaces);
    assert_final(&out_doc, &doc_def.final_, what);
    let got = beams[0].score();
    let want = doc_def.final_.beam_score;
    assert!(
        (got - want).abs() <= 5e-3,
        "{what}: beam score {got} vs python {want}"
    );
}

#[test]
fn beam_score_fed_replay_parser() {
    let fx: BeamFixture = load_json("parser_beam.json");
    assert_eq!(fx.kind, "parser");
    assert_eq!(fx.width, 4);
    assert_eq!(fx.density, 0.0);
    for doc_def in &fx.docs {
        replay_score_fed(&fx, doc_def, &format!("parser beam {}", doc_def.text));
    }
}

#[test]
fn beam_score_fed_replay_density_collapse() {
    let fx: BeamFixture = load_json("parser_beam_density.json");
    assert_eq!(fx.kind, "parser");
    assert_eq!(fx.density, 0.5);
    for doc_def in &fx.docs {
        replay_score_fed(&fx, doc_def, &format!("density beam {}", doc_def.text));
    }
}

// -- (d) NER beam ---------------------------------------------------------------

#[test]
fn beam_score_fed_replay_ner() {
    let fx: BeamFixture = load_json("ner_beam.json");
    assert_eq!(fx.kind, "ner");
    assert_eq!(fx.width, 4);
    for doc_def in &fx.docs {
        replay_score_fed(&fx, doc_def, &format!("ner beam {}", doc_def.text));
    }
}

// -- (b) tokvecs-driven runs ------------------------------------------------------

#[test]
fn beam_from_tokvecs_parser() {
    let fx: BeamFixture = load_json("parser_beam.json");
    for doc_def in &fx.docs {
        run_from_tokvecs(&fx, doc_def, &format!("parser tokvecs {}", doc_def.text));
    }
}

#[test]
fn beam_from_tokvecs_ner() {
    let fx: BeamFixture = load_json("ner_beam.json");
    for doc_def in &fx.docs {
        run_from_tokvecs(&fx, doc_def, &format!("ner tokvecs {}", doc_def.text));
    }
}

// -- public API end-to-end (what the pipeline crate will call) ---------------------

#[test]
fn parse_beam_public_api() {
    let fx: BeamFixture = load_json("parser_beam_density.json");
    let (_system, step) = build_fixture(&fx);
    let mut parser = TransitionParser::new(ArcEager::from_table(
        step.system.root_label_hash,
        fx.system
            .classes
            .iter()
            .map(|c| (arc_kind(&c.move_code), c.label_hash, false))
            .collect(),
    ));

    let doc_def = &fx.docs[1]; // horse raced past the barn fell: beam != greedy
    let mut model = common::build_model(&step.statics);
    model.precompute(&tokvecs_matrix(doc_def)).unwrap();
    parser.model = Some(model);

    let words: Vec<&str> = doc_def.words.iter().map(|s| s.as_str()).collect();

    // parse_beam (model-scored): exact annotations.
    let mut doc = doc_from(&words, &doc_def.spaces);
    parser
        .parse_beam(&mut doc, fx.width, fx.density, 0.0)
        .unwrap();
    assert_final(&doc, &doc_def.final_, "parse_beam api");

    // parse_beam_with_scores with exact dumped rows: exact beam score.
    let mut doc2 = doc_from(&words, &doc_def.spaces);
    let rounds = &doc_def.rounds;
    let mut round_i = 0usize;
    let score = parser
        .parse_beam_with_scores(&mut doc2, fx.width, fx.density, 0.0, |live| {
            let round = &rounds[round_i];
            assert_eq!(live.len(), round.scores.len());
            let n_cols = round.scores[0].len();
            let scores = Array2::from_shape_vec(
                (round.scores.len(), n_cols),
                round.scores.iter().flatten().copied().collect(),
            )
            .unwrap();
            round_i += 1;
            Ok(scores)
        })
        .unwrap();
    assert_eq!(round_i, rounds.len());
    assert_eq!(score, doc_def.final_.beam_score, "api beam score");
    assert_final(&doc2, &doc_def.final_, "parse_beam_with_scores api");

    // recognize_beam (model-scored) on the first NER fixture doc.
    let nfx: BeamFixture = load_json("ner_beam.json");
    let (_nsys, nstep) = build_fixture(&nfx);
    let mut ner = EntityRecognizer::new(BiluMooreNer::from_table(
        nfx.system
            .classes
            .iter()
            .map(|c| (ner_kind(&c.move_code), c.label_hash, false))
            .collect(),
    ));
    let ndoc = &nfx.docs[0];
    let mut nmodel = common::build_model(&nstep.statics);
    nmodel.precompute(&tokvecs_matrix(ndoc)).unwrap();
    ner.model = Some(nmodel);
    let nwords: Vec<&str> = ndoc.words.iter().map(|s| s.as_str()).collect();
    let mut ndoc_mut = doc_from(&nwords, &ndoc.spaces);
    ner.recognize_beam(&mut ndoc_mut, nfx.width, nfx.density, 0.0)
        .unwrap();
    assert_final(&ndoc_mut, &ndoc.final_, "recognize_beam api");
}
