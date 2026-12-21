//! Differential test: the full greedy loop (state feature tables +
//! ParserStepModel scoring + argmax over valid moves + final annotations)
//! against the real en_core_web_sm parser and NER, spaCy v3.8.21.
//!
//! Fixtures (parser_step_scores.json / ner_step_scores.json) dump the raw
//! PrecomputableAffine weights, tokvecs, the per-round feature-token-id
//! matrices and score matrices produced by the real `ParserStepModel`, and
//! the final Doc annotations. The Rust side rebuilds the model from the
//! weights, recomputes the feature table, and replays every round.

mod common;

use common::{doc_from, load_json, presets_from_case, DocDef, Round, Statics, SystemDef};
use serde::Deserialize;
use spacy_syntax::{
    arg_max_if_valid, ArcEager, BiluMooreNer, ParserModel, State, TransitionSystem, BEGIN, BREAK,
    IN, LAST, LEFT, MISSING, OUT, REDUCE, RIGHT, SHIFT, UNIT,
};

#[derive(Deserialize)]
struct StepFixture {
    #[serde(default)]
    system: Option<SystemDef>,
    #[serde(default)]
    docs: Vec<DocDef>,
    statics: Statics,
    rounds: Vec<Round>,
    finals: Vec<FinalDef>,
}

#[derive(Deserialize)]
struct FinalDef {
    #[serde(default)]
    heads: Vec<usize>,
    #[serde(default)]
    dep_hashes: Vec<u64>,
    /// [start, end, label_str] (or [start, end, label_str, label_hash]).
    #[serde(default)]
    ents: Vec<Vec<serde_json::Value>>,
}

/// Shared round replay: returns the finished state.
fn replay(fx: &StepFixture, model: &ParserModel, system: &dyn TransitionSystem) -> State {
    let s = &fx.statics;
    let n = fx.docs[0].words.len();
    let mut states = vec![State::new(n, presets_from_case(n, &None), 0)];
    for (ri, round) in fx.rounds.iter().enumerate() {
        let live_idx: Vec<usize> = (0..states.len())
            .filter(|&i| !states[i].is_final())
            .collect();
        assert_eq!(live_idx.len(), round.n_states, "round {ri}: live states");
        let refs: Vec<&State> = live_idx.iter().map(|&i| &states[i]).collect();
        // Feature-token ids per state must match the Python side exactly.
        for (i, st) in refs.iter().enumerate() {
            assert_eq!(
                st.context_tokens(s.n_f),
                round.ids[i],
                "round {ri} state {i}: context token ids"
            );
        }
        let scores = model.predict_scores(&refs).unwrap();
        for i in 0..refs.len() {
            common::assert_approx(
                &format!("round {ri} state {i} scores"),
                scores.row(i).to_vec().as_slice(),
                &round.scores[i],
                2e-3,
            );
        }
        // Validate + argmax + apply (c_transition_batch), then filter finals
        // (_parseC).
        for (i, &si) in live_idx.iter().enumerate() {
            let valid = system.set_valid(&states[si]);
            let row: Vec<f32> = scores.row(i).to_vec();
            let guess = arg_max_if_valid(&row, &valid);
            assert_eq!(guess as i64, round.guesses[i], "round {ri} state {i}: guess");
            if guess == -1 {
                states[si].force_final();
            } else {
                system.apply_clas(guess as usize, &mut states[si]);
            }
        }
    }
    assert!(
        states.iter().all(|st| st.is_final()),
        "states not final after replaying all rounds"
    );
    states.remove(0)
}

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

fn build_arc_system(sys: &SystemDef) -> ArcEager {
    ArcEager::from_table(
        sys.root_label_hash,
        sys.classes
            .iter()
            .map(|c| (arc_kind(&c.move_code), c.label_hash, false))
            .collect(),
    )
}

fn build_ner_system(sys: &SystemDef) -> BiluMooreNer {
    BiluMooreNer::from_table(
        sys.classes
            .iter()
            .map(|c| (ner_kind(&c.move_code), c.label_hash, false))
            .collect(),
    )
}

/// Build model + swap in the exact dumped feature table, verifying first
/// that our own `precompute` reproduces it within tolerance.
fn prepared_model(s: &Statics) -> ParserModel {
    let mut model = common::build_model(s);
    let tokvecs = common::tokvecs_matrix(s);
    model.precompute(&tokvecs).unwrap();
    {
        let cached = model.cached.as_ref().unwrap();
        let want = common::flatten_cached(&s.cached_check);
        common::assert_approx(
            "precompute(cached)",
            cached.as_slice().unwrap(),
            want.as_slice().unwrap(),
            2e-4,
        );
    }
    // Swap in the exact dumped table so BLAS ulp noise cannot influence the
    // round replay.
    model.cached = Some(
        common::flatten_cached(&s.cached_check)
            .into_shape_with_order((s.cached_check.len(), s.n_f, s.n_o * s.n_p))
            .unwrap(),
    );
    model
}

#[test]
fn parser_greedy_rounds_match_real_model() {
    let fx: StepFixture = load_json("parser_step_scores.json");
    let system = build_arc_system(fx.system.as_ref().expect("parser system def"));
    let model = prepared_model(&fx.statics);
    let final_st = replay(&fx, &model, &system);

    let words: Vec<&str> = fx.docs[0].words.iter().map(|s| s.as_str()).collect();
    let mut doc = doc_from(&words, &fx.docs[0].spaces);
    system.set_annotations(&final_st, &mut doc).unwrap();
    assert_eq!(doc.heads, fx.finals[0].heads, "parser: final heads");
    assert_eq!(doc.deps, fx.finals[0].dep_hashes, "parser: final deps");
}

#[test]
fn ner_greedy_rounds_match_real_model() {
    let fx: StepFixture = load_json("ner_step_scores.json");
    let system = build_ner_system(fx.system.as_ref().expect("ner system def"));
    let model = prepared_model(&fx.statics);
    let final_st = replay(&fx, &model, &system);

    let words: Vec<&str> = fx.docs[0].words.iter().map(|s| s.as_str()).collect();
    let mut doc = doc_from(&words, &fx.docs[0].spaces);
    system.set_annotations(&final_st, &mut doc).unwrap();
    let ents: Vec<(usize, usize, u64)> = doc
        .ents()
        .iter()
        .map(|e| (e.start, e.end, e.label))
        .collect();
    // Ent entries are [start, end, label_str] (step fixture) or
    // [start, end, label_str, label_hash] (trace fixture).
    let label_hashes: std::collections::HashMap<String, u64> = fx
        .system
        .as_ref()
        .map(|sys| {
            sys.classes
                .iter()
                .filter(|c| !c.label_str.is_empty())
                .map(|c| (c.label_str.clone(), c.label_hash))
                .collect()
        })
        .unwrap_or_default();
    let want: Vec<(usize, usize, u64)> = fx.finals[0]
        .ents
        .iter()
        .map(|e| {
            let label_hash = if e.len() >= 4 {
                e[3].as_u64().unwrap()
            } else {
                let s = e[2].as_str().unwrap();
                *label_hashes.get(s).unwrap_or_else(|| panic!("no hash for ent label {s:?}"))
            };
            (
                e[0].as_u64().unwrap() as usize,
                e[1].as_u64().unwrap() as usize,
                label_hash,
            )
        })
        .collect();
    assert_eq!(ents, want, "ner: final ents");
}
