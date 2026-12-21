//! Differential test: replay Bilu-Moore NER traces captured from the real
//! spaCy v3.8.21 `BiluoPushDown` (en_core_web_sm moves table, incl. the
//! `U-` / `O` unlabelled rows), plus `initialize_actions` class-order parity.

mod common;

use common::{assert_snap, case_doc, load_json, presets_from_case, TraceFixture};
use spacy_syntax::{
    BiluMooreNer, State, TransitionSystem, BEGIN, IN, LAST, MISSING, NER_MOVE_NAMES, OUT, UNIT,
};

fn kind_from_code(code: &str) -> u32 {
    match code {
        "M" => MISSING,
        "B" => BEGIN,
        "I" => IN,
        "L" => LAST,
        "U" => UNIT,
        "O" => OUT,
        other => panic!("unknown NER move code {other:?}"),
    }
}

fn build_system(fx: &TraceFixture) -> BiluMooreNer {
    let rows: Vec<(u32, u64, bool)> = fx
        .system
        .classes
        .iter()
        .map(|c| (kind_from_code(&c.move_code), c.label_hash, false))
        .collect();
    BiluMooreNer::from_table(rows)
}

#[test]
fn initialize_actions_reproduces_pretrained_class_order() {
    let fx: TraceFixture = load_json("ner_traces.json");
    let mut by_action: Vec<std::collections::HashMap<String, i64>> =
        vec![std::collections::HashMap::new(); 6];
    for (k, v) in &fx.system.labels {
        let idx: usize = k.parse().expect("action key");
        by_action[idx] = v.clone();
    }
    let mut sys = BiluMooreNer::new();
    let interner = fx.system.interner();
    sys.initialize_actions(&interner, &by_action);
    assert_eq!(sys.transitions().len(), fx.system.n_moves);
    for (row, expect) in sys.transitions().iter().zip(&fx.system.classes) {
        assert_eq!(row.clas, expect.clas);
        assert_eq!(kind_from_code(&expect.move_code), row.kind, "row {}", row.clas);
        assert_eq!(row.label, expect.label_hash, "row {}", row.clas);
    }
    // The unlabelled rows: 'U-' (UNIT, label 0) and 'O' (OUT, label 0).
    let last2 = &fx.system.classes[fx.system.n_moves - 2..];
    assert_eq!(last2[0].name, "U-");
    assert_eq!(last2[1].name, "O");
}

#[test]
fn replay_traces() {
    let fx: TraceFixture = load_json("ner_traces.json");
    let system = build_system(&fx);
    assert_eq!(system.n_moves(), fx.system.n_moves);

    for case in &fx.cases {
        let mut st = State::new(
            case.n_tokens,
            presets_from_case(case.n_tokens, &case.sent_presets),
            0,
        );
        for step in &case.steps {
            let spec = format!("case {} step {}", case.name, step.step);
            let valid: Vec<usize> = system
                .set_valid(&st)
                .iter()
                .enumerate()
                .filter(|(_, v)| **v >= 1)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(valid, step.valid, "{spec}: valid moves");
            assert_snap(&spec, &st, &step.before);
            assert!(system.is_valid_clas(step.clas, &st), "{spec}: forced move must be valid");
            system.apply_clas(step.clas, &mut st);
        }
        assert!(st.is_final(), "case {}: not final after replay", case.name);
        assert_snap(
            &format!("case {} final state", case.name),
            &st,
            &case.final_.state,
        );

        // Entity write-back: ents + per-token IOB / ent_type arrays.
        let n = case.n_tokens;
        let mut doc = case_doc(case);
        system.set_annotations(&st, &mut doc).unwrap();
        let ents: Vec<(usize, usize, u64)> = doc
            .ents()
            .iter()
            .map(|e| (e.start, e.end, e.label))
            .collect();
        let expected: Vec<(usize, usize, u64)> = case
            .final_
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
        assert_eq!(ents, expected, "case {}: ents", case.name);

        let iob: Vec<u8> = (0..n).map(|i| doc.ent_iob(i)).collect();
        let types: Vec<u64> = (0..n).map(|i| doc.ent_type(i)).collect();
        assert_eq!(iob, case.final_.ent_iob, "case {}: ent_iob", case.name);
        assert_eq!(
            types, case.final_.ent_type_hashes,
            "case {}: ent_type",
            case.name
        );
    }
}

/// MISSING is a pseudo-transition: always invalid, never in the table.
#[test]
fn missing_move_semantics() {
    let fx: TraceFixture = load_json("ner_traces.json");
    let system = build_system(&fx);
    let st = State::new(3, presets_from_case(3, &None), 0);
    let missing = spacy_syntax::Transition {
        clas: usize::MAX,
        kind: MISSING,
        label: 0,
        is_subtok: false,
    };
    assert!(!system.is_valid(&missing, &st));
    assert_eq!(NER_MOVE_NAMES[MISSING as usize], "M");
}

/// The pipe-level seam (`EntityRecognizer::recognize_with_scores`) must
/// produce the same ents as the Python `Parser.greedy_parse` +
/// `BiluoPushDown.set_annotations` for a forced move sequence.
#[test]
fn recognize_with_scores_seam() {
    let fx: TraceFixture = load_json("ner_traces.json");
    let system = build_system(&fx);
    let case = fx.cases.iter().find(|c| c.name == "adjacent_ents").unwrap();

    let mut seq = case.steps.iter().map(|s| s.clas).collect::<Vec<_>>();
    let mut doc = case_doc(case);
    let ner = spacy_syntax::EntityRecognizer::new(system);
    ner.recognize_with_scores(&mut doc, |_live| {
        let clas = seq.remove(0);
        let mut scores = ndarray::Array2::<f32>::zeros((1, 74));
        scores[[0, clas]] = 1.0;
        Ok(scores)
    })
    .unwrap();
    let ents: Vec<(usize, usize, u64)> = doc.ents().iter().map(|e| (e.start, e.end, e.label)).collect();
    let want: Vec<(usize, usize, u64)> = case
        .final_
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
    assert_eq!(ents, want, "seam: ents");
}
