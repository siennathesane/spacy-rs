//! Differential replay tests for the EntityLinker port against
//! Python-trained toy EL packages (scratch/el/dump_el_pkg.py, spaCy
//! 3.8.21):
//! - full-pipeline kb_id annotation parity (entity_ruler ents -> senter
//!   sentences -> entity_linker token.ent_kb_id, incl. NIL writes),
//! - component predict parity: per-entity kb_id + branch path + candidates
//!   (stored order, priors) + prior probs + cosine sims + combined scores +
//!   row-0 context encoding within tolerance,
//! - the three predict branches: labels_discard, empty candidates
//!   (unknown alias), single-candidate shortcut, threshold NIL,
//! - doc.ents kb_id flow (Ent.kb_id = start token's ent_kb_id).
//!
//! Model coverage: el_pkg (incl_prior, incl_context, n_sents=0,
//! threshold=None), el_np_pkg (incl_prior=false, n_sents=1 — window quirk:
//! every entity scores against the FIRST entity's encoding in its window),
//! el_thresh_pkg (incl_context=false — prior-only scores, threshold 0.55 →
//! NIL below it).

use spacy_pipeline::entity_linker::{EntityLinker, NIL};
use spacy_pipeline::{Component, Language, Pipe};

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

fn el_component<'a>(lang: &'a Language) -> &'a EntityLinker {
    for comp in &lang.pipeline {
        if let Component::EntityLinker(e) = comp {
            return e;
        }
    }
    panic!("no EntityLinker component in pipeline");
}

fn f32_close(a: f32, b: f64, tol: f64) -> bool {
    (a as f64 - b).abs() <= tol
}

/// Run every pipeline component except the entity linker (the doc arrives
/// with ents + sentence boundaries, the exact state predict consumes).
fn run_upstream(lang: &Language, doc: &mut spacy_core::Doc) {
    for comp in &lang.pipeline {
        if let Component::EntityLinker(_) = comp {
            continue;
        }
        comp.process(doc).unwrap();
    }
}

fn replay(pkg: &str, expected_file: &str) {
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/{pkg}")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{expected_file}")).unwrap())
            .unwrap();

    // pipe + cfg parity
    let comp = el_component(&lang);
    let cfg = &expected["cfg"];
    let want_discard: Vec<String> = cfg["labels_discard"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(comp.labels_discard, want_discard);
    assert_eq!(comp.n_sents, cfg["n_sents"].as_u64().unwrap() as usize);
    assert_eq!(comp.incl_prior, cfg["incl_prior"].as_bool().unwrap());
    assert_eq!(comp.incl_context, cfg["incl_context"].as_bool().unwrap());
    assert_eq!(comp.overwrite, cfg["overwrite"].as_bool().unwrap());
    assert_eq!(
        comp.candidates_batch_size,
        cfg["candidates_batch_size"].as_u64().unwrap() as usize
    );
    assert_eq!(
        comp.threshold,
        cfg["threshold"].as_f64(),
        "threshold parity"
    );
    // KB loaded from the package dir (kb_source copy inside the package)
    assert_eq!(
        comp.kb.entity_vector_length(),
        cfg["entity_vector_length"].as_u64().unwrap() as usize
    );
    assert_eq!(
        comp.kb.get_size_entities(),
        expected["kb"]["entities"].as_object().unwrap().len()
    );
    assert_eq!(
        comp.kb.get_size_aliases(),
        expected["kb"]["aliases"].as_object().unwrap().len()
    );

    let mut paths_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (i, doc_entry) in expected["docs"].as_array().unwrap().iter().enumerate() {
        let text = doc_entry["text"].as_str().unwrap();
        let n_tokens = doc_entry["n_tokens"].as_u64().unwrap() as usize;

        // 1. full pipeline: token ent_kb_id parity (entity_linker
        //    set_annotations over the ruler/senter annotations)
        let piped = lang.pipe(text).unwrap();
        assert_eq!(piped.len(), n_tokens, "tokenization mismatch doc {i}");
        let got_kb_ids: Vec<&str> = (0..piped.len())
            .map(|t| piped.token(t).ent_kb_id_())
            .collect();
        let want_kb_ids: Vec<&str> = doc_entry["token_ent_kb_id"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(
            got_kb_ids, want_kb_ids,
            "token ent_kb_id mismatch doc {i} ({text:?})"
        );

        // doc.ents parity incl. the kb_id flow (Ent.kb_id = start token)
        let piped_ents = piped.ents();
        let want_ents = doc_entry["ents"].as_array().unwrap();
        assert_eq!(piped_ents.len(), want_ents.len(), "ents count doc {i}");
        for (ent, want) in piped_ents.iter().zip(want_ents) {
            assert_eq!(ent.start, want["start"].as_u64().unwrap() as usize);
            assert_eq!(ent.end, want["end"].as_u64().unwrap() as usize);
            assert_eq!(
                piped.vocab.strings.get(ent.label).unwrap_or(""),
                want["label"].as_str().unwrap()
            );
            assert_eq!(
                piped.vocab.strings.get(ent.kb_id).unwrap_or(""),
                want["kb_id"].as_str().unwrap(),
                "doc.ents kb_id mismatch doc {i}"
            );
        }

        // 2. component-level replay: predict intermediates on the same state
        let mut doc = lang.tokenizer.tokenize(text);
        run_upstream(&lang, &mut doc);
        let details = comp.predict_detail(&doc).unwrap();
        for (d, want) in details.iter().zip(want_ents) {
            assert_eq!(
                d.kb_id, want["kb_id"],
                "predict kb_id mismatch doc {i} ent {:?}",
                want["text"]
            );
            paths_seen.insert(d.path.to_string());
            assert_eq!(d.path, want["path"].as_str().unwrap(), "predict path doc {i}");

            // candidates in stored order: entity ids + priors
            let want_cands = want["candidates"].as_array().unwrap();
            assert_eq!(d.candidates.len(), want_cands.len(), "candidate count");
            for (c, wc) in d.candidates.iter().zip(want_cands) {
                assert_eq!(c.entity_string, wc["entity_"].as_str().unwrap());
                assert!(
                    f32_close(c.prior_prob, wc["prior_prob"].as_f64().unwrap(), 1e-6),
                    "prior mismatch {} vs {}",
                    c.prior_prob,
                    wc["prior_prob"]
                );
            }

            // context window + sentence encoding (row 0) + sims + scores
            match want["window"].as_array() {
                Some(w) => {
                    let window = d.window.expect("window missing");
                    assert_eq!(window.0, w[0].as_u64().unwrap() as usize);
                    assert_eq!(window.1, w[1].as_u64().unwrap() as usize);
                    let want_enc = want["sentence_encoding"].as_array().unwrap();
                    let enc = d.sentence_encoding.as_ref().expect("encoding missing");
                    assert_eq!(enc.len(), want_enc.len());
                    for (a, b) in enc.iter().zip(want_enc) {
                        assert!(
                            f32_close(*a, b.as_f64().unwrap(), 2e-4),
                            "sentence encoding mismatch: {a} vs {}",
                            b
                        );
                    }
                }
                None => {
                    assert!(d.window.is_none() && d.sentence_encoding.is_none());
                }
            }
            if let Some(want_sims) = want["sims"].as_array() {
                let sims = d.sims.as_ref().expect("sims missing");
                for (a, b) in sims.iter().zip(want_sims) {
                    assert!(
                        f32_close(*a, b.as_f64().unwrap(), 1e-4),
                        "sims mismatch: {a} vs {}",
                        b
                    );
                }
            } else {
                assert!(d.sims.is_none(), "unexpected sims");
            }
            if let Some(want_scores) = want["scores"].as_array() {
                let scores = d.scores.as_ref().expect("scores missing");
                for (a, b) in scores.iter().zip(want_scores) {
                    assert!(
                        f32_close(*a, b.as_f64().unwrap(), 1e-4),
                        "scores mismatch: {a} vs {}",
                        b
                    );
                }
            } else {
                assert!(d.scores.is_none(), "unexpected scores");
            }
        }
    }
    // branch coverage the fixture guarantees; the single-candidate shortcut
    // only fires when threshold is None (Python's `len(candidates) == 1 and
    // self.threshold is None`)
    assert!(paths_seen.contains("scored"));
    assert!(paths_seen.contains("discard"));
    assert!(paths_seen.contains("no_candidates"));
    assert_eq!(
        paths_seen.contains("single_candidate_shortcut"),
        comp.threshold.is_none(),
        "shortcut expected iff threshold is None"
    );
}

#[test]
fn replays_el_pkg_defaults() {
    replay("el_pkg", "el_expected.json");
}

#[test]
fn replays_el_np_pkg_no_prior_windowing() {
    replay("el_np_pkg", "el_np_expected.json");
}

#[test]
fn replays_el_thresh_pkg_prior_only_threshold() {
    replay("el_thresh_pkg", "el_thresh_expected.json");
}

#[test]
fn nil_paths_and_threshold_cutoff() {
    // the thresh package scores "Apple" at prior max 0.5 < 0.55 -> NIL via
    // the threshold; "Zzzzz" has no candidates -> NIL; "Orange" has a
    // discarded label -> NIL
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/el_thresh_pkg")).unwrap();
    let comp = el_component(&lang);
    let mut doc = lang
        .tokenizer
        .tokenize("Apple hires people. Zzzzz is unknown. Orange juice costs money.");
    run_upstream(&lang, &mut doc);
    let details = comp.predict_detail(&doc).unwrap();
    let ents = doc.ents();
    let rows: Vec<(String, String, &'static str)> = details
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let ent = &ents[i];
            let text: String = (ent.start..ent.end)
                .map(|t| doc.token(t).text_with_ws())
                .collect();
            (text.trim_end().to_string(), d.kb_id.clone(), d.path)
        })
        .collect();
    assert_eq!(rows.len(), 3); // Apple, Zzzzz, Orange
    assert_eq!(rows[0].0, "Apple");
    assert_eq!(rows[0].1, NIL, "below threshold must NIL");
    assert_eq!(rows[0].2, "scored");
    assert_eq!(rows[1].0, "Zzzzz");
    assert_eq!(rows[1].1, NIL);
    assert_eq!(rows[1].2, "no_candidates");
    assert_eq!(rows[2].0, "Orange");
    assert_eq!(rows[2].1, NIL);
    assert_eq!(rows[2].2, "discard");
}

#[test]
fn predict_without_sentences_errors_like_e030() {
    // entity_linker requires doc.sents (the factory declares the
    // dependency); predict on a doc without boundaries errors
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/el_pkg")).unwrap();
    let comp = el_component(&lang);
    let mut doc = lang.tokenizer.tokenize("Boeing builds jets.");
    // no senter -> no sentence boundaries; fake an ent via set_ents
    doc.set_ents(&[(0, 1, doc.vocab.strings.add("ORG"))]);
    assert!(comp.predict_detail(&doc).is_err());
}
