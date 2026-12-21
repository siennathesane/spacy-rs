//! Differential tests for the components owned by spacy-pipeline:
//! - AttributeRuler: pattern matching + application replayed against the
//!   Python ground truth (attribute_ruler_replay.json, produced by running
//!   the real en_core_web_sm attribute_ruler over constructed docs)
//! - Lemmatizer: rule-mode candidate lists vs the Python replay fixture
//! - Morph canonicalization vs vocab.morphology.add canonical strings
//! - End-to-end doc-level tests, probe-gated on the spacy-strings hash port
//!   (they run automatically once hash_string lands)

use spacy_pipeline::attributeruler::{AttributeRuler, SetAttr, TokenAttrs};
use spacy_pipeline::lemmatizer::rule_lemmatize_candidates_at;
use spacy_pipeline::lookups::LemmaTables;
use spacy_pipeline::morph::{canonicalize_morph, render_morph};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn patterns_ruler() -> AttributeRuler {
    let data = std::fs::read(fixture("attribute_ruler_patterns.msgpack")).unwrap();
    AttributeRuler::from_bytes("attribute_ruler", &data).unwrap()
}

fn python_json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name)).unwrap()).unwrap()
}

// ------------------------------------------------------------ morph parity

#[test]
fn morph_canonicalization_matches_python() {
    // morph_canonical.json: raw attrs value -> vocab.morphology.add canonical
    let canon = python_json("morph_canonical.json");
    let raw: Vec<(String, String)> = canon
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    assert_eq!(raw.len(), 77, "canonical morph mappings");
    for (src, want) in &raw {
        let got = canonicalize_morph(src).unwrap();
        assert_eq!(&got, want, "canonicalization of {src:?}");
        // rendering: "_" is "" (MorphAnalysis.to_json)
        if want == "_" {
            assert_eq!(render_morph(&got), "");
        } else {
            assert_eq!(render_morph(&got), *want);
        }
    }
}

// --------------------------------------------------- attribute ruler replay

/// Per-token output state, mirroring doc token attributes as strings.
#[derive(Clone, Default)]
struct TokenState {
    tag: Option<String>,
    pos: Option<String>,
    lemma: Option<String>,
    morph: Option<String>,
    dep: Option<String>,
}

impl TokenState {
    fn tag_(&self) -> &str {
        self.tag.as_deref().unwrap_or("")
    }
    fn pos_(&self) -> &str {
        self.pos.as_deref().unwrap_or("")
    }
    fn lemma_(&self) -> &str {
        self.lemma.as_deref().unwrap_or("")
    }
    fn morph_(&self) -> String {
        match &self.morph {
            Some(m) => render_morph(m),
            None => String::new(),
        }
    }
    fn dep_(&self) -> &str {
        self.dep.as_deref().unwrap_or("")
    }
}

/// Apply the ruler's matches to string states exactly like
/// AttributeRuler::apply + set_annotations (sorted matches, last wins).
fn apply_matches_to_states(
    ruler: &AttributeRuler,
    matches: &[(usize, usize, usize)],
    states: &mut [TokenState],
) {
    for (rule_idx, start, end) in matches {
        let rule = &ruler.rules[*rule_idx];
        let span_len = end - start;
        let pos_in_span = if rule.index >= 0 {
            rule.index as usize
        } else {
            (span_len as i64 + rule.index) as usize
        };
        assert!(pos_in_span < span_len, "index out of span");
        let i = start + pos_in_span;
        for (attr, value) in &rule.attrs {
            match attr {
                SetAttr::Pos => states[i].pos = Some(value.clone()),
                SetAttr::Tag => states[i].tag = Some(value.clone()),
                SetAttr::Lemma => states[i].lemma = Some(value.clone()),
                SetAttr::Dep => states[i].dep = Some(value.clone()),
                SetAttr::Morph => {
                    let canonical = canonicalize_morph(value).unwrap();
                    states[i].morph = Some(canonical);
                }
            }
        }
    }
}

#[test]
fn attribute_ruler_replay_matches_python() {
    let ruler = patterns_ruler();
    let replay = python_json("attribute_ruler_replay.json");
    let cases = replay.as_array().unwrap();
    assert!(cases.len() >= 10);
    for (case_no, case) in cases.iter().enumerate() {
        let words: Vec<String> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap().to_string())
            .collect();
        let spaces: Vec<bool> = case["spaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_bool().unwrap())
            .collect();
        let tags: Vec<Option<String>> = case["tags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let s = t.as_str().unwrap();
                if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                }
            })
            .collect();
        let deps: Vec<Option<String>> = match case.get("deps") {
            Some(serde_json::Value::Null) | None => words.iter().map(|_| None).collect(),
            Some(arr) => arr
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    let s = d.as_str().unwrap();
                    if s.is_empty() {
                        None
                    } else {
                        Some(s.to_string())
                    }
                })
                .collect(),
        };
        assert_eq!(words.len(), spaces.len());
        assert_eq!(words.len(), tags.len());

        // Pre-state token views (only tags/deps/orth/lower/is_space set,
        // like a freshly tagged doc before the attribute ruler runs)
        let lowers: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
        // IS_SPACE = token text is all whitespace (not the trailing-space
        // flag, which is what the fixture `spaces` array records)
        let is_space: Vec<bool> = words.iter().map(|w| w.trim().is_empty()).collect();
        let views: Vec<TokenAttrs<'_>> = (0..words.len())
            .map(|i| TokenAttrs {
                tag: tags[i].as_deref(),
                lower: Some(lowers[i].as_str()),
                dep: deps[i].as_deref(),
                pos: None,
                lemma: None,
                orth: Some(words[i].as_str()),
                is_space: is_space[i],
            })
            .collect();
        let matches = ruler.find_matches(&views);

        let mut states: Vec<TokenState> = (0..words.len())
            .map(|i| TokenState {
                tag: tags[i].clone(),
                pos: None,
                lemma: None,
                morph: None,
                dep: deps[i].clone(),
            })
            .collect();
        apply_matches_to_states(&ruler, &matches, &mut states);

        // compare against the Python "after" dump
        let after = case["after"].as_array().unwrap();
        assert_eq!(after.len(), words.len(), "case {case_no}");
        for (i, want) in after.iter().enumerate() {
            assert_eq!(
                states[i].tag_(),
                want["tag_"].as_str().unwrap(),
                "case {case_no} ({}) token {i} tag",
                case["note"].as_str().unwrap_or("?")
            );
            assert_eq!(
                states[i].pos_(),
                want["pos_"].as_str().unwrap(),
                "case {case_no} ({}) token {i} pos",
                case["note"].as_str().unwrap_or("?")
            );
            assert_eq!(
                states[i].lemma_(),
                want["lemma_"].as_str().unwrap(),
                "case {case_no} ({}) token {i} lemma",
                case["note"].as_str().unwrap_or("?")
            );
            assert_eq!(
                states[i].morph_(),
                want["morph_"].as_str().unwrap(),
                "case {case_no} ({}) token {i} morph",
                case["note"].as_str().unwrap_or("?")
            );
            assert_eq!(
                states[i].dep_(),
                want["dep_"].as_str().unwrap(),
                "case {case_no} ({}) token {i} dep",
                case["note"].as_str().unwrap_or("?")
            );
        }
    }
}

/// Matcher mechanics with synthetic token views: alternates, IN/NOT_IN/
/// REGEX operators, 2-token sequences, negative index, sort order
/// (earlier rules applied before later ones).
#[test]
fn attribute_ruler_matcher_mechanics() {
    // tokens: ["gon", "na"] with tag VB, dep ""
    let views = vec![
        TokenAttrs {
            tag: Some("VB"),
            lower: Some("gon"),
            dep: Some("ROOT"),
            pos: None,
            lemma: None,
            orth: Some("gon"),
            is_space: false,
        },
        TokenAttrs {
            tag: Some("RB"),
            lower: Some("na"),
            dep: Some("advmod"),
            pos: None,
            lemma: None,
            orth: Some("na"),
            is_space: false,
        },
    ];
    let ruler = patterns_ruler();
    let matches = ruler.find_matches(&views);
    // the real package has a 2-token rule LOWER gon + LOWER na -> LEMMA go
    // at token 0, and -> LEMMA to at token 1; both must fire
    let mut hit_go = false;
    let mut hit_to = false;
    let mut states: Vec<TokenState> = vec![TokenState::default(), TokenState::default()];
    for (rule_idx, start, end) in &matches {
        let rule = &ruler.rules[*rule_idx];
        if rule.alternatives.len() == 1
            && rule.alternatives[0].len() == 2
            && *start == 0
            && *end == 2
        {
            let (attr, value) = &rule.attrs[0];
            if *attr == SetAttr::Lemma {
                if value == "go" && rule.index == 0 {
                    hit_go = true;
                    states[0].lemma = Some("go".into());
                }
                if value == "to" && rule.index == 1 {
                    hit_to = true;
                    states[1].lemma = Some("to".into());
                }
            }
        }
    }
    assert!(hit_go, "gon+na -> lemma go (index 0) did not fire; matches: {matches:?}");
    assert!(hit_to, "gon+na -> lemma to (index 1) did not fire");
    assert_eq!(states[0].lemma_(), "go");
    assert_eq!(states[1].lemma_(), "to");

    // REGEX: ai + n't -> lemma be (needs {"TAG": IN, "LOWER": "ai"} and
    // {"LOWER": REGEX "^n'?t$"})
    let views = vec![
        TokenAttrs {
            tag: Some("VBP"),
            lower: Some("ai"),
            dep: Some(""),
            pos: None,
            lemma: None,
            orth: Some("ai"),
            is_space: false,
        },
        TokenAttrs {
            tag: Some("RB"),
            lower: Some("n't"),
            dep: Some(""),
            pos: None,
            lemma: None,
            orth: Some("n't"),
            is_space: false,
        },
    ];
    let matches = ruler.find_matches(&views);
    let be = matches.iter().any(|(rule_idx, s, e)| {
        let rule = &ruler.rules[*rule_idx];
        *s == 0
            && *e == 2
            && rule.attrs.len() == 1
            && rule.attrs[0].0 == SetAttr::Lemma
            && rule.attrs[0].1 == "be"
    });
    assert!(be, "ai + n't -> lemma be rule did not fire");

    // IS_SPACE + NOT_IN on a whitespace token with dep set: dep -> "dep"
    let ws = vec![TokenAttrs {
        tag: Some("_SP"),
        lower: Some("  "),
        dep: Some("dep"),
        pos: None,
        lemma: None,
        orth: Some("  "),
        is_space: true,
    }];
    let matches = ruler.find_matches(&ws);
    // the space-token rules use IS_SPACE true; the NOT_IN [""] rule requires
    // dep != "" which holds here
    assert!(
        matches
            .iter()
            .any(|(rule_idx, _, _)| ruler.rules[*rule_idx]
                .attrs
                .iter()
                .any(|(a, v)| *a == SetAttr::Dep && v == "dep")),
        "space token with dep should get DEP=dep"
    );
}

// ------------------------------------------------------- lemmatizer replay

fn lemma_tables() -> (LemmaTables, serde_json::Value) {
    let data = std::fs::read(fixture("lemmatizer_lookups.bin")).unwrap();
    let tables = LemmaTables::from_bytes(&data).unwrap();
    let hashes = python_json("string_hashes.json");
    (tables, hashes)
}

#[test]
fn lemmatizer_rule_candidates_match_python() {
    let (tables, hashes) = lemma_tables();
    let pos_hash = |pos: &str| -> Option<u64> {
        hashes[pos].as_u64().or_else(|| hashes[pos].as_i64().map(|v| v as u64))
    };
    let replay = python_json("lemmatizer_replay.json");
    let cases = replay.as_array().unwrap();
    assert!(cases.len() >= 6);
    for case in cases {
        let words: Vec<String> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap().to_string())
            .collect();
        let poss: Vec<String> = case["pos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_string())
            .collect();
        let candidates: Vec<Vec<String>> = case["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|cs| {
                cs.as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c.as_str().unwrap().to_string())
                    .collect()
            })
            .collect();
        let chosen: Vec<String> = case["chosen"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap().to_string())
            .collect();
        let morphs: Vec<String> = match case.get("morph") {
            Some(serde_json::Value::Array(xs)) => xs
                .iter()
                .map(|m| m.as_str().unwrap_or("").to_string())
                .collect(),
            _ => words.iter().map(|_| String::new()).collect(),
        };
        for i in 0..words.len() {
            let univ_pos = poss[i].to_lowercase();
            let hash = pos_hash(&univ_pos)
                .unwrap_or_else(|| panic!("no hash for pos {univ_pos} in fixture"));
            let got = rule_lemmatize_candidates_at(
                &words[i],
                &univ_pos,
                hash,
                &morphs[i],
                &tables,
            );
            assert_eq!(
                got, candidates[i],
                "candidates for {:?} ({}), note {}",
                words[i],
                univ_pos,
                case["note"].as_str().unwrap_or("?")
            );
            assert_eq!(&got[0], &chosen[i], "chosen lemma for {:?}", words[i]);
        }
    }
}

#[test]
fn lemmatizer_edge_cases_match_python_semantics() {
    let (tables, hashes) = lemma_tables();
    let noun = hashes["noun"].as_u64().unwrap();
    let propn = hashes["propn"].as_u64().unwrap();
    let num = hashes["num"].as_u64().unwrap();
    let space = hashes["space"].as_u64().unwrap();
    // POS without tables keeps propn case, lowercases others
    assert_eq!(
        rule_lemmatize_candidates_at("New", "propn", propn, "", &tables),
        vec!["New"]
    );
    assert_eq!(
        rule_lemmatize_candidates_at("3.5", "num", num, "", &tables),
        vec!["3.5"]
    );
    assert_eq!(
        rule_lemmatize_candidates_at("  ", "space", space, "", &tables),
        vec!["  "]
    );
    // oov fallback -> original form
    assert_eq!(
        rule_lemmatize_candidates_at("zzzq", "noun", noun, "", &tables),
        vec!["zzzq"]
    );
    // empty string pos -> lowercase
    assert_eq!(
        rule_lemmatize_candidates_at("Hello", "", 0, "", &tables),
        vec!["hello"]
    );
    // EnglishLemmatizer.is_base_form: uninflected paradigms lower EARLY
    // (before rules/exc), regardless of table hits
    let adj = hashes["adj"].as_u64().unwrap();
    assert_eq!(
        rule_lemmatize_candidates_at("Second", "adj", adj, "Degree=Pos", &tables),
        vec!["second"]
    );
    assert_eq!(
        rule_lemmatize_candidates_at("Russian", "adj", adj, "Degree=Pos", &tables),
        vec!["russian"]
    );
    let noun_hash = noun;
    assert_eq!(
        rule_lemmatize_candidates_at("U.S.A.", "noun", noun_hash, "Number=Sing", &tables),
        vec!["u.s.a."]
    );
    // Number present on a noun: NOT a base form -> rules path (no match ->
    // original casing preserved as [orig])
    assert_eq!(
        rule_lemmatize_candidates_at("Forests", "noun", noun_hash, "Number=Plur", &tables),
        vec!["forest"]
    );
    // exceptions path with morph set (Degree=Cmp is not a base form):
    // exc forms prepend in loop order (last insert(0) wins) and rule hits
    // are appended after — Python candidates for this exact input
    assert_eq!(
        rule_lemmatize_candidates_at("better", "adj", adj, "Degree=Cmp", &tables),
        vec!["well", "good"]
    );
    // curly quotes: punct rules table turns '‘' into "'" (non-alpha form);
    // "punct" resolves via the symbol table (id 445), not a plain hash
    let punct = hashes["punct"].as_u64().expect("punct hash missing");
    assert_eq!(
        rule_lemmatize_candidates_at("\u{2018}", "punct", punct, "", &tables),
        vec!["'"]
    );
}

// --------------------------------- probe-gated end-to-end (needs the hash)

fn hash_port_available() -> bool {
    static CACHED: AtomicBool = AtomicBool::new(true);
    // cheap probe each call; catch_unwind around the todo panic
    let ok = std::panic::catch_unwind(|| spacy_strings::hash_string(b"probe")).is_ok();
    let _ = &CACHED;
    CACHED.store(ok, Ordering::Relaxed);
    ok
}

/// Full doc-level replay of the attribute ruler through the real Doc type
/// (hashing + string store + lexemes). Runs once spacy-strings lands.
#[test]
fn attribute_ruler_end_to_end_on_docs() {
    if !hash_port_available() {
        eprintln!("skipping: spacy_strings::hash_string is not ported yet");
        return;
    }
    use spacy_core::{Doc, UNSET};
    use spacy_pipeline::Pipe;

    let ruler = patterns_ruler();
    let replay = python_json("attribute_ruler_replay.json");
    for case in replay.as_array().unwrap() {
        let words: Vec<&str> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        let spaces: Vec<bool> = case["spaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_bool().unwrap())
            .collect();
        let vocab = spacy_core::Vocab::new();
        let mut doc = Doc::from_words_spaces(&vocab, &words, &spaces);
        // set tags + deps from the fixture
        for (i, t) in case["tags"].as_array().unwrap().iter().enumerate() {
            let tag = t.as_str().unwrap();
            if !tag.is_empty() {
                doc.tags[i] = doc.vocab.strings.add(tag);
            }
        }
        if let Some(deps) = case.get("deps") {
            if let Some(deps) = deps.as_array() {
                for (i, d) in deps.iter().enumerate() {
                    let dep = d.as_str().unwrap();
                    if !dep.is_empty() {
                        doc.deps[i] = doc.vocab.strings.add(dep);
                    }
                }
            }
        }
        ruler.process(&mut doc).expect("attribute ruler process");
        let after = case["after"].as_array().unwrap();
        for (i, want) in after.iter().enumerate() {
            assert_eq!(doc.token(i).tag_(), want["tag_"].as_str().unwrap());
            assert_eq!(doc.token(i).pos_(), want["pos_"].as_str().unwrap());
            assert_eq!(doc.token(i).lemma_(), want["lemma_"].as_str().unwrap());
            assert_eq!(doc.token(i).morph_(), want["morph_"].as_str().unwrap());
            assert_eq!(doc.token(i).dep_(), want["dep_"].as_str().unwrap());
        }
        let _ = UNSET;
    }
}

/// Full lemmatizer component replay through the real Doc type.
#[test]
fn lemmatizer_end_to_end_on_docs() {
    if !hash_port_available() {
        eprintln!("skipping: spacy_strings::hash_string is not ported yet");
        return;
    }
    use spacy_core::Doc;
    use spacy_pipeline::lemmatizer::{Lemmatizer, LemmaMode};
    use spacy_pipeline::Pipe;

    let data = std::fs::read(fixture("lemmatizer_lookups.bin")).unwrap();
    let tables = LemmaTables::from_bytes(&data).unwrap();
    let lem = Lemmatizer::new("lemmatizer", LemmaMode::Rule, false, tables);
    let replay = python_json("lemmatizer_replay.json");
    for case in replay.as_array().unwrap() {
        let words: Vec<&str> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        let spaces: Vec<bool> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, _)| i + 1 < words.len())
            .collect();
        let vocab = spacy_core::Vocab::new();
        let mut doc = Doc::from_words_spaces(&vocab, &words, &spaces);
        for (i, p) in case["pos"].as_array().unwrap().iter().enumerate() {
            doc.pos[i] = doc.vocab.strings.add(p.as_str().unwrap());
        }
        if let Some(morphs) = case.get("morph") {
            for (i, m) in morphs.as_array().unwrap().iter().enumerate() {
                let morph = m.as_str().unwrap();
                if !morph.is_empty() {
                    doc.morphs[i] = doc.vocab.strings.add(morph);
                }
            }
        }
        lem.process(&mut doc).expect("lemmatizer process");
        let chosen: Vec<String> = case["chosen"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap().to_string())
            .collect();
        for (i, want) in chosen.iter().enumerate() {
            assert_eq!(doc.token(i).lemma_(), want, "lemma for {:?}", words[i]);
        }
    }
}

/// Package-level test gated on SPACY_MODEL_DIR: config parse + layout scan
/// through Language's own entry points (stops before sibling-constructed
/// components are exercised by running scan + config independently).
#[test]
fn config_from_real_model_dir_when_env_set() {
    let Some(model_dir) = std::env::var_os("SPACY_MODEL_DIR") else {
        eprintln!("skipping: set SPACY_MODEL_DIR to run");
        return;
    };
    let dir = PathBuf::from(model_dir);
    let layout = spacy_pipeline::package::scan_layout(&dir).unwrap();
    use spacy_pipeline::Config;
    let cfg = Config::from_disk(layout.config_cfg.as_ref().unwrap()).unwrap();
    assert_eq!(
        cfg.get_strings("nlp", "pipeline").unwrap(),
        vec!["tok2vec", "tagger", "parser", "senter", "attribute_ruler", "lemmatizer", "ner"]
    );
    // the same parse must equal the fixture copy byte-for-byte (structural)
    let fixture_cfg = Config::from_str(&std::fs::read_to_string(fixture("config.cfg")).unwrap()).unwrap();
    assert_eq!(
        cfg.to_resolved_value().unwrap(),
        fixture_cfg.to_resolved_value().unwrap()
    );
}


