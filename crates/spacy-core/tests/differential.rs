//! Differential tests for spacy-core against spaCy 3.8.21 / en_core_web_sm
//! 3.8.0 fixtures (see scratch/core/gen_fixtures.py):
//! - Python `str` predicate semantics (case predicates, isalpha/isdigit/...)
//! - Lexeme derivation (flags/lower/norm/shape/prefix/suffix/lang) for 275
//!   model-vocab + tricky-unicode words
//! - Morphology canonical UFEATS ordering + tag_map.json application
//! - Doc construction from words/spaces: text, idx, ent IOB, heads, sents,
//!   spans

use std::sync::Arc;

use serde_json::Value;
use spacy_core::py_unicode;
use spacy_core::{Doc, DocAttr, Morphology, TagMap, Vocab};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn fixture(name: &str) -> Value {
    let bytes = std::fs::read(format!("{FIX}/{name}")).expect("fixture file");
    serde_json::from_slice(&bytes).expect("fixture json")
}

/// A Vocab wired up like `nlp.vocab` of en_core_web_sm 3.8.0: lang "en",
/// the model's lexeme_norm lookups table and English stop words.
fn model_vocab() -> Arc<Vocab> {
    let mut vocab = Vocab::default();
    vocab.lang = "en".to_string();
    let stops = fixture("stop_words.json");
    vocab.stop_words = stops
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let norm_bytes = std::fs::read(format!("{FIX}/lexeme_norm.json")).unwrap();
    vocab.lookups.load_json("lexeme_norm", &norm_bytes).unwrap();
    Arc::new(vocab)
}

#[test]
fn char_predicates_match_python() {
    let data = fixture("str_preds.json");
    let chars = data["chars"].as_array().unwrap();
    assert!(chars.len() >= 120);
    for c in chars {
        let cp = c["cp"].as_u64().unwrap() as u32;
        let ch = char::from_u32(cp).unwrap_or_else(|| panic!("bad codepoint {cp}"));
        assert_eq!(py_unicode::py_is_alpha(ch), c["isalpha"].as_bool().unwrap(), "isalpha {cp:#x}");
        assert_eq!(py_unicode::py_is_digit(ch), c["isdigit"].as_bool().unwrap(), "isdigit {cp:#x}");
        assert_eq!(py_unicode::py_is_space(ch), c["isspace"].as_bool().unwrap(), "isspace {cp:#x}");
        assert_eq!(py_unicode::py_is_punct(ch), c["ispunct"].as_bool().unwrap(), "ispunct {cp:#x}");
        assert_eq!(
            py_unicode::py_is_currency(ch),
            c["iscurrency"].as_bool().unwrap(),
            "iscurrency {cp:#x}"
        );
        assert_eq!(py_unicode::py_char_is_lower(ch), c["islower"].as_bool().unwrap(), "islower {cp:#x}");
        assert_eq!(py_unicode::py_char_is_upper(ch), c["isupper"].as_bool().unwrap(), "isupper {cp:#x}");
    }
}

#[test]
fn string_predicates_match_python() {
    let data = fixture("str_preds.json");
    for s in data["strings"].as_array().unwrap() {
        let text = s["string"].as_str().unwrap();
        assert_eq!(
            py_unicode::py_is_lower_str(text),
            s["islower"].as_bool().unwrap(),
            "islower {text:?}"
        );
        assert_eq!(
            py_unicode::py_is_upper_str(text),
            s["isupper"].as_bool().unwrap(),
            "isupper {text:?}"
        );
        assert_eq!(
            py_unicode::py_is_title_str(text),
            s["istitle"].as_bool().unwrap(),
            "istitle {text:?}"
        );
        assert_eq!(
            py_unicode::py_is_alpha_str(text),
            s["isalpha"].as_bool().unwrap(),
            "isalpha {text:?}"
        );
        assert_eq!(
            py_unicode::py_is_digit_str(text),
            s["isdigit"].as_bool().unwrap(),
            "isdigit {text:?}"
        );
        assert_eq!(
            py_unicode::py_is_space_str(text),
            s["isspace"].as_bool().unwrap(),
            "isspace {text:?}"
        );
    }
}

#[test]
fn lexeme_derivation_matches_model() {
    let vocab = model_vocab();
    let cases = fixture("lexemes.json");
    let cases = cases.as_array().unwrap();
    assert!(cases.len() >= 200, "need 200+ words, got {}", cases.len());
    for case in cases {
        let s = case["string"].as_str().unwrap();
        let lx = vocab.get(s);
        assert_eq!(lx.orth, case["orth"].as_u64().unwrap(), "orth {s:?}");
        assert_eq!(lx.lower, case["lower"].as_u64().unwrap(), "lower {s:?}");
        assert_eq!(lx.norm, case["norm"].as_u64().unwrap(), "norm {s:?}");
        assert_eq!(lx.shape, case["shape"].as_u64().unwrap(), "shape {s:?}");
        assert_eq!(lx.prefix, case["prefix"].as_u64().unwrap(), "prefix {s:?}");
        assert_eq!(lx.suffix, case["suffix"].as_u64().unwrap(), "suffix {s:?}");
        assert_eq!(lx.lang, case["lang"].as_u64().unwrap(), "lang {s:?}");
        assert_eq!(lx.length as u64, case["length"].as_u64().unwrap(), "length {s:?}");
        assert_eq!(lx.cluster, case["cluster"].as_u64().unwrap(), "cluster {s:?}");
        assert_eq!(lx.rank, case["rank"].as_u64().unwrap(), "rank {s:?}");
        let flags = case["flags"].as_object().unwrap();
        let got = &lx.flags;
        for (name, expected) in flags {
            let actual = match name.as_str() {
                "is_alpha" => got.is_alpha,
                "is_ascii" => got.is_ascii,
                "is_digit" => got.is_digit,
                "is_lower" => got.is_lower,
                "is_punct" => got.is_punct,
                "is_space" => got.is_space,
                "is_title" => got.is_title,
                "is_upper" => got.is_upper,
                "like_url" => got.like_url,
                "like_num" => got.like_num,
                "like_email" => got.like_email,
                "is_stop" => got.is_stop,
                "is_bracket" => got.is_bracket,
                "is_quote" => got.is_quote,
                "is_left_punct" => got.is_left_punct,
                "is_right_punct" => got.is_right_punct,
                "is_currency" => got.is_currency,
                other => panic!("unknown flag {other}"),
            };
            assert_eq!(actual, expected.as_bool().unwrap(), "flag {name} for {s:?}");
        }
        // rendered strings
        assert_eq!(
            vocab.strings.get(lx.lower).unwrap_or(""),
            case["lower_"].as_str().unwrap(),
            "lower_ {s:?}"
        );
        assert_eq!(
            vocab.strings.get(lx.norm).unwrap_or(""),
            case["norm_"].as_str().unwrap(),
            "norm_ {s:?}"
        );
        assert_eq!(
            vocab.strings.get(lx.shape).unwrap_or(""),
            case["shape_"].as_str().unwrap(),
            "shape_ {s:?}"
        );
        assert_eq!(
            vocab.strings.get(lx.prefix).unwrap_or(""),
            case["prefix_"].as_str().unwrap(),
            "prefix_ {s:?}"
        );
        assert_eq!(
            vocab.strings.get(lx.suffix).unwrap_or(""),
            case["suffix_"].as_str().unwrap(),
            "suffix_ {s:?}"
        );
        assert_eq!(
            vocab.strings.get(lx.lang).unwrap_or(""),
            case["lang_"].as_str().unwrap(),
            "lang_ {s:?}"
        );
    }
}

#[test]
fn morphology_canonicalization_matches_model() {
    let strings = spacy_strings::StringStore::new();
    let morph = Morphology::default();
    let data = fixture("morph_cases.json");
    for case in data["cases"].as_array().unwrap() {
        let input = case["input"].as_str().unwrap();
        let key = morph.add(&strings, input);
        assert_eq!(key, case["key"].as_u64().unwrap(), "add({input:?})");
        assert_eq!(
            Morphology::normalize_features(input),
            case["canonical"].as_str().unwrap(),
            "normalize({input:?})"
        );
        assert_eq!(morph.get(key, &strings), case["canonical"].as_str().unwrap());
    }
    for group in data["equal_groups"].as_array().unwrap() {
        let keys: Vec<u64> = group
            .as_array()
            .unwrap()
            .iter()
            .map(|v| morph.add(&strings, v.as_str().unwrap()))
            .collect();
        assert!(keys.windows(2).all(|w| w[0] == w[1]), "group {keys:?}");
    }
}

#[test]
fn tag_map_matches_model_attribute_ruler() {
    let vocab = model_vocab();
    let data = fixture("tag_map.json");
    let morph = &vocab.morphology;
    let tag_map = TagMap::from_json(
        serde_json::to_vec(&data).unwrap().as_slice(),
        &vocab.strings,
        morph,
    )
    .unwrap();
    let obj = data.as_object().unwrap();
    assert_eq!(tag_map.entries.len(), obj.len());
    for (tag, attrs) in obj {
        let tag_hash = vocab.strings.add(tag);
        let (pos, morph_key) = tag_map.entries[&tag_hash];
        let expected_pos = spacy_core::pos_id(&attrs["POS"].as_str().unwrap().to_uppercase())
            .unwrap_or_else(|| panic!("bad POS {}", attrs["POS"]));
        assert_eq!(pos, expected_pos, "POS for tag {tag}");
        let expected_morph = morph.add(&vocab.strings, attrs["Morph"].as_str().unwrap_or(""));
        assert_eq!(morph_key, expected_morph, "morph for tag {tag}");
        // morph_ rendering: empty morph → ""
        let rendered = if attrs["Morph"].as_str().unwrap_or("").is_empty() {
            String::new()
        } else {
            attrs["Morph"].as_str().unwrap().to_string()
        };
        assert_eq!(
            spacy_core::morphology::render_morph(morph_key, &vocab.strings, morph),
            rendered,
            "render morph for tag {tag}"
        );
    }
}

// ---------------------------------------------------------------------------
// Doc differential tests
// ---------------------------------------------------------------------------

fn opt_bool(v: &Value) -> Option<bool> {
    if v.is_null() {
        None
    } else {
        Some(v.as_bool().unwrap())
    }
}

#[test]
fn docs_from_words_spaces_match_python() {
    let vocab = model_vocab();
    let cases = fixture("docs.json");
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let words: Vec<&str> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let spaces: Vec<bool> = case["spaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let mut doc = Doc::from_words_spaces(&vocab, &words, &spaces);

        // annotations (same wiring as the generator)
        if let Some(tags) = case.get("tags").and_then(Value::as_array) {
            for (i, t) in tags.iter().enumerate() {
                doc.tags[i] = vocab.strings.add(t.as_str().unwrap());
            }
        }
        if let Some(pos) = case.get("pos").and_then(Value::as_array) {
            for (i, p) in pos.iter().enumerate() {
                doc.pos[i] = vocab.strings.add(p.as_str().unwrap());
            }
        }
        if let Some(lemmas) = case.get("lemmas").and_then(Value::as_array) {
            for (i, l) in lemmas.iter().enumerate() {
                doc.lemmas[i] = vocab.strings.add(l.as_str().unwrap());
            }
        }
        if let Some(morphs) = case.get("morphs").and_then(Value::as_array) {
            for (i, m) in morphs.iter().enumerate() {
                doc.morphs[i] = vocab.morphology.add(&vocab.strings, m.as_str().unwrap());
            }
        }
        if let Some(heads) = case.get("heads").and_then(Value::as_array) {
            let deps: Vec<spacy_strings::HashT> = case["deps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    let s = d.as_str().unwrap();
                    if s.is_empty() {
                        0
                    } else {
                        vocab.strings.add(s)
                    }
                })
                .collect();
            let heads: Vec<usize> = heads.iter().map(|h| h.as_u64().unwrap() as usize).collect();
            doc.set_heads_deps(&heads, &deps).expect("set heads/deps");
        }
        // ents: NER (start, end, label) input shape
        if !case["ents"].as_array().unwrap().is_empty() {
            let ents: Vec<(usize, usize, spacy_strings::HashT)> = case["ents"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e[0].as_u64().unwrap() as usize,
                        e[1].as_u64().unwrap() as usize,
                        vocab.strings.add(e[2].as_str().unwrap()),
                    )
                })
                .collect();
            doc.set_ents(&ents);
        }

        // text
        assert_eq!(doc.text(), case["text"].as_str().unwrap(), "{name}: text");
        // tokens
        for (i, t) in case["tokens"].as_array().unwrap().iter().enumerate() {
            let tok = doc.token(i);
            assert_eq!(tok.idx(), t["idx"].as_u64().unwrap() as usize, "{name} tok {i} idx");
            assert_eq!(tok.text(), t["text"].as_str().unwrap(), "{name} tok {i} text");
            assert_eq!(
                tok.text_with_ws(),
                t["text_with_ws"].as_str().unwrap(),
                "{name} tok {i} text_with_ws"
            );
            assert_eq!(
                tok.whitespace_(),
                t["whitespace_"].as_str().unwrap(),
                "{name} tok {i} whitespace_"
            );
            assert_eq!(tok.is_sent_start(), opt_bool(&t["is_sent_start"]), "{name} tok {i} is_sent_start");
            assert_eq!(tok.is_sent_end(), opt_bool(&t["is_sent_end"]), "{name} tok {i} is_sent_end");
            assert_eq!(tok.ent_iob(), t["ent_iob"].as_u64().unwrap() as u8, "{name} tok {i} ent_iob");
            assert_eq!(tok.ent_iob_(), t["ent_iob_"].as_str().unwrap(), "{name} tok {i} ent_iob_");
            assert_eq!(tok.ent_type_(), t["ent_type_"].as_str().unwrap(), "{name} tok {i} ent_type_");
            assert_eq!(tok.head_index(), t["head"].as_u64().unwrap() as usize, "{name} tok {i} head");
            assert_eq!(tok.is_title(), t["is_title"].as_bool().unwrap(), "{name} tok {i} is_title");
            assert_eq!(tok.like_num(), t["like_num"].as_bool().unwrap(), "{name} tok {i} like_num");
            assert_eq!(tok.is_punct(), t["is_punct"].as_bool().unwrap(), "{name} tok {i} is_punct");
            assert_eq!(tok.is_stop(), t["is_stop"].as_bool().unwrap(), "{name} tok {i} is_stop");
            assert_eq!(tok.lower_(), t["lower_"].as_str().unwrap(), "{name} tok {i} lower_");
            assert_eq!(tok.norm_(), t["norm_"].as_str().unwrap(), "{name} tok {i} norm_");
            assert_eq!(tok.shape_(), t["shape_"].as_str().unwrap(), "{name} tok {i} shape_");
        }
        // ents
        let ents_out: Vec<(usize, usize, String)> = doc
            .ents()
            .iter()
            .map(|e| {
                (
                    e.start,
                    e.end,
                    vocab.strings.get(e.label).unwrap_or("").to_string(),
                )
            })
            .collect();
        let expected_ents: Vec<(usize, usize, String)> = case["ents_out"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e[0].as_u64().unwrap() as usize,
                    e[1].as_u64().unwrap() as usize,
                    e[2].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(ents_out, expected_ents, "{name}: ents");
        // sents
        let expected_sents: Option<Vec<(usize, usize)>> = case["sents"].as_array().map(|arr| {
            arr.iter()
                .map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize))
                .collect()
        });
        match expected_sents {
            Some(expected) => assert_eq!(doc.sents().unwrap(), expected, "{name}: sents"),
            None => {} // generator recorded None when sents would error; accessors covered via is_sent_start
        }
        // spans
        for (si, sp) in case["spans"].as_array().unwrap().iter().enumerate() {
            let start = sp[0].as_u64().unwrap() as usize;
            let end = sp[1].as_u64().unwrap() as usize;
            let span = doc.span(start, end);
            assert_eq!(span.text(), sp[2].as_str().unwrap(), "{name} span {si} text");
            assert_eq!(span.start_char(), sp[3].as_u64().unwrap() as usize, "{name} span {si} start_char");
            assert_eq!(span.end_char(), sp[4].as_u64().unwrap() as usize, "{name} span {si} end_char");
        }
        // annotated accessors where present
        if case["tags"].is_array() {
            for (i, tag) in case["tags"].as_array().unwrap().iter().enumerate() {
                assert_eq!(doc.token(i).tag_(), tag.as_str().unwrap(), "{name} tag {i}");
            }
            for (i, pos) in case["pos"].as_array().unwrap().iter().enumerate() {
                assert_eq!(doc.token(i).pos_(), pos.as_str().unwrap(), "{name} pos {i}");
            }
            for (i, lemma) in case["lemmas"].as_array().unwrap().iter().enumerate() {
                assert_eq!(doc.token(i).lemma_(), lemma.as_str().unwrap(), "{name} lemma {i}");
            }
            for (i, m) in case["morphs"].as_array().unwrap().iter().enumerate() {
                let expected = if m.as_str().unwrap().is_empty() {
                    String::new()
                } else {
                    m.as_str().unwrap().to_string()
                };
                assert_eq!(doc.token(i).morph_(), expected, "{name} morph {i}");
            }
        }
        // UNSET semantics sanity per doc.pyx: unset renders "" and has_annotation
        // for SENT_START checks tokens 1.. (so a 3-token doc with no annotation
        // is *not* sentenced and doc.sents raises E030)
        if name == "basic" {
            assert_eq!(doc.token(0).tag_(), "");
            assert_eq!(doc.token(0).pos_(), "");
            assert_eq!(doc.token(0).lemma_(), "");
            assert_eq!(doc.token(0).dep_(), "");
            assert_eq!(doc.token(0).morph_(), "");
            assert!(!doc.has_annotation(DocAttr::SentStart, false));
            assert!(!doc.has_annotation(DocAttr::Tag, false));
            assert!(doc.sents().is_err(), "E030 expected for unset sents");
        }
        if name == "empty" {
            // empty docs are always annotated; sents() yields no spans
            assert!(doc.has_annotation(DocAttr::SentStart, false));
            assert_eq!(doc.sents().unwrap(), vec![]);
        }
    }
}

#[test]
fn empty_word_panics_like_e031() {
    let vocab = model_vocab();
    let result = std::panic::catch_unwind(|| {
        Doc::from_words_spaces(&vocab, &["a", ""], &[false, false]);
    });
    assert!(result.is_err(), "empty word must raise like E031");
}
