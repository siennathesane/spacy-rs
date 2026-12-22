//! Differential tests for the core-2 track: Doc.to_bytes/from_bytes,
//! DocBin (.spacy), noun_chunks, extension attributes — against spaCy
//! 3.8.21 / en_core_web_sm 3.8.0 fixtures (scratch/core2/gen_fixtures.py).
//!
//! Directions covered:
//! 1. Python `doc.to_bytes()` -> Rust `Doc::from_bytes` -> every accessor
//!    identical to the fixture ground truth (doc_bytes/case_*.doc.bin +
//!    index.json). Rust `to_bytes` payloads are written to
//!    scratch/core2/out/ and verified in Python (verify_rust_bytes.py):
//!    rebuild + field compare + array-payload byte compare.
//! 2. Python `.spacy` -> Rust `DocBin::from_disk` -> docs match ground
//!    truth; Rust `DocBin::to_bytes` -> verified in Python.
//! 3. noun_chunks (en) exact (start, end, label) + E029/E894 paths.
//! 4. Extension registry semantics per extensions.json (the Python trace
//!    proves the semantics; these tests exercise the Rust registry).
//! 5. user_hooks consult points (doc.pyx sents/similarity/has_vector/
//!    vector/vector_norm).

use std::sync::Arc;

use serde_json::Value;
use spacy_core::extensions::{self, ExtType, ExtValue, Extension, UserKey};
use spacy_core::syntax_iterators::wire_noun_chunks;
use spacy_core::{Doc, DocAttr, DocBin, HashT, Hooks, SimRef, Vocab};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const OUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scratch/core2/out");

fn fixture(path: &str) -> Value {
    let bytes = std::fs::read(format!("{FIX}/{path}")).expect("fixture file");
    serde_json::from_slice(&bytes).expect("fixture json")
}

/// A Vocab wired up like `nlp.vocab` of en_core_web_sm 3.8.0: lang "en",
/// the model's lexeme_norm lookups table, stop words, and the en noun
/// chunk iterator (defaults.syntax_iterators wiring).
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
    wire_noun_chunks(&mut vocab);
    Arc::new(vocab)
}

fn plain_vocab(lang: &str) -> Arc<Vocab> {
    let mut vocab = Vocab::default();
    vocab.lang = lang.to_string();
    Arc::new(vocab)
}

fn write_out(name: &str, bytes: &[u8]) {
    std::fs::create_dir_all(OUT_DIR).expect("create out dir");
    std::fs::write(format!("{OUT_DIR}/{name}"), bytes).expect("write out");
}

fn strings_of(vocab: &Vocab, h: HashT) -> String {
    vocab.strings.get(h).unwrap_or("").to_string()
}

/// Assert every accessor of `doc` equals the fixture meta.
fn check_doc(doc: &Doc, meta: &Value, label: &str) {
    let vocab = &doc.vocab;
    assert_eq!(doc.text(), meta["text"].as_str().unwrap(), "{label}: text");
    let tokens = meta["tokens"].as_array().unwrap();
    assert_eq!(doc.len(), tokens.len(), "{label}: token count");
    for (i, t) in tokens.iter().enumerate() {
        let tok = doc.token(i);
        assert_eq!(tok.text(), t["text"].as_str().unwrap(), "{label} tok {i} text");
        assert_eq!(tok.idx(), t["idx"].as_u64().unwrap() as usize, "{label} tok {i} idx");
        assert_eq!(tok.tag_(), t["tag"].as_str().unwrap(), "{label} tok {i} tag");
        assert_eq!(tok.pos_(), t["pos"].as_str().unwrap(), "{label} tok {i} pos");
        assert_eq!(tok.lemma_(), t["lemma"].as_str().unwrap(), "{label} tok {i} lemma");
        assert_eq!(tok.morph_(), t["morph"].as_str().unwrap(), "{label} tok {i} morph");
        assert_eq!(tok.dep_(), t["dep"].as_str().unwrap(), "{label} tok {i} dep");
        assert_eq!(
            tok.head_index(),
            t["head"].as_u64().unwrap() as usize,
            "{label} tok {i} head"
        );
        assert_eq!(
            doc.left_edge(i),
            t["left_edge"].as_u64().unwrap() as usize,
            "{label} tok {i} left_edge"
        );
        assert_eq!(
            doc.right_edge(i),
            t["right_edge"].as_u64().unwrap() as usize,
            "{label} tok {i} right_edge"
        );
        assert_eq!(tok.ent_iob_(), t["ent_iob"].as_str().unwrap(), "{label} tok {i} ent_iob");
        assert_eq!(tok.ent_type_(), t["ent_type"].as_str().unwrap(), "{label} tok {i} ent_type");
        assert_eq!(tok.ent_kb_id_(), t["ent_kb_id"].as_str().unwrap(), "{label} tok {i} ent_kb_id");
        assert_eq!(tok.norm_(), t["norm"].as_str().unwrap(), "{label} tok {i} norm");
        let expected_sss = match &t["is_sent_start"] {
            Value::Null => None,
            Value::Bool(b) => Some(*b),
            other => panic!("{label} tok {i}: is_sent_start not tri-state: {other}"),
        };
        assert_eq!(tok.is_sent_start(), expected_sss, "{label} tok {i} is_sent_start");
        assert_eq!(
            tok.whitespace_(),
            t["whitespace"].as_str().unwrap(),
            "{label} tok {i} whitespace"
        );
    }
    // ents
    let ents: Vec<(usize, usize, String)> = doc
        .ents()
        .iter()
        .map(|e| (e.start, e.end, strings_of(vocab, e.label)))
        .collect();
    let expected_ents: Vec<(usize, usize, String)> = meta["ents"]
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
    assert_eq!(ents, expected_ents, "{label}: ents");
    // sents (None -> E030 error expected)
    match &meta["sents"] {
        Value::Null => assert!(doc.sents().is_err(), "{label}: sents should error"),
        arr => {
            let expected: Vec<(usize, usize)> = arr
                .as_array()
                .unwrap()
                .iter()
                .map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize))
                .collect();
            assert_eq!(doc.sents().unwrap(), expected, "{label}: sents");
        }
    }
    // noun_chunks (None -> error expected)
    match &meta["noun_chunks"] {
        Value::Null => {
            assert!(doc.noun_chunks().is_err(), "{label}: noun_chunks should error");
        }
        other => {
            let expected: Vec<(usize, usize, String)> = other
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c[0].as_u64().unwrap() as usize,
                        c[1].as_u64().unwrap() as usize,
                        c[2].as_str().unwrap().to_string(),
                    )
                })
                .collect();
            let got: Vec<(usize, usize, String)> = doc
                .noun_chunks()
                .unwrap()
                .into_iter()
                .map(|(s, e, l)| (s, e, strings_of(vocab, l)))
                .collect();
            assert_eq!(got, expected, "{label}: noun_chunks");
        }
    }
    // cats
    let expected_cats = meta["cats"].as_object().unwrap();
    assert_eq!(doc.cats.len(), expected_cats.len(), "{label}: cats size");
    for (k, v) in expected_cats {
        let got = doc.cats.get(k).unwrap_or_else(|| panic!("{label}: cat {k} missing"));
        assert!(
            (got - v.as_f64().unwrap()).abs() < 1e-6,
            "{label}: cat {k} = {got}, expected {}",
            v.as_f64().unwrap()
        );
    }
    // span groups
    let expected_spans = meta["spans"].as_object().unwrap();
    assert_eq!(doc.spans.len(), expected_spans.len(), "{label}: span group count");
    for (key, group) in expected_spans {
        let sg = doc
            .span_group(key)
            .unwrap_or_else(|| panic!("{label}: span group {key} missing"));
        let spans = group.as_array().unwrap();
        assert_eq!(sg.len(), spans.len(), "{label}: group {key} length");
        for (j, sp) in spans.iter().enumerate() {
            let s = sg.get(j as isize).unwrap();
            assert_eq!(s.start, sp[0].as_u64().unwrap() as usize, "{label} {key}[{j}] start");
            assert_eq!(s.end, sp[1].as_u64().unwrap() as usize, "{label} {key}[{j}] end");
            assert_eq!(strings_of(vocab, s.label), sp[2].as_str().unwrap(), "{label} {key}[{j}] label");
            assert_eq!(s.start_char, sp[3].as_u64().unwrap() as usize, "{label} {key}[{j}] start_char");
            assert_eq!(s.end_char, sp[4].as_u64().unwrap() as usize, "{label} {key}[{j}] end_char");
        }
    }
}

fn attrs_of(meta: &Value) -> Vec<HashT> {
    meta["attrs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as HashT)
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Python doc.to_bytes -> Rust from_bytes (all accessors), plus Rust
//    to_bytes for the reverse direction.
// ---------------------------------------------------------------------------

#[test]
fn doc_from_python_bytes_and_back() {
    let index = fixture("doc_bytes/index.json");
    assert_eq!(index["spacy"].as_str().unwrap(), "3.8.21");
    assert_eq!(index["model"].as_str().unwrap(), "en_core_web_sm-3.8.0");
    let vocab = model_vocab();
    for case in index["cases"].as_array().unwrap() {
        let i = case["case"].as_u64().unwrap();
        let name = if i >= 100 {
            format!("case_{i}.doc.bin")
        } else {
            format!("case_{i:02}.doc.bin")
        };
        let bytes = std::fs::read(format!("{FIX}/doc_bytes/{name}")).expect("doc bytes");
        let label = format!("case {i}");

        // direction 1: Python bytes -> Rust doc
        let doc =
            Doc::from_bytes(&vocab, &bytes).unwrap_or_else(|e| panic!("{label}: from_bytes failed: {e}"));
        check_doc(&doc, case, &label);

        // direction 2 (part 1): Rust doc -> bytes, written for the Python
        // verifier (scratch/core2/verify_rust_bytes.py)
        let rust_bytes = doc.to_bytes().unwrap_or_else(|e| panic!("{label}: to_bytes failed: {e}"));
        write_out(&name, &rust_bytes);

        // the Rust payload must decode back to the identical doc
        let doc2 = Doc::from_bytes(&vocab, &rust_bytes).unwrap();
        check_doc(&doc2, case, &format!("{label} rust-roundtrip"));

        // the core payload fields must be byte-identical to Python's (the
        // msgpack "strings" list is a Python set — set-order semantics; the
        // exact set comparison happens below and in Python)
        let py = spacy_core::msgpack::decode(&bytes).unwrap();
        let ru = spacy_core::msgpack::decode(&rust_bytes).unwrap();
        for key in [
            "text",
            "array_head",
            "array_body",
            "cats",
            "spans",
            "has_unknown_spaces",
        ] {
            assert_eq!(
                py.map_get_str(key),
                ru.map_get_str(key),
                "{label}: payload key '{key}' differs"
            );
        }
        let py_strings: Vec<&str> = py
            .map_get_str("strings")
            .and_then(|v| v.as_array())
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        let ru_strings: Vec<&str> = ru
            .map_get_str("strings")
            .and_then(|v| v.as_array())
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        let mut a = py_strings.to_vec();
        a.sort();
        let mut b = ru_strings.to_vec();
        b.sort();
        assert_eq!(a, b, "{label}: strings set differs");
        assert_eq!(
            py.map_get_str("user_data_keys").is_some(),
            ru.map_get_str("user_data_keys").is_some(),
            "{label}: user_data presence differs"
        );
    }
}

#[test]
fn unparsed_docs_byte_parity() {
    // rebuild the unparsed fixture docs from words/spaces: their payloads
    // must match Python's field-for-field INCLUDING the (empty) tensor,
    // sentiment, has_unknown_spaces
    let index = fixture("doc_bytes/index.json");
    let vocab = model_vocab();
    for case in index["cases"].as_array().unwrap() {
        if case["mode"].as_str() != Some("unparsed") {
            continue;
        }
        let i = case["case"].as_u64().unwrap();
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
        let doc = Doc::from_words_spaces(&vocab, &words, &spaces);
        check_doc(&doc, case, &format!("unparsed {i}"));
        let name = format!("case_{i}.doc.bin");
        let py_bytes = std::fs::read(format!("{FIX}/doc_bytes/{name}")).unwrap();
        let rust_bytes = doc.to_bytes().unwrap();
        write_out(&name, &rust_bytes);
        let py = spacy_core::msgpack::decode(&py_bytes).unwrap();
        let ru = spacy_core::msgpack::decode(&rust_bytes).unwrap();
        for key in [
            "text",
            "array_head",
            "array_body",
            "sentiment",
            "tensor",
            "cats",
            "spans",
            "has_unknown_spaces",
        ] {
            assert_eq!(
                py.map_get_str(key),
                ru.map_get_str(key),
                "unparsed {i}: payload key '{key}' differs"
            );
        }
        let doc2 = Doc::from_bytes(&vocab, &rust_bytes).unwrap();
        check_doc(&doc2, case, &format!("unparsed {i} rust-roundtrip"));
    }
}

// ---------------------------------------------------------------------------
// 2. DocBin: Python .spacy -> Rust from_disk, Rust to_bytes -> Python
// ---------------------------------------------------------------------------

#[test]
fn docbin_from_python_disk() {
    for name in ["default", "custom", "userdata"] {
        let meta = fixture(&format!("docbin/{name}.meta.json"));
        let bin = DocBin::from_disk(format!("{FIX}/docbin/{name}.spacy"))
            .unwrap_or_else(|e| panic!("{name}: from_disk failed: {e}"));
        assert_eq!(bin.attrs, attrs_of(&meta), "{name}: attrs");
        assert_eq!(bin.version, meta["version"].as_str().unwrap(), "{name}: version");
        assert_eq!(
            bin.store_user_data,
            meta["store_user_data"].as_bool().unwrap(),
            "{name}: store_user_data"
        );
        let vocab = model_vocab();
        let docs = bin.get_docs(&vocab).unwrap();
        let expected = meta["docs"].as_array().unwrap();
        assert_eq!(docs.len(), expected.len(), "{name}: doc count");
        for (doc, case) in docs.iter().zip(expected) {
            check_doc(doc, case, &format!("{name} doc"));
        }
        // user data ground truth (userdata bin): keys in insertion order
        if let Some(ud) = meta.get("user_data") {
            for (doc, expected_ud) in docs.iter().zip(ud.as_array().unwrap()) {
                let got: Vec<(UserKey, ExtValue)> = doc.user_data.clone();
                let expected_pairs = expected_ud.as_array().unwrap();
                assert_eq!(got.len(), expected_pairs.len(), "userdata key count");
                for ((k, v), kv) in got.iter().zip(expected_pairs) {
                    let ek = kv[0].as_array().unwrap();
                    let ev = &kv[1];
                    assert_eq!(k.data_type, ek[0].as_str().unwrap(), "ud data_type");
                    assert_eq!(k.name, ek[1].as_str().unwrap(), "ud name");
                    match &ek[2] {
                        Value::Null => assert!(k.start.is_none()),
                        other => assert_eq!(k.start, Some(other.as_u64().unwrap() as usize)),
                    }
                    match &ek[3] {
                        Value::Null => assert!(k.end.is_none()),
                        other => assert_eq!(k.end, Some(other.as_u64().unwrap() as usize)),
                    }
                    match (v, ev) {
                        (ExtValue::Int(a), Value::Number(b)) => assert_eq!(*a, b.as_i64().unwrap()),
                        (ExtValue::Float(a), Value::Number(b)) => {
                            assert_eq!(*a, b.as_f64().unwrap())
                        }
                        (ExtValue::Str(a), Value::String(b)) => assert_eq!(a, b),
                        (ExtValue::List(items), Value::Array(expected)) => {
                            assert_eq!(items.len(), expected.len(), "ud list len");
                            for (item, e) in items.iter().zip(expected) {
                                match (item, e) {
                                    (ExtValue::Int(a), Value::Number(b)) => {
                                        assert_eq!(*a, b.as_i64().unwrap())
                                    }
                                    other => panic!("ud list item mismatch {other:?}"),
                                }
                            }
                        }
                        (a, b) => panic!("ud value mismatch: {a:?} vs {b}"),
                    }
                }
            }
        }
        // Rust -> bytes for the Python verifier
        let rust_bytes = bin.to_bytes().unwrap();
        write_out(&format!("{name}.rust.spacy"), &rust_bytes);
        // Rust self-round trip
        let bin2 = DocBin::new().from_bytes(&rust_bytes).unwrap();
        assert_eq!(bin2.attrs, bin.attrs);
        let docs2 = bin2.get_docs(&vocab).unwrap();
        for (doc, case) in docs2.iter().zip(expected) {
            check_doc(doc, case, &format!("{name} rust-roundtrip"));
        }
    }
}

#[test]
fn docbin_rust_built_matches_python_built() {
    // Build a DocBin in Rust from the fixture docs and compare the recovered
    // docs AND the raw annotation arrays against the Python-written
    // container.
    let meta = fixture("docbin/default.meta.json");
    let vocab = model_vocab();
    let index = fixture("doc_bytes/index.json");
    let mut bin = DocBin::new();
    for case in index["cases"].as_array().unwrap().iter().take(14) {
        let i = case["case"].as_u64().unwrap();
        let bytes = std::fs::read(format!("{FIX}/doc_bytes/case_{i:02}.doc.bin")).unwrap();
        let mut doc = Doc::from_bytes(&vocab, &bytes).unwrap();
        // replicate the DocBin fixture generator's per-doc tweaks (fresh
        // docs with a single "groups" span; the doc_bytes docs carry
        // TEST_LABEL + EMPTY_SPAN + a "misc" group and no cats)
        doc.spans.clear();
        if [0, 3, 5, 13].contains(&i) {
            let label = vocab.strings.add("TEST_LABEL");
            let span = spacy_core::SpanData::from_token_range(&doc, 0, 3.min(doc.len()));
            let mut group = spacy_core::SpanGroup::new("groups");
            group.append(spacy_core::SpanData { label, ..span });
            doc.set_span_group("groups", spacy_core::SpanGroupsValue::Group(group));
        }
        doc.cats.clear();
        if i == 0 {
            doc.cats.insert("PET".to_string(), 0.75);
        }
        bin.add(&doc).unwrap();
    }
    assert_eq!(bin.attrs, attrs_of(&meta));
    assert_eq!(bin.len(), 14);
    let expected = meta["docs"].as_array().unwrap();
    let docs = bin.get_docs(&vocab).unwrap();
    assert_eq!(docs.len(), expected.len());
    for (doc, case) in docs.iter().zip(expected) {
        check_doc(doc, case, "rust-built docbin");
    }
    // annotation-array equality with the Python container
    let py_bytes = std::fs::read(format!("{FIX}/docbin/default.spacy")).unwrap();
    let py_bin = DocBin::new().from_bytes(&py_bytes).unwrap();
    assert_eq!(py_bin.version, bin.version);
    let py_docs = py_bin.get_docs(&vocab).unwrap();
    assert_eq!(py_docs.len(), docs.len());
    for (mine, theirs) in docs.iter().zip(&py_docs) {
        assert_eq!(mine.text(), theirs.text());
        assert_eq!(mine.words, theirs.words, "words hashes");
        assert_eq!(mine.spaces, theirs.spaces);
        assert_eq!(mine.tags, theirs.tags);
        assert_eq!(mine.pos, theirs.pos);
        assert_eq!(mine.lemmas, theirs.lemmas);
        assert_eq!(mine.morphs, theirs.morphs);
        assert_eq!(mine.heads, theirs.heads);
        assert_eq!(mine.deps, theirs.deps);
        let et_a: Vec<HashT> = (0..mine.len()).map(|i| mine.ent_type(i)).collect();
        let et_b: Vec<HashT> = (0..theirs.len()).map(|i| theirs.ent_type(i)).collect();
        assert_eq!(et_a, et_b, "ent_type");
        let kb_a: Vec<HashT> = (0..mine.len()).map(|i| mine.token(i).ent_kb_id()).collect();
        let kb_b: Vec<HashT> = (0..theirs.len()).map(|i| theirs.token(i).ent_kb_id()).collect();
        assert_eq!(kb_a, kb_b, "ent_kb_id");
        assert_eq!(mine.norms_override, theirs.norms_override);
        let iobs_a: Vec<u8> = (0..mine.len()).map(|i| mine.ent_iob(i)).collect();
        let iobs_b: Vec<u8> = (0..theirs.len()).map(|i| theirs.ent_iob(i)).collect();
        assert_eq!(iobs_a, iobs_b, "ent_iob");
        let sss_a: Vec<i8> = mine
            .sents()
            .unwrap()
            .iter()
            .map(|s| s.0 as i8)
            .collect();
        let sss_b: Vec<i8> = theirs
            .sents()
            .unwrap()
            .iter()
            .map(|s| s.0 as i8)
            .collect();
        assert_eq!(sss_a, sss_b, "sentence starts");
    }
    write_out("default.rustbuilt.spacy", &bin.to_bytes().unwrap());
}

// ---------------------------------------------------------------------------
// 3. noun_chunks error paths + E894 for unregistered languages
// ---------------------------------------------------------------------------

#[test]
fn noun_chunks_error_paths() {
    // E894: no iterator for lang "xx"
    let doc = Doc::from_words_spaces(&plain_vocab("xx"), &["Hello", "world"], &[true, false]);
    let err = doc.noun_chunks().err().expect("E894 expected");
    assert!(format!("{err}").contains("E894"), "{err}");
    // E029: iterator exists but doc is not parsed
    let mut wire = Vocab::default();
    wire.lang = "en".to_string();
    wire_noun_chunks(&mut wire);
    let vocab = Arc::new(wire);
    let doc = Doc::from_words_spaces(&vocab, &["Hello", "world"], &[true, false]);
    let err = doc.noun_chunks().err().expect("E029 expected");
    assert!(format!("{err}").contains("E029"), "{err}");
}

// ---------------------------------------------------------------------------
// 4. Extension semantics per extensions.json (Python trace proves the
// semantics; these exercise the Rust registry)
// ---------------------------------------------------------------------------

#[test]
fn extension_semantics_match_python_trace() {
    let trace = fixture("extensions.json");
    // the Python fixture proves the SEMANTICS; the Rust registry must
    // reproduce the same observable outcomes for the same op sequence
    assert_eq!(
        trace["registration_order"],
        Value::Array(
            ["x", "text_len", "shout", "mutable_ext", "store"]
                .iter()
                .map(|s| Value::String(s.to_string()))
                .collect()
        ),
        "fixture registration order sanity"
    );

    extensions::set_extension(ExtType::Doc, "x", Extension::Value(ExtValue::Int(5))).unwrap();
    extensions::set_extension(
        ExtType::Doc,
        "text_len",
        Extension::property(Arc::new(|doc: &Doc| {
            Ok(ExtValue::Int(doc.text().chars().count() as i64))
        })),
    )
    .unwrap();
    extensions::set_extension(
        ExtType::Doc,
        "shout",
        Extension::Method(Arc::new(|_doc: &Doc, args: &[ExtValue]| {
            match args.first() {
                Some(ExtValue::Str(s)) => Ok(ExtValue::Str(format!("{}!", s.to_uppercase()))),
                _ => Err(spacy_core::Error::Other("method needs a string arg".into())),
            }
        })),
    )
    .unwrap();
    extensions::set_extension(
        ExtType::Doc,
        "mutable_ext",
        Extension::Value(ExtValue::List(vec![
            ExtValue::Int(1),
            ExtValue::Int(2),
            ExtValue::Int(3),
        ])),
    )
    .unwrap();
    let store_setter = Arc::new(|doc: &mut Doc, v: ExtValue| -> spacy_core::Result<()> {
        let s = match v {
            ExtValue::Str(s) => s.to_uppercase(),
            other => format!("{other:?}").to_uppercase(),
        };
        let key = UserKey::doc_key("store");
        match doc.user_data.iter().position(|(k, _)| *k == key) {
            Some(i) => doc.user_data[i].1 = ExtValue::Str(s),
            None => doc.user_data.push((key, ExtValue::Str(s))),
        }
        Ok(())
    });
    let store_getter = Arc::new(|doc: &Doc| {
        let key = UserKey::doc_key("store");
        Ok(doc
            .user_data
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
            .unwrap_or(ExtValue::Str(String::new())))
    });
    extensions::set_extension(
        ExtType::Doc,
        "store",
        Extension::Property {
            getter: store_getter,
            setter: Some(store_setter),
        },
    )
    .unwrap();
    extensions::set_extension(
        ExtType::Token,
        "tdefault",
        Extension::Value(ExtValue::Str("TD".into())),
    )
    .unwrap();
    extensions::set_extension(
        ExtType::Span,
        "slength",
        Extension::SpanProperty {
            getter: Arc::new(|_doc: &Doc, start: usize, end: usize| {
                Ok(ExtValue::Int((end - start) as i64))
            }),
            setter: None,
        },
    )
    .unwrap();

    assert_eq!(
        extensions::extension_names(ExtType::Doc),
        vec!["x", "text_len", "shout", "mutable_ext", "store"],
        "registration order"
    );
    assert_eq!(trace["token_registration"], Value::Array(vec![Value::String("tdefault".into())]));
    assert_eq!(trace["span_registration"], Value::Array(vec![Value::String("slength".into())]));
    assert!(extensions::has_extension(ExtType::Doc, "x"));
    assert!(!extensions::has_extension(ExtType::Doc, "nope"));

    let vocab = plain_vocab("en");
    let mut doc = Doc::from_words_spaces(
        &vocab,
        &["Extension", "target", "sentence", "here."],
        &[true, true, true, false],
    );

    // read default x
    assert_eq!(extensions::get_doc_extension(&mut doc, "x").unwrap(), ExtValue::Int(5));
    // has / has-missing
    assert!(extensions::doc_extension_registered("x"));
    assert!(!extensions::doc_extension_registered("nope"));
    // set x = 42; read back
    extensions::set_doc_extension(&mut doc, "x", ExtValue::Int(42)).unwrap();
    assert_eq!(extensions::get_doc_extension(&mut doc, "x").unwrap(), ExtValue::Int(42));
    // getter (len(doc.text) == 28 chars in Python: "Extension target sentence here.")
    assert_eq!(
        extensions::get_doc_extension(&mut doc, "text_len").unwrap(),
        ExtValue::Int(doc.text().chars().count() as i64)
    );
    assert_eq!(doc.text().chars().count(), 31);
    // method
    assert_eq!(
        extensions::call_doc_extension(&doc, "shout", &[ExtValue::Str("hey".into())]).unwrap(),
        ExtValue::Str("HEY!".into())
    );
    // mutable default: first read copies into user_data (#2581)
    assert_eq!(
        extensions::get_doc_extension(&mut doc, "mutable_ext").unwrap(),
        ExtValue::List(vec![ExtValue::Int(1), ExtValue::Int(2), ExtValue::Int(3)])
    );
    assert!(
        doc.user_data.iter().any(|(k, _)| k.name == "mutable_ext"),
        "mutable default must be stored after first read"
    );
    assert_eq!(
        extensions::get_doc_extension(&mut doc, "mutable_ext").unwrap(),
        ExtValue::List(vec![ExtValue::Int(1), ExtValue::Int(2), ExtValue::Int(3)])
    );
    // Python appends to the stored object in place; the Rust API writes a
    // fresh list with the same resulting content
    extensions::set_doc_extension(
        &mut doc,
        "mutable_ext",
        ExtValue::List(vec![
            ExtValue::Int(1),
            ExtValue::Int(2),
            ExtValue::Int(3),
            ExtValue::Int(4),
        ]),
    )
    .unwrap();
    assert_eq!(
        extensions::get_doc_extension(&mut doc, "mutable_ext").unwrap(),
        ExtValue::List(vec![
            ExtValue::Int(1),
            ExtValue::Int(2),
            ExtValue::Int(3),
            ExtValue::Int(4),
        ])
    );
    // setter (store): write lower-case, getter reads upper-cased
    extensions::set_doc_extension(&mut doc, "store", ExtValue::Str("abc".into())).unwrap();
    assert_eq!(
        extensions::get_doc_extension(&mut doc, "store").unwrap(),
        ExtValue::Str("ABC".into())
    );
    // user_data insertion order: x, mutable_ext, store
    let key_order: Vec<&str> = doc.user_data.iter().map(|(k, _)| k.name.as_str()).collect();
    assert_eq!(key_order, vec!["x", "mutable_ext", "store"]);
    // token extension default + per-instance override
    assert_eq!(
        extensions::get_token_extension(&mut doc, 2, "tdefault").unwrap(),
        ExtValue::Str("TD".into())
    );
    extensions::set_token_extension(&mut doc, 2, "tdefault", ExtValue::Str("custom".into())).unwrap();
    assert_eq!(
        extensions::get_token_extension(&mut doc, 2, "tdefault").unwrap(),
        ExtValue::Str("custom".into())
    );
    assert_eq!(
        extensions::get_token_extension(&mut doc, 1, "tdefault").unwrap(),
        ExtValue::Str("TD".into())
    );
    // span getter
    assert_eq!(
        extensions::get_span_extension(&mut doc, 0, 3, "slength").unwrap(),
        ExtValue::Int(3)
    );
    // token._.get through the borrowed view shim
    assert_eq!(doc.token(2).get_extension("tdefault").unwrap(), ExtValue::Str("custom".into()));
    // get_extension returns the registered definition
    match extensions::get_extension(ExtType::Doc, "x") {
        Some(Extension::Value(ExtValue::Int(5))) => {}
        other => panic!("get_extension('x') = {other:?}"),
    }
    // E090 on duplicate registration
    let err = extensions::set_extension(ExtType::Doc, "x", Extension::Value(ExtValue::Int(1)))
        .err()
        .expect("E090 expected");
    assert!(format!("{err}").contains("E090"), "{err}");
    // remove_extension + E046 on read
    extensions::remove_extension(ExtType::Doc, "x").unwrap();
    assert!(!extensions::has_extension(ExtType::Doc, "x"));
    let err = extensions::get_doc_extension(&mut doc, "x")
        .err()
        .expect("E046 expected");
    assert!(format!("{err}").contains("E046"), "{err}");
    // force re-add
    extensions::set_extension_force(ExtType::Doc, "x", Extension::Value(ExtValue::Int(1))).unwrap();
    // stored user_data (42) wins over the fresh default, like Python
    assert_eq!(extensions::get_doc_extension(&mut doc, "x").unwrap(), ExtValue::Int(42));

    // user_data payload round trip through Doc.to_bytes/from_bytes
    let bytes = doc.to_bytes().unwrap();
    let doc2 = Doc::from_bytes(&vocab, &bytes).unwrap();
    let key_order2: Vec<&str> = doc2.user_data.iter().map(|(k, _)| k.name.as_str()).collect();
    assert_eq!(key_order2, vec!["x", "mutable_ext", "store", "tdefault"]);
    match &doc2.user_data[1].1 {
        ExtValue::List(items) => assert_eq!(
            items,
            &vec![
                ExtValue::Int(1),
                ExtValue::Int(2),
                ExtValue::Int(3),
                ExtValue::Int(4)
            ]
        ),
        other => panic!("mutable_ext round trip: {other:?}"),
    }
    assert_eq!(doc2.user_data[2].1, ExtValue::Str("ABC".into()));
    assert_eq!(
        doc2.user_data[3],
        (
            UserKey::token_key("tdefault", 2),
            ExtValue::Str("custom".into())
        )
    );
}

// ---------------------------------------------------------------------------
// 5. hooks: the exact doc.pyx consult points
// ---------------------------------------------------------------------------

#[test]
fn user_hooks_consult_points() {
    let vocab = plain_vocab("en");
    let mut doc = Doc::from_words_spaces(&vocab, &["Hi", "there"], &[true, false]);
    assert!(!doc.has_annotation(DocAttr::SentStart, false));
    assert!(doc.sents().is_err());

    // has_annotation(SENT_START) is true when the sents hook exists, and
    // doc.sents() yields the hook's ranges (doc.pyx:463 / doc.pyx:927)
    let sents_hook: spacy_core::hooks::SentsHook =
        Arc::new(|_doc: &Doc| vec![(0, 1), (1, 2)]);
    doc.hooks.sents = Some(sents_hook);
    assert!(doc.has_annotation(DocAttr::SentStart, false));
    assert_eq!(doc.sents().unwrap(), vec![(0, 1), (1, 2)]);

    let vector_hook: spacy_core::hooks::VectorHook = Arc::new(|_doc: &Doc| vec![1.0, 2.0]);
    doc.hooks.vector = Some(vector_hook);
    let has_vector_hook: spacy_core::hooks::HasVectorHook = Arc::new(|_doc: &Doc| true);
    doc.hooks.has_vector = Some(has_vector_hook);
    let vector_norm_hook: spacy_core::hooks::VectorNormHook = Arc::new(|_doc: &Doc| 42.0);
    doc.hooks.vector_norm = Some(vector_norm_hook);
    let similarity_hook: spacy_core::hooks::SimilarityHook =
        Arc::new(|_a: &Doc, _b: SimRef<'_>| 0.123);
    doc.hooks.similarity = Some(similarity_hook);

    assert_eq!(doc.vector(), vec![1.0, 2.0]);
    assert!(doc.has_vector());
    assert_eq!(doc.vector_norm(), 42.0);
    let other = Doc::from_words_spaces(&vocab, &["x"], &[false]);
    assert_eq!(doc.similarity(&other), 0.123);
    assert!(doc.hooks.any());
    assert!(doc.hooks.contains("sents"));
    assert!(!doc.hooks.contains("nope"));
    assert_eq!(
        format!("{:?}", Hooks::default()),
        "Hooks { sents: false, similarity: false, has_vector: false, vector: false, vector_norm: false }"
    );
}
