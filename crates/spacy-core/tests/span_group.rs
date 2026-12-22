//! Differential tests for the SpanGroup port (`spacy/tokens/span_group.pyx`
//! + `_dict_proxies.py`, spaCy v3.8.21) against Python ground truth dumped
//! by `scratch/spans/dump_span_group_fixture.py`:
//! - exact to_bytes wire parity (hex) incl. the numpy-map attrs encoding,
//! - from_bytes decode of the Python bytes,
//! - mutation semantics (append/extend/setitem/delitem incl. the spaCy
//!   off-by-one at `__delitem__`, E856 bounds, concat attrs merge),
//! - SpanGroups multi-key serialization.

use spacy_core::{AttrValue, Doc, SpanData, SpanGroup, SpanGroups, SpanGroupsValue, Vocab};

fn fixture() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/span_group_cases.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The fixture doc: `nlp("the quick brown fox jumps over the lazy dog .")`
/// (blank en tokenizer; the Rust tokenizer parity is covered elsewhere).
fn fixture_doc() -> Doc {
    let words: Vec<&str> = vec![
        "the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", ".",
    ];
    let spaces = vec![true, true, true, true, true, true, true, true, true, false];
    // Vocab::new() returns Arc<Vocab>; every hash lookup goes through
    // doc.vocab so a fresh vocab per doc is consistent.
    Doc::from_words_spaces(&Vocab::new(), &words, &spaces)
}

fn attr_value(v: serde_json::Value) -> AttrValue {
    match v {
        serde_json::Value::Null => AttrValue::Null,
        serde_json::Value::Bool(b) => AttrValue::Bool(b),
        serde_json::Value::Number(n) => {
            if n.is_i64() {
                AttrValue::Int(n.as_i64().unwrap())
            } else {
                AttrValue::Float(n.as_f64().unwrap())
            }
        }
        serde_json::Value::String(s) => AttrValue::Str(s),
        serde_json::Value::Array(items) => AttrValue::Array(items.into_iter().map(attr_value).collect()),
        serde_json::Value::Object(m) => AttrValue::Map(
            m.into_iter()
                .map(|(k, v)| (k, attr_value(v)))
                .collect(),
        ),
    }
}

/// Build the Rust group for a fixture "group" case (attrs WITHOUT the numpy
/// scores; that one is added separately).
fn build_group(case: &serde_json::Value, doc: &Doc) -> SpanGroup {
    let mut group = SpanGroup::new(case["name"].as_str().unwrap_or(""));
    if let Some(attrs) = case["attrs_list"].as_array() {
        for kv in attrs {
            group.attrs.push((
                kv[0].as_str().unwrap().to_string(),
                attr_value(kv[1].clone()),
            ));
        }
    }
    let mut spans: Vec<SpanData> = Vec::new();
    for s in case["spans"].as_array().unwrap() {
        let start = s[0].as_u64().unwrap() as usize;
        let end = s[1].as_u64().unwrap() as usize;
        let label_str = s[2].as_str().unwrap();
        let kb_str = s[3].as_str().unwrap();
        let id_str = s[4].as_str().unwrap();
        let label = if label_str.is_empty() {
            0
        } else {
            doc.vocab.strings.add(label_str)
        };
        let kb_id = if kb_str.is_empty() {
            0
        } else {
            doc.vocab.strings.add(kb_str)
        };
        let id = if id_str.is_empty() {
            0
        } else {
            doc.vocab.strings.add(id_str)
        };
        spans.push(SpanData {
            id,
            label,
            kb_id,
            ..SpanData::from_token_range(doc, start, end)
        });
    }
    group.spans = spans;
    group
}

#[test]
fn span_group_to_bytes_exact_parity() {
    let fx = fixture();
    for case in fx["cases"].as_array().unwrap() {
        if case["kind"] != "group" {
            continue;
        }
        let doc = fixture_doc();
        let mut group = build_group(case, &doc);
        if case["label"] == "numpy_scores" {
            let data: Vec<f32> = case["scores"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            group.attrs.push((
                "scores".to_string(),
                AttrValue::NumpyArray {
                    type_str: "<f4".to_string(),
                    shape: case["scores_shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|d| d.as_u64().unwrap() as usize)
                        .collect(),
                    data,
                },
            ));
        }
        let hex = hex(&group.to_bytes());
        assert_eq!(
            hex,
            case["bytes_hex"].as_str().unwrap(),
            "to_bytes mismatch for case {}",
            case["label"]
        );
    }
}

#[test]
fn span_group_from_bytes_python_payload() {
    let fx = fixture();
    for case in fx["cases"].as_array().unwrap() {
        if case["kind"] != "group" {
            continue;
        }
        let bytes = unhex(case["bytes_hex"].as_str().unwrap());
        let mut group = SpanGroup::new("");
        group.from_bytes(&bytes).unwrap();
        assert_eq!(group.name, case["name"].as_str().unwrap_or(""));
        for (i, s) in group.spans.iter().enumerate() {
            let exp = &case["spans"].as_array().unwrap()[i];
            assert_eq!(s.start as u64, exp[0].as_u64().unwrap());
            assert_eq!(s.end as u64, exp[1].as_u64().unwrap());
            // char offsets recomputed from the payload must match the
            // fixture-recorded values
            let chars = &case["chars"].as_array().unwrap()[i];
            assert_eq!(s.start_char as u64, chars[0].as_u64().unwrap(), "case {}", case["label"]);
            assert_eq!(s.end_char as u64, chars[1].as_u64().unwrap(), "case {}", case["label"]);
            let label_str = exp[2].as_str().unwrap();
            if !label_str.is_empty() {
                assert_eq!(
                    s.label as u64,
                    case["hashes"]["DISEASE"].as_u64().unwrap(),
                    "case {}",
                    case["label"]
                );
            }
        }
        // numpy scores decode
        if case["label"] == "numpy_scores" {
            let scores = group
                .attrs
                .iter()
                .find(|(k, _)| k == "scores")
                .expect("scores attr missing");
            match &scores.1 {
                AttrValue::NumpyArray { type_str, shape, data } => {
                    assert_eq!(type_str, "<f4");
                    assert_eq!(*shape, vec![2]);
                    let expected: Vec<f32> = case["scores"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect();
                    assert_eq!(data, &expected);
                }
                other => panic!("scores attr decoded as {other:?}"),
            }
        }
    }
}

#[test]
fn span_group_mutation_trace() {
    let fx = fixture();
    let trace = fx["cases"]
        .as_array()
        .unwrap()
        .into_iter()
        .find(|c| c["kind"] == "trace")
        .unwrap();
    let doc = fixture_doc();
    let mk = |doc: &Doc, s: usize, e: usize| SpanData::from_token_range(doc, s, e);

    let mut g = SpanGroup::new("t");
    g.attrs.push(("a".to_string(), AttrValue::Int(1)));
    g.spans = vec![mk(&doc, 0, 2), mk(&doc, 2, 4), mk(&doc, 4, 6), mk(&doc, 6, 8)];
    let mut events: Vec<(String, String)> = Vec::new();
    let state = |g: &SpanGroup| format!("{:?}", g.spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>());
    events.push(("init".into(), state(&g)));

    // del g[1] removes index 0 (spaCy erase(begin + i - 1))
    g.del(1).unwrap();
    events.push(("del_1".into(), state(&g)));
    g.del(0).unwrap();
    events.push(("del_0".into(), state(&g)));
    g.extend(vec![mk(&doc, 0, 1), mk(&doc, 8, 10)]);
    events.push(("extend".into(), state(&g)));
    g.set(0, mk(&doc, 1, 3)).unwrap();
    events.push(("set_0".into(), state(&g)));
    g.append(mk(&doc, 9, 10));
    events.push(("append".into(), state(&g)));
    let last = g.get(-1).unwrap();
    events.push(("neg_getitem".into(), format!("[{}, {}]", last.start, last.end)));
    let e856 = |err: spacy_core::Error| match err {
        spacy_core::Error::Other(m) => m.replacen("E856: ", "", 1),
        other => panic!("expected E856 Other error, got {other:?}"),
    };
    let err = format!("[E856] {}", e856(g.get(9).unwrap_err()));
    events.push(("E856_get".into(), err));
    let err = format!("[E856] {}", e856(g.get(-9).unwrap_err()));
    events.push(("E856_get_neg".into(), err));

    // iadd: concat attrs merge with self winning
    let mut other = SpanGroup::new("t2");
    other.attrs = vec![
        ("a".to_string(), AttrValue::Int(99)),
        ("b".to_string(), AttrValue::Int(2)),
    ];
    other.spans = vec![mk(&doc, 5, 6)];
    g.concat_group(&other);
    events.push((
        "iadd_attrs".into(),
        format!(
            "{:?}",
            g.attrs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<Vec<_>>()
        ),
    ));
    events.push(("iadd_spans".into(), state(&g)));
    events.push(("iadd_name".into(), g.name.clone()));

    // has_overlap
    let mut ov = SpanGroup::new("");
    ov.spans = vec![mk(&doc, 0, 3), mk(&doc, 2, 5)];
    let mut nov = SpanGroup::new("");
    nov.spans = vec![mk(&doc, 0, 3), mk(&doc, 3, 5)];
    events.push((
        "has_overlap".into(),
        format!("[{}, {}]", ov.has_overlap(), nov.has_overlap()),
    ));

    // compare against the recorded trace event-by-event
    let recorded = trace["events"].as_array().unwrap();
    assert_eq!(events.len(), recorded.len(), "trace event count");
    for ((name, value), rec) in events.iter().zip(recorded) {
        let rec_name = rec[0].as_str().unwrap();
        assert_eq!(name, rec_name, "event order");
        let rec_json = serde_json::to_string(&rec[1]).unwrap();
        // string events arrive JSON-quoted; list events arrive as arrays
        let rec_json = rec_json
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(&rec_json)
            .to_string();
        if name == "iadd_attrs" {
            // ordered [key, value] pairs from Python
            let pairs = rec[1].as_array().unwrap();
            assert_eq!(pairs.len(), 2, "attrs merge");
            assert_eq!(pairs[0][0], "a");
            assert_eq!(pairs[0][1], 1);
            assert_eq!(pairs[1][0], "b");
            assert_eq!(pairs[1][1], 2);
            assert!(
                value.contains("Int(1)") && value.contains("Int(2)"),
                "{}",
                value
            );
        } else {
            // Rust Debug renders token-index tuples `(0, 2)`; the JSON dump
            // renders lists `[0, 2]` with spaces — normalize both forms
            let norm = |s: &str| s.replace(", ", ",").replace('(', "[").replace(')', "]");
            assert_eq!(norm(value), norm(&rec_json), "trace event {name} mismatch");
        }
    }
}

#[test]
fn span_groups_bytes_and_keys() {
    let fx = fixture();
    let case = fx["cases"]
        .as_array()
        .unwrap()
        .into_iter()
        .find(|c| c["kind"] == "spangroups")
        .unwrap();
    let mut doc = fixture_doc();
    let mk = |doc: &Doc, s: usize, e: usize| SpanData::from_token_range(doc, s, e);
    doc.set_span_group(
        "k1",
        SpanGroupsValue::Spans(vec![mk(&doc, 0, 1)]),
    );
    doc.set_span_group(
        "k2",
        SpanGroupsValue::Spans(vec![mk(&doc, 1, 2), mk(&doc, 2, 3)]),
    );
    // k3 shares k1's serialized bytes (distinct group)
    let k1_copy = doc.span_group("k1").unwrap().copy();
    doc.set_span_group("k3", SpanGroupsValue::Group(k1_copy));

    let got = hex(&doc.spans.to_bytes());
    assert_eq!(got, case["bytes_hex"].as_str().unwrap(), "SpanGroups bytes");
    let keys: Vec<&str> = doc.spans.keys().map(|s| s.as_str()).collect();
    assert_eq!(
        keys,
        case["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect::<Vec<_>>()
    );

    // empty SpanGroups serializes as the empty ARRAY
    let empty = SpanGroups::new();
    assert_eq!(hex(&empty.to_bytes()), case["empty_hex"].as_str().unwrap());

    // round trip through the multi-key dict format
    let mut loaded = SpanGroups::new();
    loaded
        .from_bytes(&doc.spans.to_bytes())
        .unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(
        loaded.get("k2").unwrap().spans,
        doc.span_group("k2").unwrap().spans
    );
    assert_eq!(loaded.get("k3").unwrap().spans, loaded.get("k1").unwrap().spans);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
