//! Differential tests for the confection config parser:
//! - full structural parse of the real en_core_web_sm config.cfg against a
//!   Python-dumped `confection.Config().from_str(...)` JSON fixture
//!   (fixtures/config_parsed.json, dumped with the pinned venv confection
//!   1.3.4; value types included: bool/int/float/str/null/list/object)
//! - interpolation resolution (the sm config uses
//!   `${components.tok2vec.model.encode:width}` etc.)
//! - parser edge cases probed against confection 1.3.4 (see
//!   scratch/pipeline/edge_cases.py for the Python side)

use spacy_pipeline::{Config, ConfigValue};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Structural comparison (by key, not ordering; serde_json::Map sorts).
/// Numbers compare by value: i64 ints must match i64, floats by exact f64
/// (both sides round-trip decimal text through IEEE754 doubles).
fn json_matches(a: &serde_json::Value, b: &serde_json::Value, path: &str) -> Result<(), String> {
    match (a, b) {
        (serde_json::Value::Object(am), serde_json::Value::Object(bm)) => {
            for (k, av) in am {
                match bm.get(k) {
                    Some(bv) => json_matches(av, bv, &format!("{path}.{k}"))?,
                    None => return Err(format!("missing key {path}.{k} (rust side lacks it)")),
                }
            }
            for k in bm.keys() {
                if !am.contains_key(k) {
                    return Err(format!("extra key {path}.{k} (python has it, rust does not)"));
                }
            }
            Ok(())
        }
        (serde_json::Value::Array(av), serde_json::Value::Array(bv)) => {
            if av.len() != bv.len() {
                return Err(format!(
                    "array length at {path}: python {} vs rust {}",
                    bv.len(),
                    av.len()
                ));
            }
            for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
                json_matches(x, y, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        (serde_json::Value::Number(an), serde_json::Value::Number(bn)) => {
            if let (Some(x), Some(y)) = (an.as_f64(), bn.as_f64()) {
                if an.is_i64() != bn.is_i64() {
                    return Err(format!("int/float type mismatch at {path}: python {bn} vs rust {an}"));
                }
                if x.to_bits() != y.to_bits() {
                    return Err(format!("number mismatch at {path}: python {bn} vs rust {an}"));
                }
                Ok(())
            } else {
                Err(format!("non-f64 number at {path}"))
            }
        }
        (serde_json::Value::String(as_), serde_json::Value::String(bs)) => {
            if as_ != bs {
                Err(format!("string mismatch at {path}: python {bs:?} vs rust {as_:?}"))
            } else {
                Ok(())
            }
        }
        (serde_json::Value::Bool(ab), serde_json::Value::Bool(bb)) => {
            if ab != bb {
                Err(format!("bool mismatch at {path}"))
            } else {
                Ok(())
            }
        }
        (serde_json::Value::Null, serde_json::Value::Null) => Ok(()),
        _ => Err(format!(
            "type mismatch at {path}: python {b} vs rust {a}"
        )),
    }
}

#[test]
fn parses_real_en_core_web_sm_config_byte_equivalent() {
    let text = std::fs::read_to_string(fixture("config.cfg")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("config_parsed.json")).unwrap())
            .unwrap();
    let config = Config::from_str(&text).expect("parse sm config.cfg");
    let got = config
        .to_resolved_value()
        .expect("resolve config to JSON");
    json_matches(&got, &expected, "$").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn config_section_order_and_pipeline_values() {
    let text = std::fs::read_to_string(fixture("config.cfg")).unwrap();
    let config = Config::from_str(&text).unwrap();
    let names: Vec<&str> = config.sections.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "paths",
            "system",
            "nlp",
            "components",
            "components.attribute_ruler",
            "components.lemmatizer",
            "components.ner",
            "components.ner.model",
            "components.ner.model.tok2vec",
            "components.ner.model.tok2vec.embed",
            "components.ner.model.tok2vec.encode",
            "components.parser",
            "components.parser.model",
            "components.parser.model.tok2vec",
            "components.senter",
            "components.senter.model",
            "components.senter.model.tok2vec",
            "components.senter.model.tok2vec.embed",
            "components.senter.model.tok2vec.encode",
            "components.tagger",
            "components.tagger.model",
            "components.tagger.model.tok2vec",
            "components.tok2vec",
            "components.tok2vec.model",
            "components.tok2vec.model.embed",
            "components.tok2vec.model.encode",
            "corpora",
            "corpora.dev",
            "corpora.train",
            "training",
            "training.batcher",
            "training.batcher.size",
            "training.logger",
            "training.optimizer",
            "training.score_weights",
            "pretraining",
            "initialize",
            "initialize.components",
            "initialize.components.ner",
            "initialize.components.ner.labels",
            "initialize.components.parser",
            "initialize.components.parser.labels",
            "initialize.components.tagger",
            "initialize.components.tagger.labels",
            "initialize.lookups",
            "initialize.tokenizer",
        ]
    );
    // pipeline order + disabled (components minus disabled run)
    assert_eq!(
        config.get_strings("nlp", "pipeline").unwrap(),
        vec![
            "tok2vec", "tagger", "parser", "senter", "attribute_ruler", "lemmatizer", "ner"
        ]
    );
    assert_eq!(config.get_strings("nlp", "disabled").unwrap(), vec!["senter"]);
    let active: Vec<String> = config
        .get_strings("nlp", "pipeline")
        .unwrap()
        .into_iter()
        .filter(|n| config.get_strings("nlp", "disabled").unwrap().contains(n) == false)
        .collect();
    assert_eq!(
        active,
        vec!["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner"]
    );
    assert_eq!(config.get_str_or("nlp", "lang", ""), "en");
    // tokenizers promise is an inline JSON object
    assert_eq!(
        config.get_object("nlp", "tokenizer").map(|o| o.first().map(|(k, _)| k.as_str())),
        Some(Some("@tokenizers"))
    );
}

#[test]
fn interpolation_resolved_in_sm_config() {
    let text = std::fs::read_to_string(fixture("config.cfg")).unwrap();
    let config = Config::from_str(&text).unwrap();
    // width = ${components.tok2vec.model.encode:width} -> 96
    assert_eq!(
        config.get("components.tagger.model.tok2vec", "width"),
        Some(&ConfigValue::Int(96))
    );
    assert_eq!(
        config.get("components.parser.model.tok2vec", "width"),
        Some(&ConfigValue::Int(96))
    );
    // embed width references the same value
    assert_eq!(
        config.get("components.tok2vec.model.embed", "width"),
        Some(&ConfigValue::Int(96))
    );
    // ${system:seed} -> 0 (int), ${system:gpu_allocator} -> null
    assert_eq!(config.get("training", "seed"), Some(&ConfigValue::Int(0)));
    assert_eq!(config.get("training", "gpu_allocator"), Some(&ConfigValue::Null));
    // ${paths.dev} -> null via corpora.dev.path
    assert_eq!(config.get("corpora.dev", "path"), Some(&ConfigValue::Null));
    assert_eq!(config.get("initialize", "vectors"), Some(&ConfigValue::Null));
    // ${nlp.lang} -> "en"
    assert_eq!(
        config.get("initialize.lookups", "lang"),
        Some(&ConfigValue::Str("en".into()))
    );
}

#[test]
fn value_types_match_python_dump() {
    let text = std::fs::read_to_string(fixture("config.cfg")).unwrap();
    let config = Config::from_str(&text).unwrap();
    // spot checks (full comparison is in the structural test above)
    assert_eq!(config.get("nlp", "batch_size"), Some(&ConfigValue::Int(256)));
    assert_eq!(
        config.get("components.tagger", "label_smoothing"),
        Some(&ConfigValue::Float(0.0))
    );
    assert_eq!(
        config.get("components.tagger", "neg_prefix"),
        Some(&ConfigValue::Str("!".into()))
    );
    assert_eq!(
        config.get("components.attribute_ruler", "validate"),
        Some(&ConfigValue::Bool(false))
    );
    assert_eq!(
        config.get("training.optimizer", "eps"),
        Some(&ConfigValue::Float(0.00000001))
    );
    assert_eq!(
        config.get("training.optimizer", "L2_is_weight_decay"),
        Some(&ConfigValue::Bool(true))
    );
    assert_eq!(
        config.get("training.optimizer", "beta1"),
        Some(&ConfigValue::Float(0.9))
    );
    assert_eq!(
        config.get("components.tok2vec.model.embed", "attrs"),
        Some(&ConfigValue::List(vec![
            ConfigValue::Str("NORM".into()),
            ConfigValue::Str("PREFIX".into()),
            ConfigValue::Str("SUFFIX".into()),
            ConfigValue::Str("SHAPE".into()),
            ConfigValue::Str("SPACY".into()),
            ConfigValue::Str("IS_SPACE".into()),
        ]))
    );
    // empty sections parse as empty objects
    assert_eq!(config.get("components", "pretraining"), None);
    assert_eq!(config.section("components"), Some(&[] as &[(String, ConfigValue)]));
    assert_eq!(config.section("pretraining"), Some(&[] as &[(String, ConfigValue)]));
    // paths section: all null
    assert_eq!(config.get("paths", "train"), Some(&ConfigValue::Null));
}

// --------------------------- edge cases (probed against confection 1.3.4)

#[test]
fn edge_comments_and_inline_text() {
    // full-line comments dropped, inline comments kept
    let cfg = Config::from_str("# top\n[a]\nkey = value # trailing\n; sem\nb = 2").unwrap();
    assert_eq!(cfg.get("a", "key"), Some(&ConfigValue::Str("value # trailing".into())));
    assert_eq!(cfg.get("a", "b"), Some(&ConfigValue::Int(2)));
}

#[test]
fn edge_first_delimiter_wins() {
    // colon delimiter
    let cfg = Config::from_str("[a]\nb : {\"k\":\"v\"}").unwrap();
    assert_eq!(
        cfg.get("a", "b"),
        Some(&ConfigValue::Object(vec![(
            "k".into(),
            ConfigValue::Str("v".into())
        )]))
    );
    // '=' first: colons inside the value are data
    let cfg = Config::from_str("[a]\nb = \"x:y\"").unwrap();
    assert_eq!(cfg.get("a", "b"), Some(&ConfigValue::Str("x:y".into())));
    // value with trailing colon
    let cfg = Config::from_str("[a]\nx: y:").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Str("y:".into())));
}

#[test]
fn edge_multiline_continuation_and_blank_lines() {
    // blank line inside continuation -> empty segment; join + rstrip
    let cfg = Config::from_str("[a]\nkey = \"x\",\n\n  \"y\"").unwrap();
    assert_eq!(
        cfg.get("a", "key"),
        Some(&ConfigValue::Str("\"x\",\n\n\"y\"".into()))
    );
    // comment lines inside continuations are dropped entirely
    let cfg = Config::from_str("[a]\nkey = \"x\",\n# comment inside continuation\n  \"y\"").unwrap();
    assert_eq!(
        cfg.get("a", "key"),
        Some(&ConfigValue::Str("\"x\",\n\"y\"".into()))
    );
    // continuation after an empty value
    let cfg = Config::from_str("[a]\nkey =\n  cont").unwrap();
    assert_eq!(cfg.get("a", "key"), Some(&ConfigValue::Str("\ncont".into())));
    // continuation joined then parsed as JSON (multiline list); the closing
    // bracket must be indented like every continuation line (unindented ->
    // new line -> ParsingError in confection too)
    let cfg = Config::from_str("[a]\nkey = [\"x\",\n  \"y\"\n  ]").unwrap();
    assert_eq!(
        cfg.get("a", "key"),
        Some(&ConfigValue::List(vec![
            ConfigValue::Str("x".into()),
            ConfigValue::Str("y".into())
        ]))
    );
    // unindented closing bracket is an error (verified against confection)
    assert!(Config::from_str("[a]\nkey = [\"x\",\n  \"y\"\n]").is_err());
    // a line with no delimiter indented deeper than the option continues it
    let cfg = Config::from_str("[a]\nkey = 1\n  indented-no-delim").unwrap();
    assert_eq!(
        cfg.get("a", "key"),
        Some(&ConfigValue::Str("1\nindented-no-delim".into()))
    );
}

#[test]
fn edge_value_types() {
    // python literals
    let cfg = Config::from_str("[a]\nx = True\ny = False\nz = None").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Bool(true)));
    assert_eq!(cfg.get("a", "y"), Some(&ConfigValue::Bool(false)));
    assert_eq!(cfg.get("a", "z"), Some(&ConfigValue::Null));
    // json literals
    let cfg = Config::from_str("[a]\nx = true\ny = false\nz = null").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Bool(true)));
    assert_eq!(cfg.get("a", "z"), Some(&ConfigValue::Null));
    // ints vs floats; +5 stays a string (json.loads rejects it)
    let cfg = Config::from_str("[a]\ni = 1\nf = 1.0\ne = 1e-3\nneg = -5\nplus = +5").unwrap();
    assert_eq!(cfg.get("a", "i"), Some(&ConfigValue::Int(1)));
    assert_eq!(cfg.get("a", "f"), Some(&ConfigValue::Float(1.0)));
    assert_eq!(cfg.get("a", "e"), Some(&ConfigValue::Float(0.001)));
    assert_eq!(cfg.get("a", "neg"), Some(&ConfigValue::Int(-5)));
    assert_eq!(cfg.get("a", "plus"), Some(&ConfigValue::Str("+5".into())));
    // single quotes: json fails -> raw string (confection warns in python)
    let cfg = Config::from_str("[a]\nx = 'hello'").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Str("'hello'".into())));
    // escapes decode through json
    let cfg = Config::from_str("[a]\nx = \"a\\nb\\t\\\"y\\\"z\"").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Str("a\nb\t\"y\"z".into())));
    // empty value -> empty string; quoted empty -> empty string
    let cfg = Config::from_str("[a]\nkey =\nq = \"\"").unwrap();
    assert_eq!(cfg.get("a", "key"), Some(&ConfigValue::Str("".into())));
    assert_eq!(cfg.get("a", "q"), Some(&ConfigValue::Str("".into())));
    // case-sensitive keys
    let cfg = Config::from_str("[a]\nKey = 1\nkey = 2").unwrap();
    assert_eq!(cfg.get("a", "Key"), Some(&ConfigValue::Int(1)));
    assert_eq!(cfg.get("a", "key"), Some(&ConfigValue::Int(2)));
    // inner spaces preserved
    let cfg = Config::from_str("[a]\nkey = one  two").unwrap();
    assert_eq!(cfg.get("a", "key"), Some(&ConfigValue::Str("one  two".into())));
    // bracket value is not a section
    let cfg = Config::from_str("[a]\nkey = \"[not-a-section]\"").unwrap();
    assert_eq!(
        cfg.get("a", "key"),
        Some(&ConfigValue::Str("[not-a-section]".into()))
    );
}

#[test]
fn edge_interpolation() {
    // bare value ref keeps the JSON type
    let cfg = Config::from_str("[a]\nw = 96\n[b]\nh = ${a.w}").unwrap();
    assert_eq!(cfg.get("b", "h"), Some(&ConfigValue::Int(96)));
    // ':' == '.' in references
    let cfg = Config::from_str("[a]\nw = 96\n[b]\nh = ${a:w}").unwrap();
    assert_eq!(cfg.get("b", "h"), Some(&ConfigValue::Int(96)));
    // compound strings concatenate; the int is re-dumped
    let cfg = Config::from_str("[a]\nw = 96\n[b]\nh = ${a.w}px").unwrap();
    assert_eq!(cfg.get("b", "h"), Some(&ConfigValue::Str("96px".into())));
    // quoted strings unwrap in compound context
    let cfg = Config::from_str("[a]\np = \"hi\"\n[b]\nq = ${a.p}").unwrap();
    assert_eq!(cfg.get("b", "q"), Some(&ConfigValue::Str("hi".into())));
    // null propagates
    let cfg = Config::from_str("[a]\nn = null\n[b]\nm = ${a.n}").unwrap();
    assert_eq!(cfg.get("b", "m"), Some(&ConfigValue::Null));
    // refs inside lists keep the JSON type of each element
    let cfg = Config::from_str("[a]\nn = null\n[b]\nm = [${a.n}]").unwrap();
    assert_eq!(cfg.get("b", "m"), Some(&ConfigValue::List(vec![ConfigValue::Null])));
    // $$ -> literal $
    let cfg = Config::from_str("[a]\nx = \"costs $$5\"").unwrap();
    assert_eq!(cfg.get("a", "x"), Some(&ConfigValue::Str("costs $5".into())));
    // two-part lookup through dotted section names (parent sections must
    // be declared, exactly like the real config)
    let cfg = Config::from_str(
        "[components]\n[components.tok2vec]\n[components.tok2vec.model]\n[components.tok2vec.model.encode]\nwidth = 96\n[components.tagger]\n[components.tagger.model]\n[components.tagger.model.tok2vec]\nwidth = ${components.tok2vec.model.encode:width}",
    )
    .unwrap();
    assert_eq!(
        cfg.get("components.tagger.model.tok2vec", "width"),
        Some(&ConfigValue::Int(96))
    );
}

#[test]
fn edge_section_references() {
    // 1-part path that is not a key in the same section -> section ref
    let cfg = Config::from_str("[tok2vec]\nwidth = 96\n[upstream]\nsource = ${tok2vec}").unwrap();
    assert_eq!(
        cfg.get("upstream", "source"),
        Some(&ConfigValue::Section("tok2vec".into()))
    );
    // the resolved JSON view expands section refs to the section object
    let resolved = cfg.to_resolved_value().unwrap();
    assert_eq!(
        resolved["upstream"]["source"],
        serde_json::json!({"width": 96})
    );
}

#[test]
fn edge_errors() {
    // values before any section header
    assert!(Config::from_str("a = 1").is_err());
    // duplicate section (strict configparser)
    assert!(Config::from_str("[a]\nk = 1\n[a]\nj = 2").is_err());
    // duplicate key
    assert!(Config::from_str("[a]\nk = 1\nk = 2").is_err());
    // parent section must exist before child
    assert!(Config::from_str("[a.b]\nk = 1").is_err());
    // key/section conflict
    assert!(Config::from_str("[a]\nb = 1\n[a.b]\nc = 2").is_err());
    // missing reference target
    assert!(Config::from_str("[a]\nk = ${missing}").is_err());
    // bare $ is an interpolation syntax error (confection behavior)
    assert!(Config::from_str("[a]\nx = \"100$ total\"").is_err());
    // self-reference exceeds the depth limit
    assert!(Config::from_str("[a]\nk = ${a.k}").is_err());
    // self-reference also resolves as a section ref when consistent... but
    // the depth limit fires first for direct self-cycles
}
