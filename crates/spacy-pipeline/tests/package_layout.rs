//! Package-layout differential tests:
//! - file -> loader-path mapping for the REAL en_core_web_sm directory when
//!   SPACY_MODEL_DIR points at it (skips cleanly otherwise)
//! - component file format parsing from binary fixtures (msgpack containers,
//!   moves files, dir cfg JSON, lookups.bin)

use spacy_pipeline::package::{scan_layout, MovesFile};
use spacy_pipeline::lookups::LemmaTables;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The canonical package layout spec: en_core_web_sm 3.8.0.
/// Every entry: (relative path, loader path description).
fn expected_layout() -> Vec<(&'static str, &'static str)> {
    vec![
        ("meta.json", "meta -> Language.meta (deserialize_meta)"),
        ("config.cfg", "confection Config (Language.from_disk des_config)"),
        ("tokenizer", "tokenizer.pyx to_bytes file -> TokenizerFileState"),
        ("vocab/strings.json", "StringStore::from_strings_json"),
        ("vocab/lookups.bin", "Lookups.from_bytes -> Vocab.lookups (lexeme_norm)"),
        ("vocab/vectors", "Vectors (empty (0,0) npy for sm): skipped"),
        ("vocab/vectors.cfg", "vectors mode JSON: not needed"),
        ("vocab/key2row", "vectors key2row (empty msgpack): skipped"),
        ("attribute_ruler/patterns", "AttributeRuler patterns msgpack (no cfg)"),
        ("lemmatizer/lookups/lookups.bin", "Lemmatizer lookups tables (mode=rule)"),
        ("tagger/cfg", "TrainablePipe cfg JSON (labels, overwrite)"),
        ("tagger/model", "thinc blob -> Layer::from_thinc_bytes"),
        ("parser/cfg", "parser cfg JSON"),
        ("parser/model", "thinc blob"),
        ("parser/moves", "ArcEager moves msgpack"),
        ("ner/cfg", "ner cfg JSON"),
        ("ner/model", "thinc blob"),
        ("ner/moves", "BiluMoore moves msgpack"),
        ("senter/cfg", "senter cfg JSON (component disabled in sm)"),
        ("senter/model", "senter thinc blob (disabled in sm)"),
        ("accuracy.json", "metrics only: not loaded"),
    ]
}

#[test]
fn layout_matches_real_model_dir_when_env_set() {
    let Some(model_dir) = std::env::var_os("SPACY_MODEL_DIR") else {
        eprintln!(
            "skipping: set SPACY_MODEL_DIR to the en_core_web_sm-3.8.0 package dir to run the layout test"
        );
        return;
    };
    let dir = PathBuf::from(model_dir);
    let layout = scan_layout(&dir).expect("scan package dir");

    // every expected file is found and mapped
    for (rel, loader) in expected_layout() {
        let path = dir.join(rel);
        assert!(path.exists(), "expected file missing: {rel} ({loader})");
        let mapped = match rel {
            "meta.json" => layout.meta_json.as_ref(),
            "config.cfg" => layout.config_cfg.as_ref(),
            "tokenizer" => layout.tokenizer_file.as_ref(),
            "vocab/strings.json" => layout.strings_json.as_ref(),
            "vocab/lookups.bin" => layout.vocab_lookups_bin.as_ref(),
            "vocab/vectors" => layout.vocab_vectors.as_ref(),
            "vocab/vectors.cfg" => layout.vocab_vectors_cfg.as_ref(),
            "vocab/key2row" => layout.vocab_key2row.as_ref(),
            "attribute_ruler/patterns" => layout.components.get("attribute_ruler").and_then(|c| c.patterns.as_ref()),
            "lemmatizer/lookups/lookups.bin" => layout.components.get("lemmatizer").and_then(|c| c.lookups_bin.as_ref()),
            "tagger/cfg" => layout.components.get("tagger").and_then(|c| c.cfg.as_ref()),
            "tagger/model" => layout.components.get("tagger").and_then(|c| c.model.as_ref()),
            "parser/cfg" => layout.components.get("parser").and_then(|c| c.cfg.as_ref()),
            "parser/model" => layout.components.get("parser").and_then(|c| c.model.as_ref()),
            "parser/moves" => layout.components.get("parser").and_then(|c| c.moves.as_ref()),
            "ner/cfg" => layout.components.get("ner").and_then(|c| c.cfg.as_ref()),
            "ner/model" => layout.components.get("ner").and_then(|c| c.model.as_ref()),
            "ner/moves" => layout.components.get("ner").and_then(|c| c.moves.as_ref()),
            "senter/cfg" => layout.components.get("senter").and_then(|c| c.cfg.as_ref()),
            "senter/model" => layout.components.get("senter").and_then(|c| c.model.as_ref()),
            "accuracy.json" => None, // deliberately unmapped (spaCy ignores it too)
            other => panic!("unhandled layout entry {other}"),
        };
        if rel != "accuracy.json" {
            assert!(
                mapped.map(|p| p == &path).unwrap_or(false),
                "file {rel} not mapped to its loader path ({loader})"
            );
        }
    }
    // exactly the seven component dirs, and tok2vec present as the shared upstream
    let mut names: Vec<&str> = layout.components.keys().map(|s| s.as_str()).collect();
    names.sort();
    assert_eq!(
        names,
        vec!["attribute_ruler", "lemmatizer", "ner", "parser", "senter", "tagger", "tok2vec"]
    );
    // no patterns/cfg mix-ups: attribute_ruler has NO cfg file, lemmatizer
    // has NO model file
    let ar = &layout.components["attribute_ruler"];
    assert!(ar.cfg.is_none());
    assert!(ar.model.is_none());
    assert!(ar.patterns.is_some());
    let lem = &layout.components["lemmatizer"];
    assert!(lem.lookups_bin.is_some());
    assert!(lem.model.is_none());
    let tok2vec = &layout.components["tok2vec"];
    assert!(tok2vec.model.is_some());
}

// ------------------------- component file formats from binary fixtures

#[test]
fn parses_attribute_ruler_patterns_fixture() {
    let data = std::fs::read(fixture("attribute_ruler_patterns.msgpack")).unwrap();
    let ruler = spacy_pipeline::attributeruler::AttributeRuler::from_bytes("attribute_ruler", &data)
        .expect("parse patterns");
    assert_eq!(ruler.rules.len(), 179);
    // first rule: TAG _SP -> POS SPACE, MORPH "_" (renders "")
    let first = &ruler.rules[0];
    assert_eq!(first.index, 0);
    assert_eq!(first.alternatives.len(), 1);
    assert_eq!(first.alternatives[0].len(), 1);
    assert_eq!(first.attrs.len(), 2);
    // spot-check operators used by the package: IN / NOT_IN / REGEX exist
    let dump = format!("{ruler:?}");
    assert!(dump.contains("In(") || dump.contains("NotIn") || dump.contains("Regex"));
    // the DEP attr occurs in 13 rules, IS_SPACE in 3
    let dep_rules = ruler
        .rules
        .iter()
        .filter(|r| r.alternatives.iter().any(|a| a.iter().any(|p| format!("{p:?}").contains("Dep"))))
        .count();
    assert_eq!(dep_rules, 13);
}

#[test]
fn parses_lemmatizer_lookups_fixture() {
    let data = std::fs::read(fixture("lemmatizer_lookups.bin")).unwrap();
    let tables = LemmaTables::from_bytes(&data).expect("parse lookups.bin");
    assert_eq!(
        tables.table_names,
        vec!["lemma_rules", "lemma_exc", "lemma_index"]
    );
    // 5 POS rule tables (noun, verb, adj, ... by hash), 4 exc/index tables
    assert_eq!(tables.rules.len(), 5);
    assert_eq!(tables.exc.len(), 4);
    assert_eq!(tables.index.len(), 4);
    assert!(tables.lookup.is_empty());
    // noun rules start with the classic suffix rules
    // POS hashes resolved via the Python-dumped string_hashes fixture
    let hashes: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("string_hashes.json")).unwrap())
            .unwrap();
    let noun = hashes["noun"].as_u64().unwrap();
    let noun_rules = tables.rules.get(&noun).expect("noun rules");
    assert_eq!(noun_rules[0], ("s".to_string(), "".to_string()));
    assert_eq!(noun_rules[1], ("ses".to_string(), "s".to_string()));
    assert!(noun_rules.len() > 5);
}

#[test]
fn parses_moves_fixtures() {
    let parser_moves = MovesFile::from_bytes(&std::fs::read(fixture("parser_moves.msgpack")).unwrap())
        .expect("parser moves");
    // classes: 0 SHIFT, 1 REDUCE, 2 LEFT, 3 RIGHT, 4 BREAK(ROOT)
    let obj = parser_moves.moves.as_object().unwrap();
    assert_eq!(
        obj.keys().cloned().collect::<Vec<_>>(),
        vec!["0", "1", "2", "3", "4"]
    );
    assert_eq!(obj["4"].as_object().unwrap()["ROOT"].as_i64(), Some(111664));
    assert_eq!(parser_moves.cfg.get("neg_key"), Some(&serde_json::Value::Null));

    let ner_moves = MovesFile::from_bytes(&std::fs::read(fixture("ner_moves.msgpack")).unwrap())
        .expect("ner moves");
    let obj = ner_moves.moves.as_object().unwrap();
    assert_eq!(obj.len(), 6);
    assert_eq!(obj["2"].as_object().unwrap()["ORG"].as_i64().is_some(), true);
}

#[test]
fn parses_component_cfg_fixtures() {
    let tagger: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tagger_cfg.json")).unwrap()).unwrap();
    let labels: Vec<&str> = tagger["labels"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(labels.first(), Some(&"$"));
    assert_eq!(labels.last(), Some(&"``"));
    assert_eq!(labels.len(), 50);
    assert_eq!(tagger["overwrite"], serde_json::json!(false));
    assert_eq!(tagger["neg_prefix"], serde_json::json!("!"));
    assert_eq!(tagger["label_smoothing"], serde_json::json!(0.0));

    let parser: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("parser_cfg.json")).unwrap()).unwrap();
    assert_eq!(parser["moves"], serde_json::Value::Null);
    assert_eq!(parser["update_with_oracle_cut_size"], serde_json::json!(100));

    let ner: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("ner_cfg.json")).unwrap()).unwrap();
    assert_eq!(ner["moves"], serde_json::Value::Null);

    let senter: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("senter_cfg.json")).unwrap()).unwrap();
    assert_eq!(senter["overwrite"], serde_json::json!(false));
}

#[test]
fn parses_meta_fixture() {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["lang"], "en");
    assert_eq!(meta["name"], "core_web_sm");
    assert_eq!(meta["version"], "3.8.0");
    // meta pipeline excludes the disabled senter; components include it
    let pipeline: Vec<&str> = meta["pipeline"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(pipeline, vec!["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner"]);
    let components: Vec<&str> = meta["components"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert!(components.contains(&"senter"));
}
