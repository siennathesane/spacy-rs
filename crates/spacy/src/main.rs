//! spacy-rs CLI: load a spaCy model package, run the inference pipeline,
//! emit structured JSON for parity comparison against Python spaCy.
//!
//! Output schema mirrors Doc.to_json conventions with explicit per-token
//! attribute names (see scratch/pipeline/parity.py for the Python side):
//! {
//!   "text": doc.text,
//!   "tokens": [
//!     {"i": 0, "text": "...", "text_with_ws": "...", "whitespace_": " ",
//!      "start": 0, "end": 5,                       // char offsets
//!      "tag_": "UH", "pos_": "INTJ", "lemma_": "hello",
//!      "morph_": "",                               // "_" renders ""
//!      "dep_": "ROOT", "head": 0,                  // head token index
//!      "is_sent_start": true,                      // null when unset
//!      "ent_iob_": "O", "ent_type_": ""}
//!   ],
//!   "ents": [{"start": 24, "end": 34, "label": "PERSON"}],  // char offsets
//!   "sents": [{"start": 0, "end": 12}],                      // char offsets
//!   "cats": {}
//! }
//! Like Doc.to_json, "sents" is omitted when no sentence annotation exists.

use clap::Parser as CliParser;
use spacy_core::{Doc, DocAttr};
use spacy_pipeline::Language;

#[derive(CliParser, Debug)]
#[command(name = "spacy-rs", about = "spaCy inference engine in Rust")]
struct Args {
    /// Path to an installed spaCy model package directory.
    model: String,
    /// Text to process; reads stdin if omitted.
    text: Option<String>,
    /// Print the parsed config as JSON instead of processing text.
    #[arg(long)]
    dump_config: bool,
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), spacy_pipeline::Error> {
    let args = Args::parse();
    let nlp = Language::load_model_dir(&args.model)?;
    if args.dump_config {
        println!("{}", serde_json::to_string_pretty(&nlp.config.to_resolved_value()?)?);
        return Ok(());
    }
    let text = match args.text {
        Some(t) => t,
        None => {
            use std::io::Read;
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    let doc = nlp.pipe(&text)?;
    println!("{}", serde_json::to_string_pretty(&doc_to_json(&doc))?);
    Ok(())
}

/// The parity JSON document (schema in the module docs).
pub fn doc_to_json(doc: &Doc) -> serde_json::Value {
    let tokens: Vec<serde_json::Value> = (0..doc.len())
        .map(|i| {
            let t = doc.token(i);
            serde_json::json!({
                "i": i,
                "text": t.text(),
                "text_with_ws": t.text_with_ws(),
                "whitespace_": t.whitespace_(),
                "start": t.idx(),
                "end": t.idx() + t.text().chars().count(),
                "tag_": t.tag_(),
                "pos_": t.pos_(),
                "lemma_": t.lemma_(),
                "morph_": t.morph_(),
                "dep_": t.dep_(),
                "head": t.head_index(),
                "is_sent_start": t.is_sent_start(),
                "ent_iob_": t.ent_iob_(),
                "ent_type_": t.ent_type_(),
            })
        })
        .collect();

    // ents as char offsets (Doc.to_json convention)
    let ents: Vec<serde_json::Value> = doc
        .ents()
        .iter()
        .map(|ent| {
            let span = doc.span(ent.start, ent.end);
            serde_json::json!({
                "start": span.start_char(),
                "end": span.end_char(),
                "label": doc.vocab.strings.get(ent.label).unwrap_or(""),
            })
        })
        .collect();

    // sents as char offsets; key omitted when sentence boundaries are unset
    // (matches Doc.to_json's has_annotation check)
    let sents: Option<Vec<serde_json::Value>> = if doc.has_annotation(DocAttr::SentStart, false) {
        Some(
            doc.sents()
                .unwrap_or_default()
                .iter()
                .map(|(s, e)| {
                    let span = doc.span(*s, *e);
                    serde_json::json!({
                        "start": span.start_char(),
                        "end": span.end_char(),
                    })
                })
                .collect(),
        )
    } else {
        None
    };

    let mut cats = serde_json::Map::new();
    for (k, v) in &doc.cats {
        cats.insert(
            k.clone(),
            serde_json::Number::from_f64(*v as f64)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
        );
    }

    let mut out = serde_json::Map::new();
    out.insert("text".into(), serde_json::Value::String(doc.text().to_string()));
    out.insert("tokens".into(), serde_json::Value::Array(tokens));
    out.insert("ents".into(), serde_json::Value::Array(ents));
    if let Some(sents) = sents {
        out.insert("sents".into(), serde_json::Value::Array(sents));
    }
    out.insert("cats".into(), serde_json::Value::Object(cats));
    serde_json::Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_to_json_schema_matches_python_conventions() {
        let vocab = spacy_core::Vocab::new();
        let mut doc = spacy_core::Doc::from_words_spaces(&vocab, &["Hello", "world"], &[true, false]);
        doc.tags[0] = doc.vocab.strings.add("UH");
        doc.pos[0] = doc.vocab.strings.add("INTJ");
        doc.lemmas[0] = doc.vocab.strings.add("hello");
        doc.morphs[0] = doc.vocab.strings.add("_"); // renders "" (to_json)
        // sentence boundaries are set before parsing (senter runs before the
        // parser; set_sent_start panics with E043 on a parsed doc otherwise)
        doc.set_sent_start(1, Some(true));
        doc.set_heads_deps(&[0, 0], &[doc.vocab.strings.add("intj"), doc.vocab.strings.add("ROOT")][..])
            .unwrap();
        doc.set_ents(&[(0, 1, doc.vocab.strings.add("ORDINAL"))]);
        let v = doc_to_json(&doc);
        assert_eq!(v["text"], "Hello world");
        let t0 = &v["tokens"][0];
        assert_eq!(t0["i"], 0);
        assert_eq!(t0["text"], "Hello");
        assert_eq!(t0["text_with_ws"], "Hello ");
        assert_eq!(t0["whitespace_"], " ");
        assert_eq!(t0["start"], 0);
        assert_eq!(t0["end"], 5);
        assert_eq!(t0["tag_"], "UH");
        assert_eq!(t0["pos_"], "INTJ");
        assert_eq!(t0["lemma_"], "hello");
        assert_eq!(t0["morph_"], ""); // "_" renders ""
        assert_eq!(t0["head"], 0);
        // token 0 always starts a sentence (doc.pyx constructor)
        assert_eq!(t0["is_sent_start"], serde_json::json!(true));
        assert_eq!(t0["ent_iob_"], "B");
        assert_eq!(t0["ent_type_"], "ORDINAL");
        assert_eq!(v["ents"][0]["start"], 0);
        assert_eq!(v["ents"][0]["end"], 5);
        assert_eq!(v["ents"][0]["label"], "ORDINAL");
        // sents key present; set_heads_deps recomputes sentence starts from
        // the parse (set_children_from_heads), so the doc is one sentence
        let sents = v["sents"].as_array().unwrap();
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0]["start"], 0);
        assert_eq!(sents[0]["end"], 11);
        // cats empty object
        assert_eq!(v["cats"], serde_json::json!({}));
    }
}
