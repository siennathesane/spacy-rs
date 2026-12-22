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
//! Like Doc.to_json, "sents" is omitted when no sentence annotation exists;
//! ents carry "kb_id" only when the entity linker set one (entity-linker
//! parity; Doc.to_json itself never emits it).
//!
//! Modes:
//! - legacy positional (kept for the parity scripts): `spacy-rs <model>
//!   [text]` (+ `--dump-config`) — one text through Language::pipe.
//! - `pipe`: read texts/JSONL from stdin, batch through Language::pipe_batch
//!   (batch_size from the model config or --batch-size), emit one JSON doc
//!   per line in input order.
//! - `evaluate <model> <gold.spacy>`: score the pipeline against a .spacy
//!   DocBin gold corpus (Language::evaluate) -> JSON scores.
//! - `explain <model-or-lang> [text]`: tokenizer.explain — one TSV row per
//!   token: pattern, start/end char offsets, token text.

use clap::Parser as CliParser;
use spacy_core::{Doc, DocAttr};
use spacy_pipeline::Language;

/// Subcommand-mode parser (`spacy-rs pipe|evaluate|explain ...`).
#[derive(CliParser, Debug)]
#[command(name = "spacy-rs", about = "spaCy inference engine in Rust")]
struct SubArgs {
    #[command(subcommand)]
    cmd: Cmd,
}

/// Legacy-mode parser (parity scripts): `spacy-rs <model> [text]
/// [--dump-config]` — one text through Language::pipe.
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

#[derive(CliParser, Debug)]
enum Cmd {
    /// Process texts/JSONL from stdin through the pipeline in batches.
    Pipe {
        /// Path to an installed spaCy model package directory.
        model: String,
        /// Batch size (default: the model's [nlp] batch_size).
        #[arg(long)]
        batch_size: Option<usize>,
        /// Disable the named component(s) for this run (comma-separated).
        #[arg(long, value_delimiter = ',')]
        disable: Vec<String>,
    },
    /// Score the pipeline against a .spacy DocBin gold corpus.
    Evaluate {
        /// Path to an installed spaCy model package directory.
        model: String,
        /// Path to the gold .spacy file (DocBin, e.g. built by
        /// `nlp.pipe` + DocBin.add on the Python side).
        gold: String,
        /// Batch size (default: the model's [nlp] batch_size).
        #[arg(long)]
        batch_size: Option<usize>,
    },
    /// Tokenizer.explain: which tokenizer rule produced each token.
    Explain {
        /// Model package directory OR a language code (spacy.blank(lang)
        /// tokenizer rules; "en", "de", ...).
        source: String,
        /// Text to explain; reads stdin if omitted.
        text: Option<String>,
    },
}

fn main() -> std::process::ExitCode {
    // Legacy positional mode: first arg is not a subcommand name. clap
    // cannot mix an optional positional with optional subcommands safely,
    // so the legacy form (used by the scratch parity scripts) dispatches
    // manually.
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let is_sub = matches!(argv.first().map(String::as_str), Some("pipe") | Some("evaluate") | Some("explain"));
    match run(is_sub) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(is_sub: bool) -> Result<(), spacy_pipeline::Error> {
    if is_sub {
        match SubArgs::parse().cmd {
            Cmd::Pipe {
                model,
                batch_size,
                disable,
            } => run_pipe(&model, batch_size, &disable),
            Cmd::Evaluate {
                model,
                gold,
                batch_size,
            } => run_evaluate(&model, &gold, batch_size),
            Cmd::Explain { source, text } => run_explain(&source, text.as_deref()),
        }
    } else {
        let args = Args::parse();
        let nlp = Language::load_model_dir(&args.model)?;
        if args.dump_config {
            println!(
                "{}",
                serde_json::to_string_pretty(&nlp.config.to_resolved_value()?)?
            );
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
}

/// `pipe` subcommand: stdin lines (JSON objects with a "text" field, or
/// plain text lines) batch through Language::pipe_batch; one parity JSON
/// document per line, in input order.
fn run_pipe(model: &str, batch_size: Option<usize>, disable: &[String]) -> Result<(), spacy_pipeline::Error> {
    let mut nlp = Language::load_model_dir(model)?;
    for name in disable {
        nlp.disable_pipe(name)?;
    }
    use std::io::{BufRead, Write as IoWrite};
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    let mut texts: Vec<String> = Vec::new();
    let flush_batch = |texts: &[String], out: &mut std::io::BufWriter<std::io::Stdout>| -> Result<(), spacy_pipeline::Error> {
        if texts.is_empty() {
            return Ok(());
        }
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        for doc in nlp.pipe_batch(&refs, batch_size)? {
            serde_json::to_writer(&mut *out, &doc_to_json(&doc))?;
            writeln!(out)?;
        }
        Ok(())
    };
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        // JSONL {"text": ...} when the line parses as an object with a
        // string "text"; otherwise the line IS the text.
        let text: Option<String> = serde_json::from_str::<serde_json::Value>(&line)
            .ok()
            .and_then(|v| v.get("text").and_then(|t| t.as_str()).map(String::from));
        texts.push(text.unwrap_or(line));
    }
    flush_batch(&texts, &mut out)?;
    out.flush()?;
    Ok(())
}

/// `evaluate` subcommand: load the gold .spacy DocBin, run the pipeline over
/// its docs' texts, print the Scorer JSON (token_acc...ents_per_type,
/// speed).
fn run_evaluate(model: &str, gold: &str, batch_size: Option<usize>) -> Result<(), spacy_pipeline::Error> {
    let nlp = Language::load_model_dir(model)?;
    let bin = spacy_core::DocBin::from_disk(gold).map_err(|e| spacy_pipeline::Error::Score(e.to_string()))?;
    let gold_docs = bin
        .get_docs(&nlp.vocab)
        .map_err(|e| spacy_pipeline::Error::Score(e.to_string()))?;
    if gold_docs.is_empty() {
        return Err(spacy_pipeline::Error::Score(format!(
            "gold corpus '{gold}' contains no docs"
        )));
    }
    let scores = nlp.evaluate(&gold_docs, batch_size)?;
    println!("{}", serde_json::to_string_pretty(&scores)?);
    Ok(())
}

/// `explain` subcommand: tokenizer.explain over a model package (its
/// serialized tokenizer rules) or a language code (the language's embedded
/// rules, the spacy.blank(code) tokenizer). Prints one TSV row per token:
/// pattern, start/end char offsets (real offsets into the text), token text.
fn run_explain(source: &str, text: Option<&str>) -> Result<(), spacy_pipeline::Error> {
    use std::io::Read;
    let text = match text {
        Some(t) => t.to_string(),
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    // Language code first (model dirs are paths); a short arg that is not
    // an existing path is treated as a lang code (E001-style unknown codes
    // surface from the rules registry).
    let is_lang = source.len() <= 8 && !std::path::Path::new(source).exists();
    let tokenizer = if is_lang {
        // Vocab::new() already returns Arc<Vocab>
        let rules = spacy_tokenizer::lang::try_rules(source).map_err(spacy_pipeline::Error::from)?;
        spacy_tokenizer::Tokenizer::new(spacy_core::Vocab::new(), rules)
    } else {
        let nlp = Language::load_model_dir(source)?;
        if nlp.tok_route == spacy_pipeline::TokRoute::ZhChar {
            return Err(spacy_pipeline::Error::Unsupported(
                "explain: zh models use the char-segmenter tokenizer (ChineseTokenizer), \
                 which has no rule-based explain"
                    .into(),
            ));
        }
        // the loaded tokenizer owns its vocab-backed rules; borrow out
        let (pattern_tokens, offsets) = explain_rows(&nlp, &text)?;
        print_rows(&pattern_tokens, &offsets);
        return Ok(());
    };
    let (pattern_tokens, offsets) = explain_tokens(&tokenizer, &text)?;
    print_rows(&pattern_tokens, &offsets);
    Ok(())
}

fn print_rows(pattern_tokens: &[(String, String)], offsets: &[(usize, usize)]) {
    use std::io::Write as _;
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for ((pattern, token), (start, end)) in pattern_tokens.iter().zip(offsets) {
        writeln!(out, "{pattern}\t{start}\t{end}\t{token}").expect("stdout write");
    }
}

/// Compute real char offsets for the explained tokens by sequential search
/// (every explained token is a substring of the text, in text order — the
/// prefix/infix/suffix peeling preserves order within each whitespace
/// substring and substrings follow text order).
fn sequential_offsets<'a>(tokens: &[&'a str], text: &'a str) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut pos = 0usize;
    for token in tokens {
        let byte_start = text[pos..].find(token).unwrap_or(0) + pos;
        let byte_end = byte_start + token.len();
        out.push((
            text[..byte_start].chars().count(),
            text[..byte_end].chars().count(),
        ));
        pos = byte_end;
    }
    out
}

// ---------------------------------------------------------------------------
// tokenizer.explain (port of spacy/tokenizer.pyx `explain`)
// ---------------------------------------------------------------------------

/// Python `str.split()` (whitespace runs, empties dropped) with the U+001C
/// -U+001F isspace difference handled like the tokenizer crate's py_isspace.
fn py_split(text: &str) -> Vec<&str> {
    let is_space = |c: char| spacy_tokenizer::py_isspace(c);
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if is_space(c) {
            if let Some(s) = start.take() {
                out.push(&text[s..i]);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out
}

/// `util.filter_spans`: keep the longest non-overlapping spans, earliest
/// start winning ties.
fn filter_spans(spans: &[(usize, usize, String)]) -> Vec<(usize, usize, String)> {
    // sort by (length desc, start asc)
    let mut sorted: Vec<(usize, usize, String)> = spans.to_vec();
    sorted.sort_by(|a, b| {
        (b.1 - b.0, a.0).cmp(&(a.1 - a.0, b.0))
    });
    let mut result = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for span in sorted {
        if !seen.contains(&span.0) && !seen.contains(&(span.1 - 1)) {
            result.push(span.clone());
            for t in span.0..span.1 {
                seen.insert(t);
            }
        }
    }
    result
}

use std::collections::HashSet;

/// The explain pass over a rules tokenizer: the whitespace-substring loop
/// (special cases, prefix/suffix peeling, token_match/url_match, infix
/// splitting) followed by the special-matcher replacement stage
/// (special_phrases matches, filter_spans, SPECIAL-n substitution with the
/// text-equality guard). Returns (pattern, token_text) pairs.
/// `re.find(s)` with the error mapped into the flat pipeline Error.
fn re_find<'a>(
    re: &fancy_regex::Regex,
    s: &'a str,
) -> Result<Option<fancy_regex::Match<'a>>, spacy_pipeline::Error> {
    re.find(s)
        .map_err(|e| spacy_pipeline::Error::Unsupported(format!("explain regex: {e}")))
}

/// All `re.finditer(s)` spans with the error mapped.
fn re_find_iter(
    re: &fancy_regex::Regex,
    s: &str,
) -> Result<Vec<(usize, usize)>, spacy_pipeline::Error> {
    let mut out = Vec::new();
    for m in re.find_iter(s) {
        let m = m.map_err(|e| spacy_pipeline::Error::Unsupported(format!("explain regex: {e}")))?;
        out.push((m.start(), m.end()));
    }
    Ok(out)
}

fn explain_tokens(
    tokenizer: &spacy_tokenizer::Tokenizer,
    text: &str,
) -> Result<(Vec<(String, String)>, Vec<(usize, usize)>), spacy_pipeline::Error> {
    // Python substitutes `re.compile("a^")` for unset regexes (never matches)
    let never = fancy_regex::Regex::new("a^").expect("never-matching regex");
    let prefix_re = tokenizer.prefix_re.as_ref().unwrap_or(&never);
    let suffix_re = tokenizer.suffix_re.as_ref().unwrap_or(&never);
    let infix_re = tokenizer.infix_re.as_ref().unwrap_or(&never);
    let token_match = tokenizer.token_match.as_ref().unwrap_or(&never);
    let url_match = tokenizer.url_match.as_ref().unwrap_or(&never);

    let special_cases: HashSet<&str> = tokenizer.exceptions.keys().map(|s| s.as_str()).collect();

    let mut tokens: Vec<(String, String)> = Vec::new();
    for substring in py_split(text) {
        let mut substring: &str = substring;
        let mut suffixes: Vec<(String, String)> = Vec::new();
        if special_cases.contains(&substring) {
            push_special(tokenizer, substring, &mut tokens);
            continue;
        }
        // while prefix_search(substring) or suffix_search(substring):
        loop {
            let prefix_hit = re_find(prefix_re, substring)?.is_some();
            let suffix_hit = re_find(suffix_re, substring)?.is_some();
            if !prefix_hit && !suffix_hit {
                break;
            }
            if re_find(token_match, substring)?.is_some() {
                tokens.push(("TOKEN_MATCH".into(), substring.to_string()));
                substring = "";
                break;
            }
            if special_cases.contains(&substring) {
                push_special(tokenizer, substring, &mut tokens);
                substring = "";
                break;
            }
            if let Some(m) = re_find(prefix_re, substring)? {
                let split = m.end();
                if split == 0 {
                    break;
                }
                tokens.push(("PREFIX".into(), substring[..split].to_string()));
                substring = &substring[split..];
                if special_cases.contains(&substring) {
                    // Python `continue` inside the while: re-check the loop
                    // condition WITHOUT the suffix branch first
                    continue;
                }
            }
            if let Some(m) = re_find(suffix_re, substring)? {
                let split = m.start();
                if split == substring.len() {
                    break;
                }
                suffixes.push(("SUFFIX".into(), substring[split..].to_string()));
                substring = &substring[..split];
            }
        }
        if !substring.is_empty() {
            if re_find(token_match, substring)?.is_some() {
                tokens.push(("TOKEN_MATCH".into(), substring.to_string()));
            } else if re_find(url_match, substring)?.is_some() {
                tokens.push(("URL_MATCH".into(), substring.to_string()));
            } else if special_cases.contains(&substring) {
                push_special(tokenizer, substring, &mut tokens);
            } else {
                let infixes = re_find_iter(infix_re, substring)?;
                if !infixes.is_empty() {
                    let mut offset = 0usize;
                    for (ms, me) in &infixes {
                        if offset == 0 && *ms == 0 {
                            continue;
                        }
                        if !substring[offset..*ms].is_empty() {
                            tokens.push(("TOKEN".into(), substring[offset..*ms].to_string()));
                        }
                        if !substring[*ms..*me].is_empty() {
                            tokens.push(("INFIX".into(), substring[*ms..*me].to_string()));
                        }
                        offset = *me;
                    }
                    if !substring[offset..].is_empty() {
                        tokens.push(("TOKEN".into(), substring[offset..].to_string()));
                    }
                } else {
                    tokens.push(("TOKEN".into(), substring.to_string()));
                }
            }
        }
        tokens.extend(suffixes.into_iter().rev());
    }

    // special-matcher stage: phrase matches over the token texts, longest
    // non-overlapping kept, matched runs replaced by their exception ORTHs
    let words: Vec<String> = tokens.iter().map(|(_, w)| w.clone()).collect();
    let words_ref: Vec<&str> = words.iter().map(|w| w.as_str()).collect();
    let (aligned, _spaces) =
        spacy_tokenizer::lang::zh::get_words_spaces(&words_ref, text).map_err(spacy_pipeline::Error::from)?;
    // aligned words may carry inserted whitespace gap pieces; the
    // non-whitespace ones align 1:1 with the token list (see explain docs)
    let t_words: Vec<&str> = aligned
        .iter()
        .copied()
        .filter(|w| !(w.chars().all(spacy_tokenizer::py_isspace) && !w.is_empty()))
        .collect();
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    for (rule, phrase) in &tokenizer.special_phrases {
        if phrase.is_empty() || phrase.len() > t_words.len() {
            continue;
        }
        for start in 0..=(t_words.len() - phrase.len()) {
            if t_words[start..start + phrase.len()].iter().zip(phrase).all(|(a, b)| a == b) {
                spans.push((start, start + phrase.len(), rule.clone()));
            }
        }
    }
    let kept = filter_spans(&spans);
    let by_start: std::collections::HashMap<usize, (usize, usize, String)> =
        kept.into_iter().map(|s| (s.0, s)).collect();
    let mut final_tokens: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if let Some((start, end, rule)) = by_start.get(&i) {
            let exc: Vec<String> = tokenizer
                .exceptions
                .get(rule)
                .map(|e| e.orths.clone())
                .unwrap_or_default();
            // the phrase matcher can overmatch for tokens separated by
            // spaces in the text but not in the rule; keep the original
            // tokens when the texts aren't identical
            if t_words[*start..*end].concat() != exc.concat() {
                final_tokens.push(tokens[i].clone());
                i += 1;
            } else {
                for (j, orth) in exc.iter().enumerate() {
                    final_tokens.push((format!("SPECIAL-{}", j + 1), orth.clone()));
                }
                i = *end;
            }
        } else {
            final_tokens.push(tokens[i].clone());
            i += 1;
        }
    }
    let token_texts: Vec<&str> = final_tokens.iter().map(|(_, w)| w.as_str()).collect();
    let offsets = sequential_offsets(&token_texts, text);
    Ok((final_tokens, offsets))
}

fn push_special(tokenizer: &spacy_tokenizer::Tokenizer, rule: &str, out: &mut Vec<(String, String)>) {
    if let Some(exc) = tokenizer.exceptions.get(rule) {
        for (i, orth) in exc.orths.iter().enumerate() {
            out.push((format!("SPECIAL-{}", i + 1), orth.clone()));
        }
    }
}

/// Explain over a loaded model (borrowed tokenizer; same algorithm).
fn explain_rows(
    nlp: &Language,
    text: &str,
) -> Result<(Vec<(String, String)>, Vec<(usize, usize)>), spacy_pipeline::Error> {
    explain_tokens(&nlp.tokenizer, text)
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

    // ents as char offsets (Doc.to_json convention); kb_id mirrors
    // span.kb_id_ (the start token's ent_kb_id, set by entity_linker) and
    // is emitted ONLY when set — Doc.to_json itself never carries the key
    let ents: Vec<serde_json::Value> = doc
        .ents()
        .iter()
        .map(|ent| {
            let span = doc.span(ent.start, ent.end);
            let mut obj = serde_json::Map::new();
            obj.insert(
                "start".into(),
                serde_json::json!(span.start_char()),
            );
            obj.insert("end".into(), serde_json::json!(span.end_char()));
            obj.insert(
                "label".into(),
                serde_json::json!(doc.vocab.strings.get(ent.label).unwrap_or("")),
            );
            let kb_id = doc.vocab.strings.get(ent.kb_id).unwrap_or("");
            if !kb_id.is_empty() {
                obj.insert("kb_id".into(), serde_json::json!(kb_id));
            }
            serde_json::Value::Object(obj)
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
        // entity_linker writes token.ent_kb_id; doc.ents carries it through
        // (Ent.kb_id = the start token's ent_kb_id); the key is emitted only
        // when set (Doc.to_json parity for pipelines without the linker)
        doc.set_ent_kb_id(0, doc.vocab.strings.add("Q42"));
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
        assert_eq!(v["ents"][0]["kb_id"], "Q42");
        // sents key present; set_heads_deps recomputes sentence starts from
        // the parse (set_children_from_heads), so the doc is one sentence
        let sents = v["sents"].as_array().unwrap();
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0]["start"], 0);
        assert_eq!(sents[0]["end"], 11);
        // cats empty object
        assert_eq!(v["cats"], serde_json::json!({}));

        // without the linker, ents carry no kb_id key (Doc.to_json parity)
        let mut doc2 = spacy_core::Doc::from_words_spaces(&vocab, &["Hello"], &[false]);
        doc2.set_ents(&[(0, 1, doc2.vocab.strings.add("ORDINAL"))]);
        let v2 = doc_to_json(&doc2);
        assert!(v2["ents"][0].get("kb_id").is_none());
    }

    #[test]
    fn explain_matches_python_output() {
        // the explain token sequence must match tokenizer.explain exactly
        // (differential-checked against the vendored spaCy in
        // scratch/final/diff_explain.py); spot-check the mechanics here
        let rules = spacy_tokenizer::lang::try_rules("en").expect("en rules");
        let tokenizer = spacy_tokenizer::Tokenizer::new(spacy_core::Vocab::new(), rules);
        let (tokens, _) =
            explain_tokens(&tokenizer, "I can't believe it's not butter! Y'all won't regret it.")
                .expect("explain");
        let want: Vec<(&str, &str)> = vec![
            ("TOKEN", "I"),
            ("SPECIAL-1", "ca"),
            ("SPECIAL-2", "n't"),
            ("TOKEN", "believe"),
            ("SPECIAL-1", "it"),
            ("SPECIAL-2", "'s"),
            ("TOKEN", "not"),
            ("TOKEN", "butter"),
            ("SUFFIX", "!"),
            ("TOKEN", "Y'all"),
            ("SPECIAL-1", "wo"),
            ("SPECIAL-2", "n't"),
            ("TOKEN", "regret"),
            ("TOKEN", "it"),
            ("SUFFIX", "."),
        ];
        assert_eq!(tokens.len(), want.len());
        for (got, (pattern, text)) in tokens.iter().zip(&want) {
            assert_eq!((got.0.as_str(), got.1.as_str()), (*pattern, *text));
        }
    }
}
