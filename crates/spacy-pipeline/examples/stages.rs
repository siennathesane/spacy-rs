//! Stage-by-stage pipeline dump for parity triage. Mirrors Language::pipe's
//! component loop, printing a per-stage summary after each component.
//!
//!   cargo run -p spacy-pipeline --example stages -- <model-dir> <text>
//!
//! Output lines (tab separated) are diffed against /tmp/pystages.py.
use spacy_pipeline::{nn_seam, Component, Language};
use spacy_strings::HashT;

fn tensor_fp(t: &ndarray::Array2<f32>, label: &str) {
    // per-token L2 norm + row checksum: a cheap but discriminating fingerprint
    let mut norms: Vec<String> = Vec::with_capacity(t.nrows());
    for r in t.rows() {
        let mut sq = 0.0f64;
        let mut sum = 0.0f32;
        for &v in r.iter() {
            sq += (v as f64) * (v as f64);
            sum += v;
        }
        norms.push(format!("{:.4}/{:.4}", sq.sqrt(), sum));
    }
    println!("TENSOR\t{}\t{}", label, norms.join(","));
}

fn s(doc: &spacy_core::Doc, h: HashT) -> &str {
    doc.vocab.strings.get(h).unwrap_or("")
}

/// SPACY_RS_SIM_FLORET=1: replace every hydrated StaticVectors table with a
/// default-mode shim table whose rows are the floret vectors of THIS doc's
/// tokens (the spacy-nn forward lacks the floret get_batch branch; this
/// simulation proves the floret values are the only remaining divergence).
fn simulate_floret(nlp: &mut Language, doc: &spacy_core::Doc) {
    use spacy_vectors::Vectors;
    let real = nlp.vocab.vectors.as_ref().expect("vectors table");
    if real.mode != spacy_vectors::Mode::Floret {
        return;
    }
    // distinct orth ids of this doc, with their strings
    let mut ids: Vec<u64> = doc.words.clone();
    ids.sort_unstable();
    ids.dedup();
    let strings: Vec<String> = ids
        .iter()
        .map(|&h| nlp.vocab.strings.get(h).unwrap_or("").to_string())
        .collect();
    let refs: Vec<&str> = strings.iter().map(|s| s.as_str()).collect();
    let vecs = spacy_vectors::floret::get_batch_floret(
        &real.data,
        &refs,
        &real.bow,
        &real.eow,
        real.minn,
        real.maxn,
        real.hash_seed,
        real.hash_count,
    )
    .expect("floret batch");
    let mut shim = Vectors::new((ids.len(), vecs.ncols()));
    shim.data = vecs;
    for (i, &id) in ids.iter().enumerate() {
        shim.add(id, None, Some(i as u64)).expect("add");
    }
    let shim = std::sync::Arc::new(shim);
    let n_cols = |layer: &spacy_nn::Layer| {
        crate::nn_seam::feature_columns(layer).unwrap_or_default().len()
    };
    for comp in nlp.pipeline.iter_mut() {
        match comp {
            Component::Tok2Vec(t) => {
                let cols = n_cols(&t.model);
                spacy_nn::Layer::set_static_vectors(
                    std::sync::Arc::make_mut(&mut t.model),
                    shim.clone(),
                    cols,
                );
            }
            Component::Senter(s) => {
                let cols = n_cols(&s.model);
                spacy_nn::Layer::set_static_vectors(
                    std::sync::Arc::make_mut(&mut s.model),
                    shim.clone(),
                    cols,
                );
            }
            Component::Ner(n) => {
                if let Some(tv) = n.model.as_mut().and_then(|m| m.tok2vec.as_mut()) {
                    let cols = n_cols(tv);
                    spacy_nn::Layer::set_static_vectors(
                        std::sync::Arc::make_mut(tv),
                        shim.clone(),
                        cols,
                    );
                }
            }
            Component::Parser(p) => {
                if let Some(m) = p.model.as_mut() {
                    if let Some(tv) = m.tok2vec.as_mut() {
                        let cols = n_cols(tv);
                        spacy_nn::Layer::set_static_vectors(
                            std::sync::Arc::make_mut(tv),
                            shim.clone(),
                            cols,
                        );
                    }
                }
            }
            _ => {}
        }
    }
    for layer in nlp.upstreams.values_mut() {
        let cols = n_cols(layer);
        spacy_nn::Layer::set_static_vectors(
            std::sync::Arc::make_mut(layer),
            shim.clone(),
            cols,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: stages <model-dir> <text>");
        std::process::exit(2);
    }
    let model_dir = &args[1];
    let text = args[2..].join(" ");
    let mut nlp = Language::load_model_dir(model_dir).expect("load");
    // floret triage: SPACY_RS_FLORET_KEYS="a,b,c" dumps vectors.get_batch rows
    if let Some(keys) = std::env::var_os("SPACY_RS_FLORET_KEYS") {
        let keys_string = keys.to_string_lossy().into_owned();
        let keys: Vec<&str> = keys_string.split(',').collect();
        let ids: Vec<u64> = keys
            .iter()
            .map(|k| spacy_strings::get_string_id(k))
            .collect();
        // standalone table WITH strings.json (the model loader excludes
        // strings — the vocab owns the store; this path needs as_string)
        let mut vectors = spacy_vectors::Vectors::new((0, 0));
        let vocab_dir = std::path::Path::new(model_dir).join("vocab");
        vectors.from_disk(&vocab_dir, &[]).expect("vectors from_disk");
        // Python: vectors.strings aliases vocab.strings and the caller adds
        // every key string first; mirror that (StringStore::add is
        // internally synchronized).
        if let Some(store) = &vectors.strings {
            for k in &keys {
                store.add(k);
            }
        }
        let batch = vectors.get_batch(&ids).expect("get_batch");        for (k, row) in keys.iter().zip(batch.rows()) {
            let vals: Vec<String> = row.iter().map(|v| format!("{v:.6}")).collect();
            println!("VEC\t{k}\t{}", vals.join(","));
        }
        return;
    }
    let mut doc = match nlp.tok_route {
        spacy_pipeline::TokRoute::ZhChar => {
            spacy_tokenizer::lang::zh::tokenize(&nlp.vocab, &text).expect("zh tokenize")
        }
        spacy_pipeline::TokRoute::Standard => nlp.tokenizer.tokenize(&text),
    };
    if std::env::var_os("SPACY_RS_SIM_FLORET").is_some() {
        simulate_floret(&mut nlp, &doc);
    }
    let words: Vec<&str> = (0..doc.len()).map(|i| doc.word(i)).collect();
    println!("WORDS\t{}", words.join("|"));
    let mut shared_tokvecs: Option<ndarray::Array2<f32>> = None;
    for (name, comp) in nlp.pipeline_names.iter().zip(&nlp.pipeline) {
        match comp {
            Component::Tok2Vec(t) => {
                let tensor = nn_seam::encode_docs(&t.model, &doc).expect("tok2vec");
                if doc.len() > 0 {
                    tensor_fp(&tensor, name);
                }
                *t.cache.lock().expect("cache") = Some(tensor.clone());
                shared_tokvecs = Some(tensor);
                println!("STAGE\t{}\ttok2vec done", name);
            }
            Component::Transformer(_) => unreachable!("trf not exercised here"),
            Component::Tagger(t) => {
                let layer = t.model.as_deref().expect("tagger model");
                let input = match shared_tokvecs.as_ref() {
                    Some(tv) => spacy_nn::Input::Array2(tv.clone()),
                    None => {
                        let columns = nn_seam::columns_for(layer).expect("columns");
                        spacy_nn::Input::ListInts2(vec![
                            nn_seam::feature_ids(&doc, &columns).expect("feats")
                        ])
                    }
                };
                let scores =
                    nn_seam::single_doc_scores(layer.forward(&input).expect("forward")).expect("scores");
                let mut sums: Vec<f32> = vec![0.0; scores.ncols()];
                for row in scores.rows() {
                    for (j, &v) in row.iter().enumerate() {
                        sums[j] += v;
                    }
                }
                if doc.len() > 0 {
                    println!(
                        "SCORES\t{}\t{}",
                        name,
                        sums.iter().map(|v| format!("{:.3}", v)).collect::<Vec<_>>().join(",")
                    );
                }
                t.tag_with_scores(&mut doc, &scores).expect("tag");
                let tags: Vec<&str> = (0..doc.len()).map(|i| s(&doc, doc.tags[i])).collect();
                println!("TAGS\t{}\t{}", name, tags.join("|"));
            }
            Component::Morphologizer(m) => {
                if m.is_listener() {
                    let tv = shared_tokvecs.as_ref().expect("tokvecs");
                    let scores = m.scores_from_tensor(tv).expect("scores");
                    m.process_with_scores(&mut doc, &scores).expect("morph");
                } else {
                    spacy_pipeline::Pipe::process(m, &mut doc).expect("morph");
                }
                let pos: Vec<&str> = (0..doc.len()).map(|i| s(&doc, doc.pos[i])).collect();
                let morphs: Vec<String> = (0..doc.len())
                    .map(|i| {
                        // mirror to_json: "_" renders "" (empty morph string)
                        match s(&doc, doc.morphs[i]) {
                            "_" | "" => String::new(),
                            m => m.to_string(),
                        }
                    })
                    .collect();
                println!("POS\t{}\t{}", name, pos.join("|"));
                println!("MORPH\t{}\t{}", name, morphs.join("|"));
            }
            Component::EditTreeLemmatizer(l) => {
                if l.is_listener() {
                    let tv = shared_tokvecs.as_ref().expect("tokvecs");
                    let guesses = l.guesses_from_tensor(&doc, tv).expect("guesses");
                    l.set_annotations(&mut doc, &guesses).expect("set");
                } else {
                    spacy_pipeline::Pipe::process(l, &mut doc).expect("lemma");
                }
                let lemmas: Vec<&str> = (0..doc.len()).map(|i| s(&doc, doc.lemmas[i])).collect();
                println!("LEMMA\t{}\t{}", name, lemmas.join("|"));
            }
            Component::Senter(s) => {
                if s.is_listener() {
                    let tv = shared_tokvecs.as_ref().expect("tokvecs");
                    s.process_with_tensor(&mut doc, tv).expect("senter");
                } else {
                    spacy_pipeline::Pipe::process(s, &mut doc).expect("senter");
                }
                let starts: Vec<bool> = (0..doc.len())
                    .map(|i| doc.is_sent_start(i).unwrap_or(false))
                    .collect();
                println!("SENTS\t{}\t{}", name, format_bools(&starts));
            }
            Component::Parser(p) => {
                let model = p.model.as_ref().expect("parser model");
                let tokvecs = nlp
                    .transition_tokvecs(&doc, name, model)
                    .expect("tokvecs");
                let lower = spacy_pipeline::lower_affine(model).expect("lower");
                let maxout = model.n_p >= 2;
                let relu = model.n_p < 2 && model.upper_w.is_none();
                p.parse_greedy_with_scores(&mut doc, |live: &[&spacy_syntax::State]| {
                    let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
                    let mut ids = vec![0i32; model.n_f];
                    for st in live {
                        st.set_context_tokens(&mut ids);
                        state_ids.push(ids.iter().map(|&v| v as i64).collect());
                    }
                    let hiddens = lower
                        .hidden_for_states(&tokvecs, &state_ids, maxout, relu)
                        .expect("hidden");
                    model.scores_from_hiddens(&hiddens)
                })
                .expect("parse");
                print_parse(&doc, name);
            }
            Component::Ner(n) => {
                let model = n.model.as_ref().expect("ner model");
                let tokvecs = nlp
                    .transition_tokvecs(&doc, name, model)
                    .expect("tokvecs");
                let lower = spacy_pipeline::lower_affine(model).expect("lower");
                let maxout = model.n_p >= 2;
                let relu = model.n_p < 2 && model.upper_w.is_none();
                n.recognize_with_scores(&mut doc, |live: &[&spacy_syntax::State]| {
                    let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
                    let mut ids = vec![0i32; model.n_f];
                    for st in live {
                        st.set_context_tokens(&mut ids);
                        state_ids.push(ids.iter().map(|&v| v as i64).collect());
                    }
                    let hiddens = lower
                        .hidden_for_states(&tokvecs, &state_ids, maxout, relu)
                        .expect("hidden");
                    model.scores_from_hiddens(&hiddens)
                })
                .expect("ner");
                print_ents(&doc, name);
            }
            other => spacy_pipeline::Pipe::process(other, &mut doc).expect("stage"),
        }
    }
    print_final(&doc);
}

fn format_bools(xs: &[bool]) -> String {
    xs.iter()
        .map(|b| if *b { "1" } else { "0" })
        .collect::<Vec<_>>()
        .join(",")
}

fn print_parse(doc: &spacy_core::Doc, name: &str) {
    let deps: Vec<&str> = (0..doc.len()).map(|i| s(doc, doc.deps[i])).collect();
    let heads: Vec<String> = doc.heads.iter().map(|h| h.to_string()).collect();
    let starts: Vec<bool> = (0..doc.len())
        .map(|i| doc.is_sent_start(i).unwrap_or(false))
        .collect();
    println!("DEP\t{}\t{}", name, deps.join("|"));
    println!("HEADS\t{}\t{}", name, heads.join(","));
    println!("SENTS\t{}\t{}", name, format_bools(&starts));
}

fn print_ents(doc: &spacy_core::Doc, name: &str) {
    let ents: Vec<String> = doc
        .ents()
        .into_iter()
        .map(|e| format!("{}:{}:{}", e.start, e.end, s(doc, e.label)))
        .collect();
    println!("ENTS\t{}\t{}", name, ents.join("|"));
}

fn print_final(doc: &spacy_core::Doc) {
    let lemmas: Vec<&str> = (0..doc.len()).map(|i| s(doc, doc.lemmas[i])).collect();
    println!("LEMMA\tfinal\t{}", lemmas.join("|"));
    let pos: Vec<&str> = (0..doc.len()).map(|i| s(doc, doc.pos[i])).collect();
    println!("POS\tfinal\t{}", pos.join("|"));
}
