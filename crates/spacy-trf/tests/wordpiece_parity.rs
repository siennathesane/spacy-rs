//! M-WP (1/2): WordPiece (BERT) piece-encoder parity, all VENV-FREE.
//!
//! Ground truth dumped by `scratch/trf/dump_wordpiece_fixtures.py` from
//! `curated_tokenizers.WordPieceProcessor` 0.0.10 (C++ core) on the REAL
//! newline-joined vocab payloads shipped in the zh_core_web_trf
//! (bert-base-chinese) and de_dep_news_trf (bert-base-german-cased) 3.8.0
//! wheels:
//!
//! - `zh_wp_vocab.txt` / `de_wp_vocab.txt`: raw `wordpiece_processor` attr
//!   payloads (id = line index).
//! - `zh_wp_piece_cases.json` / `de_wp_piece_cases.json`: raw
//!   `WordPieceProcessor.encode` results (ids incl -1 unk, pieces incl
//!   null) — CJK-heavy zh cases + German compound/edge cases, including the
//!   de empty-vocab-piece behavior (`😀` -> [26896, -1]).
//! - `bert_pipeline_docs.json` + `bert_pipeline_<tag>_docN_*.npy`: full
//!   doc encoding through the REAL wheels (tokens + piece ids + lens +
//!   hidden + pooled tokvecs).
//! - `tiny_bert_state.zip` / `tiny_bert_out.npy` / `tiny_bert_meta.json`:
//!   2-layer synthetic BERT encoder forward (torch, seed 42) exercising the
//!   BERT-specific arange positions / type_vocab 2 / eps 0.0 path.

use spacy_trf::model::{Activation, PositionStyle, RobertaConfig};
use spacy_trf::wp::WordPiece;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_wp(tag: &str) -> WordPiece {
    let vocab_text = std::fs::read_to_string(fixtures().join(format!("{tag}_wp_vocab.txt")))
        .expect("vocab fixture");
    let vocab: Vec<String> = vocab_text.split('\n').map(str::to_string).collect();
    WordPiece::from_vocab(vocab, false, false).expect("vocab parses")
}

/// Compare (ids, pieces) against fixture case entries (raw processor
/// semantics: -1 sentinel id, None piece).
fn check_raw_cases(wp: &WordPiece, cases: &[serde_json::Value], label: &str) {
    let mut mismatches = Vec::new();
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let exp_ids: Vec<i64> = case["wp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp_pieces: Vec<Option<String>> = case["wp_pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect();
        let (ids, pieces) = wp.encode(text);
        if ids != exp_ids || pieces != exp_pieces {
            mismatches.push(format!(
                "{label} {text:?}: got {ids:?} {pieces:?}, want {exp_ids:?} {exp_pieces:?}"
            ));
        }
    }
    if !mismatches.is_empty() {
        panic!(
            "{} raw wordpiece parity FAILED ({} mismatches):\n{}",
            label,
            mismatches.len(),
            mismatches.join("\n")
        );
    }
}

/// 60 zh cases (CJK-heavy) through the raw greedy WordPiece processor.
#[test]
fn zh_wordpiece_matches_curated_tokenizers() {
    let wp = load_wp("zh");
    assert_eq!(wp.vocab_len(), 21128);
    assert_eq!(wp.get_initial("[CLS]").unwrap(), 101);
    assert_eq!(wp.get_initial("[SEP]").unwrap(), 102);
    assert_eq!(wp.get_initial("[UNK]").unwrap(), 100);
    assert_eq!(wp.get_initial("[PAD]").unwrap(), 0);
    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("zh_wp_piece_cases.json")).unwrap(),
    )
    .unwrap();
    let entries = cases["cases"].as_array().unwrap();
    assert!(entries.len() >= 50, "expected 50+ differential cases");
    check_raw_cases(&wp, entries, "zh");
    // CJK chars after the first are ## continuations (single greedy pass
    // over the token, NOT per-char initial lookups).
    let (ids, pieces) = wp.encode("中文文本测试");
    assert_eq!(ids, vec![704, 16209, 16209, 16372, 16901, 19464]);
    assert_eq!(
        pieces,
        vec![
            Some("中".into()),
            Some("##文".into()),
            Some("##文".into()),
            Some("##本".into()),
            Some("##测".into()),
            Some("##试".into())
        ]
    );
}

/// 48 de cases (compounds + edge) through the raw greedy WordPiece
/// processor, including the empty-vocab-piece quirk: the deepset German
/// vocab carries an empty line (id 26896, initial), so a token whose first
/// char has no vocab match encodes as [<empty-id>, -1].
#[test]
fn de_wordpiece_matches_curated_tokenizers() {
    let wp = load_wp("de");
    assert_eq!(wp.vocab_len(), 30000);
    assert_eq!(
        (wp.get_initial("[CLS]").unwrap(), wp.get_initial("[SEP]").unwrap(), wp.get_initial("[UNK]").unwrap()),
        (3, 4, 2)
    );
    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("de_wp_piece_cases.json")).unwrap(),
    )
    .unwrap();
    let entries = cases["cases"].as_array().unwrap();
    assert!(entries.len() >= 40, "expected 40+ differential cases");
    check_raw_cases(&wp, entries, "de");
    let (ids, pieces) = wp.encode("😀");
    assert_eq!(ids, vec![26896, -1]);
    assert_eq!(pieces, vec![Some(String::new()), None]);
    // empty input -> no pieces at all
    assert_eq!(wp.encode(""), (Vec::<i64>::new(), Vec::<Option<String>>::new()));
}

/// The doc-level contract of `wordpiece_encoder_forward` ([CLS] + per-token
/// pieces + [SEP], token.text alone, punctuation pre-split, whitespace
/// tokens 0-length, -1 -> unk remap) vs the REAL zh/de wheel outputs on 12
/// docs — exact piece ids and per-token lengths, venv-free.
#[test]
fn doc_encoding_matches_real_wheels() {
    let docs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("bert_pipeline_docs.json")).unwrap())
            .unwrap();
    let mut checked = 0;
    for (tag, entries) in docs["docs"].as_object().unwrap() {
        let wp = load_wp(tag);
        let cls = wp.get_initial("[CLS]").unwrap();
        let sep = wp.get_initial("[SEP]").unwrap();
        let unk = wp.get_initial("[UNK]").unwrap();
        for doc in entries.as_array().unwrap() {
            let name = doc["name"].as_str().unwrap();
            let mut ids = vec![cls];
            let mut lens = vec![1i64];
            for tok in doc["tokens"].as_array().unwrap() {
                let piece_ids = if tok["is_space"].as_bool().unwrap() {
                    Vec::new()
                } else {
                    wp.encode_token(tok["text"].as_str().unwrap(), unk)
                };
                lens.push(piece_ids.len() as i64);
                ids.extend(piece_ids);
            }
            ids.push(sep);
            lens.push(1);

            let exp_ids: Vec<i64> = doc["piece_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let exp_lens: Vec<i64> = doc["lengths_with_markers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(ids, exp_ids, "{name} piece ids");
            assert_eq!(lens, exp_lens, "{name} lengths");
            let exp_tok_lens: Vec<i64> = doc["token_lengths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(&lens[1..lens.len() - 1], exp_tok_lens.as_slice(), "{name} token lengths");
            checked += 1;
        }
    }
    assert_eq!(checked, 12, "all fixture docs checked");
}

/// Punctuation pre-split (`_bert_preprocess`): ASCII ranges + Unicode
/// category P*, each punctuation char its own chunk; chunks reset the
/// initial-piece flag (so 'AWO-Mitarbeiter' encodes as initial 'AWO',
/// initial '-', initial 'Mitarbeiter' pieces).
#[test]
fn bert_preprocess_splits_on_punctuation() {
    assert_eq!(
        spacy_trf::wp::bert_preprocess("AWO-Mitarbeiter"),
        vec!["AWO", "-", "Mitarbeiter"]
    );
    assert_eq!(spacy_trf::wp::bert_preprocess("hello"), vec!["hello"]);
    assert_eq!(spacy_trf::wp::bert_preprocess("!"), vec!["!"]);
    assert_eq!(spacy_trf::wp::bert_preprocess(""), Vec::<String>::new());
    // CJK punctuation (category P*) splits; CJK ideographs do not.
    assert_eq!(spacy_trf::wp::bert_preprocess("中文，测试"), vec!["中文", "，", "测试"]);
    assert_eq!(spacy_trf::wp::bert_preprocess("„deutsche“"), vec!["„", "deutsche", "“"]);
    // '+' is ASCII-range punctuation (33..=47); spaces are not punctuation,
    // so they stay inside the surrounding chunks.
    assert_eq!(spacy_trf::wp::bert_preprocess("5 + 5"), vec!["5 ", "+", " 5"]);
}

/// Tiny synthetic BERT encoder forward vs torch (seed 42) — exercises the
/// BERT embedding path (arange positions, type_vocab_size 2, eps 0.0,
/// padding_idx 0, no `inner.` embedding keys).
#[test]
fn tiny_bert_forward_matches_torch() {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny_bert_meta.json")).unwrap())
            .unwrap();
    let ids_rows: Vec<Vec<i64>> = meta["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
        .collect();
    let maxlen = ids_rows.iter().map(|r| r.len()).max().unwrap();
    let n = ids_rows.len();
    let pad = meta["padding_idx"].as_i64().unwrap() as i64;
    let mut ids = vec![pad; n * maxlen];
    for (i, r) in ids_rows.iter().enumerate() {
        ids[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
    }

    let state_zip = std::fs::read(fixtures().join("tiny_bert_state.zip")).unwrap();
    let weights = spacy_trf::torchzip::load_state_dict(&state_zip).expect("tiny state dict");
    let device = spacy_trf::model::cpu_device();
    let cfg = RobertaConfig {
        vocab_size: meta["vocab_size"].as_u64().unwrap() as usize,
        embedding_width: meta["hidden"].as_u64().unwrap() as usize,
        hidden_width: meta["hidden"].as_u64().unwrap() as usize,
        intermediate_width: meta["intermediate"].as_u64().unwrap() as usize,
        num_attention_heads: meta["heads"].as_u64().unwrap() as usize,
        num_hidden_layers: meta["layers"].as_u64().unwrap() as usize,
        max_position_embeddings: meta["max_position_embeddings"].as_u64().unwrap() as usize,
        model_max_length: 32,
        padding_idx: meta["padding_idx"].as_i64().unwrap(),
        type_vocab_size: meta["type_vocab_size"].as_u64().unwrap() as usize,
        layer_norm_eps: meta["layer_norm_eps"].as_f64().unwrap(),
        hidden_act: Activation::Gelu,
        position_style: PositionStyle::Arange,
    };
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(cfg, weights, &device).unwrap();
    let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(ids, [n, maxlen]),
        &device,
    );
    let out = enc.forward(&ids_t);
    let got = out.to_data().to_vec::<f32>().unwrap();
    let exp: ndarray::Array3<f32> =
        ndarray_npy::read_npy(fixtures().join("tiny_bert_out.npy")).unwrap();
    let mut m = 0f32;
    for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
        m = m.max((a - b).abs());
    }
    println!("tiny BERT forward max abs: {m:.3e}");
    assert!(m <= 1e-4, "tiny BERT forward parity failed: {m:.3e}");
}
