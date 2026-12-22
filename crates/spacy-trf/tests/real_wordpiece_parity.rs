//! M-WP (2): full-pipeline parity against the REAL wordpiece (BERT) wheels
//! — piece ids, doc encoding, per-piece hidden states, pooled token vectors
//! and the 12-layer zh BERT encoder forward. Needs the wheels unpacked on
//! disk (not committed); ignored by default:
//!   cargo test -p spacy-trf --test real_wordpiece_parity -- --ignored --nocapture
//!
//! Ground truth dumped by `scratch/trf/dump_wordpiece_fixtures.py` from
//! spaCy 3.8.21 + spacy-curated-transformers 0.3.1 + torch 2.9.1:
//! zh_core_web_trf 3.8.0 (bert-base-chinese, window 208 / stride 152 /
//! batch 384, `wordpiece_encoder>>with_strided_spans>>remove_bos_eos`) and
//! de_dep_news_trf 3.8.0 (bert-base-german-cased, window 176 / stride 136 /
//! batch 384).
//!
//! Set SPACY_TRF_WP_BLOB_ZH / SPACY_TRF_WP_BLOB_DE to override the blob
//! paths.

use spacy_trf::blob::parse_trf_blob;
use spacy_trf::model::RobertaConfig;
use spacy_trf::pipeline::{PieceAdapter, PieceEncoder, TokenInput, TransformerPipe};

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn zh_blob_path() -> String {
    std::env::var("SPACY_TRF_WP_BLOB_ZH").unwrap_or_else(|_| {
        "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages/zh_core_web_trf/zh_core_web_trf-3.8.0/transformer/model"
            .to_string()
    })
}

fn de_blob_path() -> String {
    std::env::var("SPACY_TRF_WP_BLOB_DE").unwrap_or_else(|_| {
        "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages/de_dep_news_trf/de_dep_news_trf-3.8.0/transformer/model"
            .to_string()
    })
}

fn load_pipe(path: &str, cfg: RobertaConfig) -> TransformerPipe {
    let bytes = std::fs::read(path).expect("unpacked wordpiece wheel present");
    let blob = parse_trf_blob(&bytes).expect("blob parses");
    TransformerPipe::from_blob(blob, cfg).expect("pipe builds")
}

fn load_docs() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("bert_pipeline_docs.json")).unwrap(),
    )
    .unwrap()
}

fn tokens_of(doc: &serde_json::Value) -> Vec<TokenInput> {
    doc["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            TokenInput::new(
                t["text"].as_str().unwrap(),
                t["is_space"].as_bool().unwrap(),
                t["prev_ws"].as_str().unwrap(),
            )
        })
        .collect()
}

/// Blob-level facts: wordpiece node + NO adapter + stride/window + vocab
/// sizes + special ids.
#[test]
#[ignore]
fn real_wordpiece_blob_facts() {
    for (path, vocab_len, cfg_name) in [
        (zh_blob_path(), 21128, "zh (bert-base-chinese)"),
        (de_blob_path(), 30000, "de (bert-base-german-cased)"),
    ] {
        let bytes = std::fs::read(&path).unwrap();
        let blob = parse_trf_blob(&bytes).unwrap();
        let (cls, sep, unk, lowercase, strip_accents) = match &blob.piece_encoder {
            PieceEncoder::WordPiece(w) => (
                w.get_initial(&blob.bos_piece).unwrap(),
                w.get_initial(&blob.eos_piece).unwrap(),
                w.get_initial(&blob.unk_piece).unwrap(),
                w.lowercase,
                w.strip_accents,
            ),
            other => panic!(
                "{cfg_name}: expected wordpiece_encoder, got {}",
                match other {
                    PieceEncoder::ByteBpe(_) => "byte_bpe_encoder",
                    PieceEncoder::SentencePiece(_) => "sentencepiece_encoder",
                    PieceEncoder::WordPiece(_) => unreachable!(),
                }
            ),
        };
        assert_eq!(blob.adapter, PieceAdapter::Identity, "{cfg_name} adapter");
        assert_eq!(blob.width, 768, "{cfg_name} width");
        assert_eq!(blob.weights.len(), 149, "{cfg_name} tensors");
        assert!(!lowercase && !strip_accents, "{cfg_name} flags");
        if cfg_name.starts_with("zh") {
            assert_eq!((cls, sep, unk), (101, 102, 100));
            assert_eq!((blob.stride, blob.window, blob.batch_size), (152, 208, 384));
        } else {
            assert_eq!((cls, sep, unk), (3, 4, 2));
            assert_eq!((blob.stride, blob.window, blob.batch_size), (136, 176, 384));
        }
        println!("{cfg_name}: wordpiece_encoder, adapter=identity, weights={}", blob.weights.len());
    }
}

/// Doc-level piece encoding through `TransformerPipe::from_blob` vs the
/// Python `wordpiece_encoder` node outputs (EXACT).
#[test]
#[ignore]
fn real_wordpiece_doc_encoding_parity() {
    let docs = load_docs();
    for (tag, path, cfg) in [
        ("zh", zh_blob_path(), RobertaConfig::bert_base_chinese()),
        ("de", de_blob_path(), RobertaConfig::bert_base_german_cased()),
    ] {
        let pipe = load_pipe(&path, cfg);
        for doc in docs["docs"][tag].as_array().unwrap() {
            let name = doc["name"].as_str().unwrap();
            let out = pipe.process(&tokens_of(doc)).expect("process");

            let exp_ids: Vec<i64> = doc["piece_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(out.piece_ids, exp_ids, "{name} piece ids");

            let exp_lens: Vec<i64> = doc["lengths_with_markers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(out.lengths_with_markers, exp_lens, "{name} lengths");

            let exp_tok_lens: Vec<i64> = doc["token_lengths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(out.token_lengths, exp_tok_lens, "{name} token lengths");
            println!("{name}: {} pieces OK", exp_ids.len());
        }
    }
}

/// Per-piece last-hidden states + pooled token vectors through the whole
/// burn stack (windows + overlap averaging + remove_bos_eos + reduce_mean)
/// vs the real torch stack. Tolerance 1e-2 (documented), same as the XLM-R
/// track.
#[test]
#[ignore]
fn real_wordpiece_forward_parity() {
    let docs = load_docs();
    let mut worst_hidden = 0f32;
    let mut worst_tokvec = 0f32;
    for (tag, path, cfg) in [
        ("zh", zh_blob_path(), RobertaConfig::bert_base_chinese()),
        ("de", de_blob_path(), RobertaConfig::bert_base_german_cased()),
    ] {
        let pipe = load_pipe(&path, cfg);
        for doc in docs["docs"][tag].as_array().unwrap() {
            let name = doc["name"].as_str().unwrap();
            let out = pipe.process(&tokens_of(doc)).expect("process");

            let exp_hidden: ndarray::Array2<f32> =
                ndarray_npy::read_npy(fixtures().join(doc["hidden_file"].as_str().unwrap())).unwrap();
            assert_eq!(out.last_hidden.shape(), exp_hidden.shape(), "{name} hidden shape");
            let m = out
                .last_hidden
                .iter()
                .zip(exp_hidden.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!("{name}: last_hidden max abs {m:.3e} ({} pieces)", exp_hidden.nrows());
            worst_hidden = worst_hidden.max(m);

            let exp_tok: ndarray::Array2<f32> =
                ndarray_npy::read_npy(fixtures().join(doc["tokvecs_file"].as_str().unwrap())).unwrap();
            assert_eq!(out.token_vectors.shape(), exp_tok.shape(), "{name} tokvec shape");
            let m2 = out
                .token_vectors
                .iter()
                .zip(exp_tok.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!("{name}: token_vectors max abs {m2:.3e} ({} tokens)", exp_tok.nrows());
            worst_tokvec = worst_tokvec.max(m2);
        }
    }
    println!("REAL BERT worst hidden {worst_hidden:.3e}, worst tokvec {worst_tokvec:.3e}");
    assert!(worst_hidden <= 1e-2, "bert hidden parity failed: {worst_hidden:.3e}");
    assert!(worst_tokvec <= 1e-2, "bert tokvec parity failed: {worst_tokvec:.3e}");
}

/// Encoder-level (no windowing/pooling) forward vs torch on the REAL
/// 12-layer bert-base-chinese weights (committed `bert_encoder_*_out.npy`).
#[test]
#[ignore]
fn real_zh_bert_encoder_parity() {
    let bytes = std::fs::read(zh_blob_path()).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    let device = spacy_trf::model::cpu_device();
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(
        RobertaConfig::bert_base_chinese(),
        blob.weights,
        &device,
    )
    .unwrap();
    for name in ["tiny", "padded"] {
        let case: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures().join(format!("bert_encoder_{name}_ids.json")))
                .unwrap(),
        )
        .unwrap();
        let ids_rows: Vec<Vec<i64>> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
            .collect();
        let maxlen = ids_rows.iter().map(|r| r.len()).max().unwrap();
        let n = ids_rows.len();
        let pad = 0i64;
        let mut ids = vec![pad; n * maxlen];
        for (i, r) in ids_rows.iter().enumerate() {
            ids[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
        }
        let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(ids, [n, maxlen]),
            &device,
        );
        let got = enc.forward(&ids_t).to_data().to_vec::<f32>().unwrap();
        let exp: ndarray::Array3<f32> =
            ndarray_npy::read_npy(fixtures().join(format!("bert_encoder_{name}_out.npy"))).unwrap();
        let m = got
            .iter()
            .zip(exp.as_slice().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("real zh BERT {name} encoder forward max abs: {m:.3e}");
        assert!(m <= 1e-2, "real zh BERT encoder parity failed: {m:.3e}");
    }
}
