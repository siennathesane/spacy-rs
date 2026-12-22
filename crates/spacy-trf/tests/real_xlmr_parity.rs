//! M-SP (3): full-pipeline parity against the REAL uk_core_news_trf
//! (XLM-R) wheel — piece ids, doc encoding, per-piece hidden states and
//! pooled token vectors. Needs the unpacked wheel on disk (not committed);
//! ignored by default:
//!   cargo test -p spacy-trf --test real_xlmr_parity -- --ignored --nocapture
//!
//! Fixtures dumped by `scratch/trf/dump_xlmr_fixtures.py` from spaCy 3.8.21
//! + spacy-curated-transformers 0.3.1 + torch 2.9.1
//! (ukr-models/xlm-roberta-base-uk; window 216 / stride 168 / batch 384,
//! `sentencepiece_encoder>>xlmr_adapter>>with_strided_spans>>remove_bos_eos`).
//!
//! Set SPACY_TRF_XLMR_BLOB to override the blob path.

use spacy_trf::blob::parse_trf_blob;
use spacy_trf::model::RobertaConfig;
use spacy_trf::pipeline::{TokenInput, TransformerPipe};

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn blob_path() -> String {
    std::env::var("SPACY_TRF_XLMR_BLOB").unwrap_or_else(|_| {
        "/tmp/xlmr_wheel/uk_unpacked/uk_core_news_trf/uk_core_news_trf-3.8.0/transformer/model"
            .to_string()
    })
}

fn fr_blob_path() -> String {
    "/tmp/xlmr_wheel/fr_unpacked/fr_dep_news_trf/fr_dep_news_trf-3.8.0/transformer/model"
        .to_string()
}

fn load_pipe() -> TransformerPipe {
    let bytes = std::fs::read(blob_path()).expect("unpacked uk_core_news_trf wheel present");
    let blob = parse_trf_blob(&bytes).expect("blob parses");
    TransformerPipe::from_blob(blob, RobertaConfig::xlmr_base()).expect("pipe builds")
}

fn load_docs() -> Vec<serde_json::Value> {
    let docs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("xlmr_pipeline_docs.json")).unwrap())
            .unwrap();
    docs["docs"].as_array().unwrap().clone()
}

/// Blob-level facts: sentencepiece node + xlmr_adapter + stride/window.
#[test]
#[ignore]
fn real_xlmr_blob_facts() {
    let bytes = std::fs::read(blob_path()).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    match &blob.piece_encoder {
        spacy_trf::pipeline::PieceEncoder::SentencePiece(spp) => {
            assert_eq!(spp.vocab_len(), 31272);
            assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()), (1, 2, 0, -1));
        }
        _ => panic!("expected sentencepiece_encoder in uk_core_news_trf"),
    }
    assert_eq!(blob.adapter, spacy_trf::pipeline::PieceAdapter::Xlmr);
    assert_eq!((blob.stride, blob.window, blob.batch_size), (168, 216, 384));
    assert_eq!(blob.width, 768);
    println!("uk blob: sentencepiece_encoder + xlmr_adapter, weights={}", blob.weights.len());
}

/// The CamemBERT wheel (fr_dep_news_trf): same SP layout, camembert_adapter
/// (unk->3, else +4), 32000 pieces, same window geometry.
#[test]
#[ignore]
fn real_camembert_blob_facts() {
    let bytes = std::fs::read(fr_blob_path()).expect("unpacked fr_dep_news_trf wheel present");
    let blob = parse_trf_blob(&bytes).unwrap();
    match &blob.piece_encoder {
        spacy_trf::pipeline::PieceEncoder::SentencePiece(spp) => {
            assert_eq!(spp.vocab_len(), 32000);
            assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()), (1, 2, 0, -1));
        }
        _ => panic!("expected sentencepiece_encoder in fr_dep_news_trf"),
    }
    assert_eq!(blob.adapter, spacy_trf::pipeline::PieceAdapter::Camembert);
    // fr_dep_news_trf ships its own window geometry (stride 128 / window 168).
    assert_eq!((blob.stride, blob.window, blob.batch_size), (128, 168, 384));
    assert_eq!(blob.width, 768);
    println!("fr blob: sentencepiece_encoder + camembert_adapter, weights={}", blob.weights.len());
}

/// Doc-level piece encoding through `TransformerPipe::from_blob` vs the
/// Python `sentencepiece_encoder>>xlmr_adapter` node outputs (EXACT).
#[test]
#[ignore]
fn real_xlmr_doc_encoding_parity() {
    let pipe = load_pipe();
    for doc in load_docs() {
        let name = doc["name"].as_str().unwrap();
        let tokens: Vec<TokenInput> = doc["tokens"]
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
            .collect();
        let out = pipe.process(&tokens).expect("process");

        let exp_ids: Vec<i64> = doc["piece_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(out.piece_ids, exp_ids, "{name} piece ids (post adapter)");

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

/// Per-piece last-hidden states + pooled token vectors through the whole
/// burn stack (windows + overlap averaging + remove_bos_eos + reduce_mean).
#[test]
#[ignore]
fn real_xlmr_forward_parity() {
    let pipe = load_pipe();
    let mut worst_hidden = 0f32;
    let mut worst_tokvec = 0f32;
    for doc in load_docs() {
        let name = doc["name"].as_str().unwrap();
        let tokens: Vec<TokenInput> = doc["tokens"]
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
            .collect();
        let out = pipe.process(&tokens).expect("process");

        let exp_hidden: ndarray::Array2<f32> =
            ndarray_npy::read_npy(fixtures().join(doc["hidden_file"].as_str().unwrap())).unwrap();
        assert_eq!(out.last_hidden.shape(), exp_hidden.shape(), "{name} hidden shape");
        let mut m = 0f32;
        for (a, b) in out.last_hidden.iter().zip(exp_hidden.iter()) {
            m = m.max((a - b).abs());
        }
        println!("{name}: last_hidden max abs {m:.3e} ({} pieces)", exp_hidden.nrows());
        worst_hidden = worst_hidden.max(m);

        let exp_tok: ndarray::Array2<f32> =
            ndarray_npy::read_npy(fixtures().join(doc["tokvecs_file"].as_str().unwrap())).unwrap();
        assert_eq!(out.token_vectors.shape(), exp_tok.shape(), "{name} tokvec shape");
        let mut m2 = 0f32;
        for (a, b) in out.token_vectors.iter().zip(exp_tok.iter()) {
            m2 = m2.max((a - b).abs());
        }
        println!("{name}: token_vectors max abs {m2:.3e} ({} tokens)", exp_tok.nrows());
        worst_tokvec = worst_tokvec.max(m2);
    }
    println!(
        "REAL XLM-R worst hidden {worst_hidden:.3e}, worst tokvec {worst_tokvec:.3e}"
    );
    assert!(worst_hidden <= 1e-2, "xlmr hidden parity failed: {worst_hidden:.3e}");
    assert!(worst_tokvec <= 1e-2, "xlmr tokvec parity failed: {worst_tokvec:.3e}");
}

/// Encoder-level (no windowing/pooling) forward vs torch on realistic
/// post-adapter id rows.
#[test]
#[ignore]
fn real_xlmr_encoder_parity() {
    let bytes = std::fs::read(blob_path()).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    let device = spacy_trf::model::cpu_device();
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(
        RobertaConfig::xlmr_base(),
        blob.weights,
        &device,
    )
    .unwrap();

    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("xlmr_encoder_cases.json")).unwrap(),
    )
    .unwrap();
    let mut worst = 0f32;
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows: Vec<Vec<i64>> = serde_json::from_str::<serde_json::Value>(
            &std::fs::read_to_string(fixtures().join(format!("xlmr_encoder_{name}_ids.json")))
                .unwrap(),
        )
        .unwrap()["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
            .collect();
        let maxlen = rows.iter().map(|r| r.len()).max().unwrap();
        let n = rows.len();
        let mut ids = vec![1i64; n * maxlen]; // xlmr padding_idx = 1
        for (i, r) in rows.iter().enumerate() {
            ids[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
        }
        let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(ids, [n, maxlen]),
            &device,
        );
        let out = enc.forward(&ids_t);
        let got = out.to_data().to_vec::<f32>().unwrap();
        let exp: ndarray::Array3<f32> =
            ndarray_npy::read_npy(fixtures().join(format!("xlmr_encoder_{name}_out.npy"))).unwrap();
        let mut m = 0f32;
        for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
            m = m.max((a - b).abs());
        }
        println!("xlmr encoder case {name}: max abs {m:.3e}");
        worst = worst.max(m);
    }
    println!("REAL XLM-R encoder worst max abs: {worst:.3e}");
    assert!(worst <= 1e-2, "xlmr encoder parity failed: {worst:.3e}");
}
