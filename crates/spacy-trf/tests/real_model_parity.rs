//! M3/M4/M5 parity against the REAL en_core_web_trf model. Needs the trf
//! venv blob on disk (not committed); ignored by default:
//!   cargo test -p spacy-trf --test real_model_parity -- --ignored --nocapture
//!
//! Fixtures were dumped by scratch/trf/dump_fixtures.py from
//! spaCy 3.8.21 + spacy-curated-transformers 0.3.1 + torch 2.9.1.

use spacy_trf::blob::parse_trf_blob;
use spacy_trf::model::{cpu_device, RobertaConfig, CpuEncoder};
use spacy_trf::pipeline::{TokenInput, TransformerPipe};

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn blob_path() -> String {
    std::env::var("SPACY_TRF_BLOB").unwrap_or_else(|_| {
        "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages/en_core_web_trf/en_core_web_trf-3.8.0/transformer/model".to_string()
    })
}

fn load_pipe() -> TransformerPipe {
    let bytes = std::fs::read(blob_path()).expect("venv-trf blob present");
    let blob = parse_trf_blob(&bytes).expect("blob parses");
    TransformerPipe::from_blob(blob, RobertaConfig::roberta_base()).expect("pipe builds")
}

#[test]
#[ignore]
fn real_encoder_parity() {
    let bytes = std::fs::read(blob_path()).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    let encoder = CpuEncoder::from_state_dict(
        RobertaConfig::roberta_base(),
        blob.weights,
        &cpu_device(),
    )
    .unwrap();

    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("encoder_cases.json")).unwrap(),
    )
    .unwrap();
    let mut worst = 0f32;
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ids_doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fixtures().join(format!("encoder_{name}_ids.json"))).unwrap())
                .unwrap();
        let rows: Vec<Vec<i64>> = ids_doc["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
            .collect();
        let maxlen = rows.iter().map(|r| r.len()).max().unwrap();
        let n = rows.len();
        let mut ids = vec![1i64; n * maxlen];
        for (i, r) in rows.iter().enumerate() {
            ids[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
        }
        let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(ids, [n, maxlen]),
            &cpu_device(),
        );
        let out = encoder.forward(&ids_t);
        let got = out.to_data().to_vec::<f32>().unwrap();
        let exp: ndarray::Array3<f32> =
            ndarray_npy::read_npy(fixtures().join(format!("encoder_{name}_out.npy"))).unwrap();
        let mut m = 0f32;
        for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
            m = m.max((a - b).abs());
        }
        println!("encoder case {name}: max abs {m:.3e}");
        worst = worst.max(m);
    }
    println!("REAL encoder worst max abs: {worst:.3e}");
    assert!(worst <= 1e-2, "real encoder parity failed: {worst:.3e}");
}

#[test]
#[ignore]
fn real_pipeline_parity() {
    let pipe = load_pipe();
    let docs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("pipeline_docs.json")).unwrap())
            .unwrap();
    let mut worst_hidden = 0f32;
    let mut worst_tokvec = 0f32;
    for doc in docs["docs"].as_array().unwrap() {
        let name = doc["name"].as_str().unwrap();
        let tokens: Vec<TokenInput> = doc["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| TokenInput::new(
                t["text"].as_str().unwrap(),
                t["is_space"].as_bool().unwrap(),
                t["prev_ws"].as_str().unwrap(),
            ))
            .collect();
        let out = pipe.process(&tokens).expect("process");

        // piece ids + lengths must match exactly (M4)
        let exp_ids: Vec<i64> = doc["piece_ids"].as_array().unwrap()
            .iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(out.piece_ids, exp_ids, "{name} piece ids");
        let exp_lens: Vec<i64> = doc["lengths_with_markers"].as_array().unwrap()
            .iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(out.lengths_with_markers, exp_lens, "{name} lengths");
        let exp_tok_lens: Vec<i64> = doc["token_lengths"].as_array().unwrap()
            .iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(out.token_lengths, exp_tok_lens, "{name} token lengths");

        // per-piece hidden states (M3 through the full stack)
        let exp_hidden: ndarray::Array2<f32> =
            ndarray_npy::read_npy(fixtures().join(doc["hidden_file"].as_str().unwrap())).unwrap();
        assert_eq!(out.last_hidden.shape(), exp_hidden.shape(), "{name} hidden shape");
        let mut m = 0f32;
        for (a, b) in out.last_hidden.iter().zip(exp_hidden.iter()) {
            m = m.max((a - b).abs());
        }
        println!("{name}: last_hidden max abs {m:.3e} ({} pieces)", exp_hidden.nrows());
        worst_hidden = worst_hidden.max(m);

        // pooled per-token vectors (M5, reduce_mean)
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
    println!("REAL pipeline worst hidden {worst_hidden:.3e}, worst tokvec {worst_tokvec:.3e}");
    assert!(worst_hidden <= 1e-2, "pipeline hidden parity failed: {worst_hidden:.3e}");
    assert!(worst_tokvec <= 1e-2, "pipeline tokvec parity failed: {worst_tokvec:.3e}");
}
