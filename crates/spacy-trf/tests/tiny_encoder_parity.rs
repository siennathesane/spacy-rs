//! M3 (committed, venv-free): the burn encoder reproduces the curated
//! `RobertaEncoder` torch forward on a tiny random model. The fixture state
//! dict is a raw `torch.save` zip (exercises `torchzip` too); expected
//! outputs were produced by the real Python class (see
//! scratch/trf/dump_fixtures.py).

use spacy_trf::model::{default_device, RobertaConfig};
use spacy_trf::torchzip::load_state_dict;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn tiny_roberta_matches_torch_forward() {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("tiny_roberta_meta.json")).unwrap(),
    )
    .unwrap();

    let zip_bytes = std::fs::read(fixtures().join("tiny_roberta_state.zip")).unwrap();
    let weights = load_state_dict(&zip_bytes).expect("tiny state dict parses");
    assert_eq!(weights.len(), 29); // 5 embeddings + 2 layers x 12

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
        hidden_act: spacy_trf::model::Activation::Gelu,
        position_style: spacy_trf::model::PositionStyle::CumsumPadOffset,
    };
    let encoder = spacy_trf::model::RobertaEncoder::from_state_dict(cfg, weights, &default_device())
        .expect("encoder");

    let ids_rows: Vec<Vec<i64>> = meta["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
        .collect();
    let expected: ndarray::Array3<f32> =
        ndarray_npy::read_npy(fixtures().join("tiny_roberta_out.npy")).unwrap();

    // Padded batch forward (pad = padding_idx = 1), like _convert_inputs.
    let maxlen = ids_rows.iter().map(|r| r.len()).max().unwrap();
    let pad = 1i64;
    let n = ids_rows.len();
    let mut ids = vec![pad; n * maxlen];
    for (i, r) in ids_rows.iter().enumerate() {
        ids[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
    }
    let device = default_device();
    let ids_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(ids, [n, maxlen]),
        &device,
    );
    let out = encoder.forward(&ids_t);
    let got = out.to_data().try_to_vec::<f32>().unwrap();
    let dims = out.dims().to_vec();
    assert_eq!(dims, expected.shape().to_vec());

    let mut max_abs = 0f32;
    let exp = expected.as_slice().unwrap();
    for (a, b) in got.iter().zip(exp.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    println!("tiny encoder max abs diff: {max_abs:.3e}");
    assert!(
        max_abs <= 1e-2,
        "tiny encoder parity failed: max abs {max_abs:.3e}"
    );
    // The tiny model is 2 layers with 16 dims; f32 CPU torch vs burn should
    // agree to float round-off.
    assert!(max_abs <= 1e-4, "expected near-exact: {max_abs:.3e}");
}
