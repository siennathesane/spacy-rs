use spacy_trf::model::{default_device, RobertaConfig};
use spacy_trf::torchzip::load_state_dict;
use burn::tensor::{Int, Tensor};

#[test]
fn tiny_stage_debug() {
    let fix = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let weights = load_state_dict(&std::fs::read(fix.join("tiny_roberta_state.zip")).unwrap()).unwrap();
    let cfg = RobertaConfig {
        vocab_size: 120, embedding_width: 16, hidden_width: 16, intermediate_width: 32,
        num_attention_heads: 2, num_hidden_layers: 2, max_position_embeddings: 40,
        model_max_length: 32, padding_idx: 1, type_vocab_size: 1, layer_norm_eps: 1e-5,
        hidden_act: spacy_trf::model::Activation::Gelu,
        position_style: spacy_trf::model::PositionStyle::CumsumPadOffset,
    };
    let encoder = spacy_trf::model::RobertaEncoder::from_state_dict(cfg, weights, &default_device())
        .unwrap();
    let n = 2; let maxlen = 6;
    let ids: Vec<i64> = vec![0,5,17,3,99,2, 0,42,2,1,1,1];
    let ids_t = Tensor::<2, Int>::from_data(
        burn::tensor::TensorData::new(ids, [n, maxlen]), &default_device());
    let stages = encoder.forward_traced(&ids_t);
    for (i, name) in ["emb", "layer0", "layer1"].iter().enumerate() {
        let exp: ndarray::Array3<f32> =
            ndarray_npy::read_npy(fix.join(format!("tiny_stage_{name}.npy"))).unwrap();
        let got = stages[i].to_data().try_to_vec::<f32>().unwrap();
        let mut m = 0f32;
        for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
            m = m.max((a - b).abs());
        }
        println!("stage {name}: max abs {m:.3e}");
        assert!(m <= 1e-4, "stage {name} diverged: {m:.3e}");
    }
}
