//! M-SP-BPE (2): the REAL da_core_news_trf / sl_core_news_trf blobs —
//! full `parse_trf_blob` path (msgpack graph + raw ModelProto + torch state
//! dict) and the doc-encoding contract through the real wheels. Needs the
//! installed wheels (not committed); ignored by default:
//!   cargo test -p spacy-trf --test real_bpe_parity -- --ignored --nocapture
//!
//! Fixtures by `scratch/trf/dump_bpe_fixtures.py` (spaCy 3.8.21 +
//! spacy-curated-transformers 0.3.1 + curated-tokenizers 0.0.10):
//! da_core_news_trf 3.8.0 = BPE 50003 pieces (da50k_99995) +
//! `sentencepiece_encoder>>xlmr_adapter` (window 152 / stride 120);
//! sl_core_news_trf 3.8.0 = BPE 32000 pieces (sl_spm) +
//! `sentencepiece_encoder>>camembert_adapter`.
//!
//! Set SPACY_TRF_DA_BLOB / SPACY_TRF_SL_BLOB to override the blob paths.
//!
//! The `real_*_forward_parity` tests below need the torch ground truth
//! dumped by `scratch/trf/dump_dasl_forward_fixtures.py`
//! (`{da,sl}_encoder_*` + `{da,sl}_pipe_*` fixtures): the curated
//! RobertaEncoder 0.1.1 running the wheels' own state dicts — the wheels'
//! XlmrTransformer.v1 / CamembertTransformer.v1 both build RobertaConfig +
//! RobertaEncoder, so that is exactly what the PyTorch shim executes
//! (CamemBERT rides the RobertaEmbeddings cumsum-position path). Real
//! configs: da vocab 50005 / sl vocab 32005, otherwise XLM-R-base geometry
//! (768/12L/12H/3072, max_pos 514, padding_idx 1, type_vocab 1, eps 1e-5,
//! gelu). Forward tolerance ≤1e-2 documented (f32 ndarray vs torch;
//! observed ~1e-4, same class as the other tracks).

use spacy_trf::blob::parse_trf_blob;
use spacy_trf::model::{Activation, PositionStyle, RobertaConfig};
use spacy_trf::pipeline::{PieceAdapter, PieceEncoder, TokenInput, TransformerPipe};
use spacy_trf::sp::SentencePiece;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn da_blob_path() -> String {
    std::env::var("SPACY_TRF_DA_BLOB").unwrap_or_else(|_| {
        "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages/da_core_news_trf/da_core_news_trf-3.8.0/transformer/model".to_string()
    })
}

fn sl_blob_path() -> String {
    std::env::var("SPACY_TRF_SL_BLOB").unwrap_or_else(|_| {
        "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages/sl_core_news_trf/sl_core_news_trf-3.8.0/transformer/model".to_string()
    })
}

fn assert_bpe_blob(bytes: &[u8], vocab: usize, adapter: PieceAdapter, tag: &str) -> SentencePiece {
    let blob = parse_trf_blob(bytes).unwrap_or_else(|e| panic!("{tag} blob parses: {e}"));
    assert_eq!(blob.adapter, adapter, "{tag} adapter");
    let spp = match &blob.piece_encoder {
        PieceEncoder::SentencePiece(spp) => spp,
        _ => panic!("{tag}: expected sentencepiece_encoder"),
    };
    assert_eq!(spp.model_type(), 2, "{tag}: trainer_spec.model_type BPE");
    assert_eq!(spp.vocab_len(), vocab, "{tag} vocab");
    assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()), (1, 2, 0, -1));
    assert!(blob.stride > 0 && blob.window >= blob.stride);
    assert!(blob.width > 0);
    assert!(!blob.weights.is_empty(), "{tag} weights parsed");
    // unpack the proto again from the blob to a standalone SentencePiece
    // (same bytes the fixture .bin holds)
    let node_attr = extract_spp_proto(bytes);
    SentencePiece::from_protobuf(&node_attr).unwrap_or_else(|e| panic!("{tag} proto: {e}"))
}

/// Pull the raw `sentencepiece_processor` attr back out of the msgpack blob
/// (mirrors blob.rs's selection of the sentencepiece_encoder node).
fn extract_spp_proto(bytes: &[u8]) -> Vec<u8> {
    let (root, _) = spacy_nn::msgpack::decode(bytes).expect("msgpack");
    let map = root.as_map().expect("root map");
    let get = |key: &str| -> Option<&spacy_nn::msgpack::Value> {
        map.iter()
            .find(|(k, _)| matches!(k, spacy_nn::msgpack::Value::Str(s) if s == key))
            .map(|(_, v)| v)
    };
    let nodes = get("nodes").and_then(|v| v.as_array()).expect("nodes");
    let attrs = get("attrs").and_then(|v| v.as_array()).expect("attrs");
    for (i, node) in nodes.iter().enumerate() {
        let is_encoder = node
            .as_map()
            .and_then(|m| m.iter().find(|(k, _)| matches!(k, spacy_nn::msgpack::Value::Str(s) if s == "name")))
            .map(|(_, v)| matches!(v, spacy_nn::msgpack::Value::Str(s) if s == "sentencepiece_encoder"))
            .unwrap_or(false);
        if is_encoder {
            let am = attrs[i].as_map().unwrap();
            for (k, v) in am {
                if matches!(k, spacy_nn::msgpack::Value::Str(s) if s == "sentencepiece_processor") {
                    return v.as_bytes().unwrap().to_vec();
                }
            }
        }
    }
    panic!("no sentencepiece_encoder node");
}

fn check_blob_piece_ids(spp: &SentencePiece, tag: &str) {
    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join(format!("{tag}_piece_cases.json"))).unwrap(),
    )
    .unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let exp_ids: Vec<i64> = case["spp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(spp.encode_as_ids(text), exp_ids, "{tag} {text:?}");
    }
}

fn check_blob_doc(tag: &str, blob_bytes: &[u8], adapter: PieceAdapter) {
    // pipe for the encode path only: tiny zero-weight encoder (vocab
    // headroom for the adapter-mapped ids) + the blob's own proto
    let proto = extract_spp_proto(blob_bytes);
    let spp = SentencePiece::from_protobuf(&proto).unwrap();
    let doc_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join(format!("{tag}_doc.json"))).unwrap(),
    )
    .unwrap();
    let cfg_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("bpe_parity_meta.json")).unwrap(),
    )
    .unwrap();
    let cfg_json = &cfg_json["wheels"][tag]["tiny_config"];
    let state_zip =
        std::fs::read(fixtures().join(format!("tiny_{tag}_state.zip"))).unwrap();
    let weights = spacy_trf::torchzip::load_state_dict(&state_zip).unwrap();
    let device = spacy_trf::model::cpu_device();
    let cfg = RobertaConfig {
        vocab_size: cfg_json["vocab_size"].as_u64().unwrap() as usize,
        embedding_width: cfg_json["embedding_width"].as_u64().unwrap() as usize,
        hidden_width: cfg_json["hidden_width"].as_u64().unwrap() as usize,
        intermediate_width: cfg_json["intermediate_width"].as_u64().unwrap() as usize,
        num_attention_heads: cfg_json["num_attention_heads"].as_u64().unwrap() as usize,
        num_hidden_layers: cfg_json["num_hidden_layers"].as_u64().unwrap() as usize,
        max_position_embeddings: cfg_json["max_position_embeddings"].as_u64().unwrap() as usize,
        model_max_length: cfg_json["model_max_length"].as_u64().unwrap() as usize,
        padding_idx: cfg_json["padding_idx"].as_i64().unwrap(),
        type_vocab_size: cfg_json["type_vocab_size"].as_u64().unwrap() as usize,
        layer_norm_eps: cfg_json["layer_norm_eps"].as_f64().unwrap(),
        hidden_act: Activation::Gelu,
        position_style: PositionStyle::CumsumPadOffset,
    };
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(cfg, weights, &device).unwrap();
    let pipe = TransformerPipe::<spacy_trf::model::NdArrayB>::from_parts_with_adapter(
        enc,
        PieceEncoder::SentencePiece(spp),
        adapter,
        1,
        2,
        0,
        doc_fixture["stride"].as_u64().unwrap() as usize,
        doc_fixture["window"].as_u64().unwrap() as usize,
        doc_fixture["batch_size"].as_u64().unwrap() as usize,
    );
    for doc in doc_fixture["docs"].as_array().unwrap() {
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
        let (ids, lens) = pipe.encode_pieces(&tokens);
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
        assert_eq!(ids, exp_ids, "{} {} ids", tag, doc["name"]);
        assert_eq!(lens, exp_lens, "{} {} lens", tag, doc["name"]);
    }
}

#[test]
#[ignore]
fn real_da_blob_and_contract() {
    let bytes = std::fs::read(da_blob_path()).expect("installed da_core_news_trf wheel");
    let spp = assert_bpe_blob(&bytes, 50003, PieceAdapter::Xlmr, "da");
    check_blob_piece_ids(&spp, "da");
    check_blob_doc("da", &bytes, PieceAdapter::Xlmr);
}

#[test]
#[ignore]
fn real_sl_blob_and_contract() {
    let bytes = std::fs::read(sl_blob_path()).expect("installed sl_core_news_trf wheel");
    let spp = assert_bpe_blob(&bytes, 32000, PieceAdapter::Camembert, "sl");
    check_blob_piece_ids(&spp, "sl");
    check_blob_doc("sl", &bytes, PieceAdapter::Camembert);
}

// ---------------------------------------------------------------------------
// REAL-encoder forward parity (torch ground truth, dumped by
// `scratch/trf/dump_dasl_forward_fixtures.py` with the curated
// RobertaEncoder 0.1.1 running the wheels' own state dicts — the wheels'
// XlmrTransformer.v1 / CamembertTransformer.v1 both build RobertaConfig +
// RobertaEncoder, so this is exactly what the PyTorch shim executes).
//
// Configs (from the wheels' `[components.transformer.model]` + state-dict
// shapes): da vocab 50005 / sl vocab 32005, both otherwise XLM-R-base-like
// (768 hidden, 12 layers/heads, 3072 FFN, max_pos 514, model_max_length 512,
// padding_idx 1, type_vocab_size 1, layer_norm_eps 1e-5, exact-erf gelu,
// CumsumPadOffset positions — CamemBERT rides the RobertaEmbeddings
// cumsum path in curated-transformers).
//
// Tolerance: ≤1e-2 documented (f32 ndarray vs f32 torch, same class as the
// other tracks; observed max abs is ~1e-4).
// ---------------------------------------------------------------------------

fn run_encoder_cases(tag: &str, cfg: RobertaConfig, blob_path: &str) {
    let bytes = std::fs::read(blob_path).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    // the state dict's embedding table must match the constructor's vocab
    let emb = blob
        .weights
        .iter()
        .find(|t| t.name.ends_with("word_embeddings.weight"))
        .expect("word embedding in state dict");
    assert_eq!(
        emb.shape[0], cfg.vocab_size,
        "{tag}: embedding rows vs vocab_size"
    );
    let device = spacy_trf::model::cpu_device();
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(cfg, blob.weights, &device)
        .unwrap_or_else(|e| panic!("{tag} encoder builds: {e}"));

    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join(format!("{tag}_encoder_cases.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(cases["padding_idx"].as_i64().unwrap(), 1);
    let mut worst = 0f32;
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ids: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures().join(format!("{tag}_encoder_{name}_ids.json")))
                .unwrap(),
        )
        .unwrap();
        let rows: Vec<Vec<i64>> = ids["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
            .collect();
        let maxlen = rows.iter().map(|r| r.len()).max().unwrap();
        let n = rows.len();
        let mut batch = vec![1i64; n * maxlen]; // padding_idx = 1
        for (i, r) in rows.iter().enumerate() {
            batch[i * maxlen..i * maxlen + r.len()].copy_from_slice(r);
        }
        let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(batch, [n, maxlen]),
            &device,
        );
        let got = enc.forward(&ids_t).to_data().to_vec::<f32>().unwrap();
        let exp: ndarray::Array3<f32> = ndarray_npy::read_npy(
            fixtures().join(format!("{tag}_encoder_{name}_out.npy")),
        )
        .unwrap();
        assert_eq!(got.len(), exp.as_slice().unwrap().len(), "{tag} {name} shape");
        let mut m = 0f32;
        for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
            m = m.max((a - b).abs());
        }
        println!("{tag} encoder case {name}: max abs {m:.3e} ({} rows)", n);
        worst = worst.max(m);
    }
    println!("REAL {tag} encoder worst max abs: {worst:.3e}");
    assert!(worst <= 1e-2, "{tag} encoder parity failed: {worst:.3e}");
}

/// da_core_news_trf encoder forward vs torch (`xlmr_for_da` config).
#[test]
#[ignore]
fn real_da_encoder_forward_parity() {
    run_encoder_cases("da", RobertaConfig::xlmr_for_da(), &da_blob_path());
}

/// sl_core_news_trf encoder forward vs torch (`camembert_for_sl` config;
/// CamemBERT rides the same RobertaEncoder cumsum-position path).
#[test]
#[ignore]
fn real_sl_encoder_forward_parity() {
    run_encoder_cases("sl", RobertaConfig::camembert_for_sl(), &sl_blob_path());
}

/// Full pipe (`TransformerPipe::from_blob` + windows + overlap averaging +
/// remove_bos_eos + reduce_mean) vs the real spaCy wheel outputs. This is
/// also the `from_blob` config-selection confirmation for the da/sl blobs:
/// the constructor's vocab/padding/positions must match the shipped state
/// dict or `from_state_dict`'s exact-consumption check fires first and the
/// hidden states diverge here.
fn run_pipe_forward(tag: &str, cfg: RobertaConfig, blob_path: &str) {
    let bytes = std::fs::read(blob_path).unwrap();
    let blob = parse_trf_blob(&bytes).unwrap();
    let pipe = TransformerPipe::from_blob(blob, cfg).unwrap_or_else(|e| panic!("{tag} pipe builds: {e}"));

    let docs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join(format!("{tag}_pipe_docs.json"))).unwrap())
            .unwrap();
    let mut worst_hidden = 0f32;
    let mut worst_tokvec = 0f32;
    for doc in docs["docs"].as_array().unwrap() {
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

        let exp_hidden: ndarray::Array2<f32> =
            ndarray_npy::read_npy(fixtures().join(doc["hidden_file"].as_str().unwrap())).unwrap();
        assert_eq!(out.last_hidden.shape(), exp_hidden.shape(), "{name} hidden shape");
        let mut m = 0f32;
        for (a, b) in out.last_hidden.iter().zip(exp_hidden.iter()) {
            m = m.max((a - b).abs());
        }
        println!("{tag} {name}: last_hidden max abs {m:.3e} ({} pieces)", exp_hidden.nrows());
        worst_hidden = worst_hidden.max(m);

        let exp_tok: ndarray::Array2<f32> =
            ndarray_npy::read_npy(fixtures().join(doc["tokvecs_file"].as_str().unwrap())).unwrap();
        assert_eq!(out.token_vectors.shape(), exp_tok.shape(), "{name} tokvec shape");
        let mut m2 = 0f32;
        for (a, b) in out.token_vectors.iter().zip(exp_tok.iter()) {
            m2 = m2.max((a - b).abs());
        }
        println!("{tag} {name}: token_vectors max abs {m2:.3e} ({} tokens)", exp_tok.nrows());
        worst_tokvec = worst_tokvec.max(m2);
    }
    println!("REAL {tag} pipe worst hidden {worst_hidden:.3e}, worst tokvec {worst_tokvec:.3e}");
    assert!(worst_hidden <= 1e-2, "{tag} pipe hidden parity failed: {worst_hidden:.3e}");
    assert!(worst_tokvec <= 1e-2, "{tag} pipe tokvec parity failed: {worst_tokvec:.3e}");
}

/// da_core_news_trf full-pipe forward parity (`xlmr_for_da`).
#[test]
#[ignore]
fn real_da_pipe_forward_parity() {
    run_pipe_forward("da", RobertaConfig::xlmr_for_da(), &da_blob_path());
}

/// sl_core_news_trf full-pipe forward parity (`camembert_for_sl`).
#[test]
#[ignore]
fn real_sl_pipe_forward_parity() {
    run_pipe_forward("sl", RobertaConfig::camembert_for_sl(), &sl_blob_path());
}
