//! M-SP (1/2): SentencePiece piece-encoder parity, all VENV-FREE.
//!
//! Ground truth dumped by `scratch/trf/dump_xlmr_fixtures.py` from
//! `curated_tokenizers.SentencePieceProcessor` 0.0.10 (sentencepiece C++
//! 0.1.96 core) on the REAL SentencePiece protos shipped in the
//! uk_core_news_trf (XLM-R) and fr_dep_news_trf (CamemBERT) 3.8.0 wheels:
//!
//! - `tiny_sp_model.bin` / `tiny_sp_bytefallback_model.bin` +
//!   `tiny_sp_meta.json`: synthetic unigram models (identity charsmap,
//!   byte-fallback variant with 256 `<0xXX>` pieces).
//! - `uk_sp_model.bin` + `xlmr_piece_cases.json`: 73 real-model cases
//!   (CJK-heavy, whitespace, emoji/ZWJ/combining, numeric, punctuation).
//! - `fr_sp_model.bin` + `camembert_piece_cases.json`: 16 CamemBERT cases.
//! - `tiny_xlmr_state.zip` + `tiny_xlmr_out.npy` + `tiny_xlmr_meta.json`:
//!   2-layer synthetic XLM-R encoder forward (torch, seed 42).

use spacy_trf::pipeline::{PieceAdapter, PieceEncoder, TokenInput, TransformerPipe};
use spacy_trf::sp::SentencePiece;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_sp(path: &str) -> SentencePiece {
    let proto = std::fs::read(fixtures().join(path)).expect("sp model fixture");
    SentencePiece::from_protobuf(&proto).expect("proto parses")
}

/// Compare (ids, pieces) against fixture case entries.
fn check_cases(spp: &SentencePiece, cases: &[serde_json::Value], label: &str) {
    let mut mismatches = Vec::new();
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let exp_ids: Vec<i64> = case["spp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp_pieces: Vec<String> = case["spp_pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let got = spp.encode(text);
        if got.0 != exp_ids || got.1 != exp_pieces {
            mismatches.push(format!(
                "{label} {text:?}: got {:?} {:?}, want {:?} {:?}",
                got.0, got.1, exp_ids, exp_pieces
            ));
        }
    }
    if !mismatches.is_empty() {
        panic!(
            "{} piece-id parity FAILED ({} mismatches):\n{}",
            label,
            mismatches.len(),
            mismatches.join("\n")
        );
    }
}

#[test]
fn tiny_unigram_matches_sentencepiece() {
    let spp = load_sp("tiny_sp_model.bin");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny_sp_meta.json")).unwrap())
            .unwrap();
    assert_eq!(spp.bos_id(), meta["bos"].as_i64().unwrap());
    assert_eq!(spp.eos_id(), meta["eos"].as_i64().unwrap());
    assert_eq!(spp.unk_id(), meta["unk"].as_i64().unwrap());
    assert_eq!(spp.vocab_len(), meta["vocab"].as_object().unwrap().len());
    check_cases(&spp, meta["cases"].as_array().unwrap(), "tiny");
}

#[test]
fn tiny_byte_fallback_matches_sentencepiece() {
    let spp = load_sp("tiny_sp_bytefallback_model.bin");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny_sp_meta.json")).unwrap())
            .unwrap();
    // <0xNN> byte pieces follow the 28-piece normal vocab in id order.
    assert_eq!(spp.vocab_len(), meta["byte_fallback_vocab"].as_object().unwrap().len());
    let exp_byte_id = meta["byte_fallback_vocab"]["<0x41>"].as_i64().unwrap();
    assert_eq!(spp.piece_to_id("<0x41>"), exp_byte_id);
    check_cases(
        &spp,
        meta["byte_fallback_cases"].as_array().unwrap(),
        "tiny-bf",
    );
}

#[test]
fn real_xlmr_uk_piece_ids_match() {
    let spp = load_sp("uk_sp_model.bin");
    assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()), (1, 2, 0, -1));
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("xlmr_piece_cases.json")).unwrap())
            .unwrap();
    let entries = cases["cases"].as_array().unwrap();
    assert!(entries.len() >= 50, "expected 50+ differential cases");
    check_cases(&spp, entries, "uk-xlmr");

    // xlmr_adapter mapping over raw spp ids (incl. bos/eos/unk).
    for case in entries {
        let raw: Vec<i64> = case["spp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp: Vec<i64> = case["xlmr_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let mapped: Vec<i64> = raw.iter().map(|&id| PieceAdapter::Xlmr.map(id)).collect();
        assert_eq!(mapped, exp, "xlmr adapter for {:?}", case["text"]);
    }
}

#[test]
fn real_camembert_fr_piece_ids_match() {
    let spp = load_sp("fr_sp_model.bin");
    assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id()), (1, 2, 0));
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("camembert_piece_cases.json")).unwrap())
            .unwrap();
    let entries = cases["cases"].as_array().unwrap();
    check_cases(&spp, entries, "fr-camembert");
    for case in entries {
        let raw: Vec<i64> = case["spp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp: Vec<i64> = case["camembert_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let mapped: Vec<i64> = raw.iter().map(|&id| PieceAdapter::Camembert.map(id)).collect();
        assert_eq!(mapped, exp, "camembert adapter for {:?}", case["text"]);
    }
}

/// The doc-encoding contract of `sentencepiece_encoder_forward` +
/// `xlmr_adapter`: `[BOS] per-token pieces (token.text only) [EOS]`, one
/// length entry per token (0 for whitespace), adapter applied to ids.
#[test]
fn doc_encoding_contract_bos_eos_and_ws_lengths() {
    let spp = load_sp("uk_sp_model.bin");
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("xlmr_piece_cases.json")).unwrap())
            .unwrap();

    // tokens: "привіт" " " (ws) "світ" — whitespace token gets 0 pieces.
    let tokens = [
        TokenInput::new("привіт", false, ""),
        TokenInput::new(" ", true, ""),
        TokenInput::new("світ", false, " "),
    ];
    let mut ids = vec![spp.bos_id()];
    let mut lens = vec![1i64];
    for t in &tokens {
        let p = if t.is_space { Vec::new() } else { spp.encode_as_ids(t.text) };
        lens.push(p.len() as i64);
        ids.extend(p);
    }
    ids.push(spp.eos_id());
    lens.push(1);
    let mapped: Vec<i64> = ids.iter().map(|&id| PieceAdapter::Xlmr.map(id)).collect();

    // Independent expectation from fixture pieces (post-adapter ids).
    let find = |text: &str| -> Vec<i64> {
        for c in cases["cases"].as_array().unwrap() {
            if c["text"].as_str() == Some(text) {
                return c["xlmr_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect();
            }
        }
        panic!("fixture case missing: {text:?}");
    };
    let mut exp = vec![0i64]; // bos 1 -> 0
    exp.extend(find("привіт"));
    exp.extend(find("світ"));
    exp.push(2); // eos 2 -> 2
    assert_eq!(mapped, exp);
    assert_eq!(lens, vec![1, find("привіт").len() as i64, 0, find("світ").len() as i64, 1]);
}

/// Through the full `TransformerPipe` piece path (`from_parts_with_adapter`):
/// `encode_pieces` must reproduce the doc-encoding contract + adapter
/// exactly. Uses the tiny synthetic weights so the pipe is constructible
/// venv-free (encode_pieces never runs the encoder forward).
#[test]
fn transformer_pipe_encode_pieces_matches_contract() {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny_xlmr_meta.json")).unwrap())
            .unwrap();
    let state_zip = std::fs::read(fixtures().join("tiny_xlmr_state.zip")).unwrap();
    let weights = spacy_trf::torchzip::load_state_dict(&state_zip).unwrap();
    let device = spacy_trf::model::cpu_device();
    let cfg = spacy_trf::model::RobertaConfig {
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
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(cfg, weights, &device).unwrap();

    let spp = load_sp("uk_sp_model.bin");
    let pipe = TransformerPipe::<spacy_trf::model::NdArrayB>::from_parts_with_adapter(
        enc,
        PieceEncoder::SentencePiece(spp),
        PieceAdapter::Xlmr,
        1,   // spp bos
        2,   // spp eos
        0,   // spp unk
        168, 216, 384,
    );

    let tokens = [
        TokenInput::new("привіт", false, ""),
        TokenInput::new(" ", true, ""),
        TokenInput::new("світ", false, " "),
        TokenInput::new("   ", true, " "),
    ];
    let (ids, lens) = pipe.encode_pieces(&tokens);
    assert_eq!(pipe.adapter(), PieceAdapter::Xlmr);

    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("xlmr_piece_cases.json")).unwrap())
            .unwrap();
    let find = |text: &str| -> Vec<i64> {
        for c in cases["cases"].as_array().unwrap() {
            if c["text"].as_str() == Some(text) {
                return c["xlmr_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect();
            }
        }
        panic!("fixture case missing: {text:?}");
    };
    let mut exp = vec![0i64]; // bos 1 -> 0
    exp.extend(find("привіт"));
    exp.extend(find("світ"));
    exp.push(2); // eos 2 -> 2
    assert_eq!(ids, exp, "pipe ids (incl. adapter)");
    assert_eq!(
        lens,
        vec![
            1,
            find("привіт").len() as i64,
            0,
            find("світ").len() as i64,
            0,
            1
        ]
    );
}

/// Tiny synthetic XLM-R encoder forward vs torch (seed 42) — the burn
/// encoder consumed the same id mapping the SP+adapter path produces
/// ("привіт світ" -> [bos] pieces [eos], xlmr-mapped).
#[test]
fn tiny_xlmr_forward_matches_torch() {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tiny_xlmr_meta.json")).unwrap())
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

    let state_zip = std::fs::read(fixtures().join("tiny_xlmr_state.zip")).unwrap();
    let weights = spacy_trf::torchzip::load_state_dict(&state_zip).expect("tiny state dict");
    let device = spacy_trf::model::cpu_device();
    let cfg = spacy_trf::model::RobertaConfig {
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
    let enc = spacy_trf::model::CpuEncoder::from_state_dict(cfg, weights, &device).unwrap();
    let ids_t = burn::tensor::Tensor::<spacy_trf::model::NdArrayB, 2, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(ids, [n, maxlen]),
        &device,
    );
    let out = enc.forward(&ids_t);
    let got = out.to_data().to_vec::<f32>().unwrap();
    let exp: ndarray::Array3<f32> =
        ndarray_npy::read_npy(fixtures().join("tiny_xlmr_out.npy")).unwrap();
    let mut m = 0f32;
    for (a, b) in got.iter().zip(exp.as_slice().unwrap()) {
        m = m.max((a - b).abs());
    }
    println!("tiny XLM-R forward max abs: {m:.3e}");
    assert!(m <= 1e-4, "tiny XLM-R forward parity failed: {m:.3e}");
}
