//! M-SP-BPE: SentencePiece **BPE** (`trainer_spec.model_type = BPE`) piece
//! encoder parity, all VENV-FREE.
//!
//! Ground truth dumped by `scratch/trf/dump_bpe_fixtures.py` from
//! `curated_tokenizers.SentencePieceProcessor` 0.0.10 (sentencepiece C++
//! 0.1.96 core) on:
//!
//! - `tiny_sp_bpe_model.bin` + `tiny_sp_bpe_meta.json`: synthetic BPE model
//!   (identity charsmap; merge-order pieces with a duplicate rank for the
//!   agenda tie-break, a frozen USER_DEFINED symbol, an UNUSED piece for the
//!   resegment path) + byte-fallback variant.
//! - `da_sp_model.bin` + `da_piece_cases.json`: 68 real-model cases from the
//!   da_core_news_trf 3.8.0 wheel (BPE, 50003 pieces, da50k_99995).
//! - `sl_sp_model.bin` + `sl_piece_cases.json`: 58 cases from
//!   sl_core_news_trf 3.8.0 (BPE, 32000 pieces, sl_spm).
//! - `da_doc.json` / `sl_doc.json`: doc-encoding contract — tokens plus the
//!   `sentencepiece_encoder>>xlmr_adapter` /
//!   `sentencepiece_encoder>>camembert_adapter` chain ids/lengths through
//!   the real spaCy pipes.
//! - `tiny_da_state.zip` / `tiny_sl_state.zip`: zero-weight tiny encoders
//!   (vocab 50004/32004) so `TransformerPipe` is constructible venv-free.

use spacy_trf::model::{Activation, PositionStyle, RobertaConfig};
use spacy_trf::pipeline::{PieceAdapter, PieceEncoder, TokenInput, TransformerPipe};
use spacy_trf::sp::SentencePiece;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_sp(path: &str) -> SentencePiece {
    let proto = std::fs::read(fixtures().join(path)).expect("sp model fixture");
    SentencePiece::from_protobuf(&proto).expect("proto parses")
}

fn load_json(path: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(path)).unwrap()).unwrap()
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

// --------------------------------------------------------------- tiny BPE

#[test]
fn tiny_bpe_matches_sentencepiece() {
    let spp = load_sp("tiny_sp_bpe_model.bin");
    let meta = load_json("tiny_sp_bpe_meta.json");
    assert_eq!(spp.model_type(), 2, "trainer_spec.model_type must be BPE");
    assert_eq!((spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()), (1, 2, 0, -1));
    assert_eq!(spp.vocab_len(), meta["vocab"].as_object().unwrap().len());
    // Merge-order pieces: id 10 = "ab" (rank 7), id 14 = "aba" (rank 10).
    assert_eq!(spp.piece_to_id("ab"), 10);
    assert_eq!(spp.id_to_piece(14usize), "aba");
    check_cases(&spp, meta["cases"].as_array().unwrap(), "tiny-bpe");
}

#[test]
fn tiny_bpe_byte_fallback_matches_sentencepiece() {
    let spp = load_sp("tiny_sp_bpe_bytefallback_model.bin");
    let meta = load_json("tiny_sp_bpe_meta.json");
    assert_eq!(spp.model_type(), 2);
    // <0xNN> byte pieces follow the 16-piece vocab in id order.
    assert_eq!(spp.vocab_len(), meta["byte_fallback_vocab"].as_object().unwrap().len());
    let exp_byte_id = meta["byte_fallback_vocab"]["<0x41>"].as_i64().unwrap();
    assert_eq!(spp.piece_to_id("<0x41>"), exp_byte_id);
    check_cases(
        &spp,
        meta["byte_fallback_cases"].as_array().unwrap(),
        "tiny-bpe-bf",
    );
}

// ------------------------------------------------------- real da/sl wheels
// (piece-id parity only — the .bin fixtures are the wheels' raw ModelProtos)

fn check_real_wheel(tag: &str, n_cases: usize, adapter: PieceAdapter, adapter_key: &str) {
    let spp = load_sp(&format!("{tag}_sp_model.bin"));
    assert_eq!(spp.model_type(), 2, "{tag} wheel must be model_type BPE");
    let cases = load_json(&format!("{tag}_piece_cases.json"));
    assert_eq!(
        (spp.bos_id(), spp.eos_id(), spp.unk_id(), spp.pad_id()),
        (
            cases["bos"].as_i64().unwrap(),
            cases["eos"].as_i64().unwrap(),
            cases["unk"].as_i64().unwrap(),
            cases["pad"].as_i64().unwrap()
        )
    );
    let entries = cases["cases"].as_array().unwrap();
    assert!(
        entries.len() >= n_cases,
        "expected {n_cases}+ differential cases for {tag}"
    );
    check_cases(&spp, entries, tag);

    // adapter mapping over raw spp ids (incl. bos/eos/unk)
    for case in entries {
        let raw: Vec<i64> = case["spp_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp: Vec<i64> = case[adapter_key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let mapped: Vec<i64> = raw.iter().map(|&id| adapter.map(id)).collect();
        assert_eq!(mapped, exp, "{adapter_key} for {:?}", case["text"]);
    }
}

#[test]
fn real_da_piece_ids_match() {
    let spp = load_sp("da_sp_model.bin");
    assert_eq!(spp.vocab_len(), 50003);
    check_real_wheel("da", 50, PieceAdapter::Xlmr, "xlmr_ids");
}

#[test]
fn real_sl_piece_ids_match() {
    let spp = load_sp("sl_sp_model.bin");
    assert_eq!(spp.vocab_len(), 32000);
    check_real_wheel("sl", 50, PieceAdapter::Camembert, "camembert_ids");
}

// ------------------------------------------------- doc-encoding contract
// `sentencepiece_encoder_forward` + adapter: `[BOS] per-token pieces
// (token.text only) [EOS]`, one length entry per token (0 for whitespace).

fn build_pipe(tag: &str, spp: SentencePiece) -> (TransformerPipe, serde_json::Value) {
    let doc_fixture = load_json(&format!("{tag}_doc.json"));
    let adapter = match doc_fixture["adapter"].as_str().unwrap() {
        "xlmr" => PieceAdapter::Xlmr,
        "camembert" => PieceAdapter::Camembert,
        other => panic!("unknown adapter {other}"),
    };
    let cfg_json = load_json("bpe_parity_meta.json")["wheels"][tag]["tiny_config"].clone();
    let state_zip = std::fs::read(fixtures().join(&format!("tiny_{tag}_state.zip"))).unwrap();
    let weights = spacy_trf::torchzip::load_state_dict(&state_zip).unwrap();
    let device = spacy_trf::model::default_device();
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
    let enc = spacy_trf::model::RobertaEncoder::<spacy_trf::model::DefaultBackend>::from_state_dict(cfg, weights, &device).unwrap();
    // trainer-spec ids are pre-adapter (spp unk 0 / bos 1 / eos 2 for da+sl)
    let pipe = TransformerPipe::<spacy_trf::model::DefaultBackend>::from_parts_with_adapter(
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
    (pipe, doc_fixture)
}

fn check_doc_contract(tag: &str) {
    let spp = load_sp(&format!("{tag}_sp_model.bin"));
    let (pipe, doc_fixture) = build_pipe(tag, spp);
    assert_eq!(pipe.adapter(), match doc_fixture["adapter"].as_str().unwrap() {
        "xlmr" => PieceAdapter::Xlmr,
        _ => PieceAdapter::Camembert,
    });
    for doc in doc_fixture["docs"].as_array().unwrap() {
        let tokens: Vec<TokenInput> = doc["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| TokenInput::new(t["text"].as_str().unwrap(), t["is_space"].as_bool().unwrap(), t["prev_ws"].as_str().unwrap()))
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
fn da_doc_encoding_contract_matches_pipeline() {
    check_doc_contract("da");
}

#[test]
fn sl_doc_encoding_contract_matches_pipeline() {
    check_doc_contract("sl");
}

/// The contract also holds through the tiny synthetic model with a hand-built
/// token list (whitespace token -> 0 pieces, BOS/EOS single entries).
#[test]
fn tiny_bpe_doc_contract() {
    let spp = load_sp("tiny_sp_bpe_model.bin");
    let tokens = [
        TokenInput::new("abc", false, ""),
        TokenInput::new(" ", true, ""),
        TokenInput::new("ab ba", false, " "),
        TokenInput::new("  ", true, " "),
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
    // from the Python ground truth: "abc" -> [13], "ab ba" -> [6, 10, 6, 11]
    assert_eq!(ids, vec![1, 13, 6, 10, 6, 11, 2]);
    assert_eq!(lens, vec![1, 1, 0, 4, 0, 1]);
}
