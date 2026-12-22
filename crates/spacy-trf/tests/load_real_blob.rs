//! M2 smoke test against the REAL en_core_web_trf blob in the venv (497 MB,
//! not committed). Ignored by default; run with:
//!   cargo test -p spacy-trf --test load_real_blob -- --ignored --nocapture

use spacy_trf::blob::parse_trf_blob;
use spacy_trf::model::{default_device, RobertaConfig};
use spacy_trf::pipeline::PieceEncoder;

const BLOB: &str = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_trf/en_core_web_trf-3.8.0/transformer/model";

#[test]
#[ignore]
fn parse_real_en_core_web_trf_blob() {
    let bytes = std::fs::read(BLOB).expect("venv blob present");
    let blob = parse_trf_blob(&bytes).expect("blob parses");
    let PieceEncoder::ByteBpe(bbpe) = &blob.piece_encoder else {
        panic!("expected byte_bpe_encoder in en_core_web_trf");
    };
    println!("vocab: {} pieces", bbpe.vocab_len());
    println!("special: bos={} eos={} unk={}", blob.bos_piece, blob.eos_piece, blob.unk_piece);
    println!("stride={} window={} batch_size={} width={}", blob.stride, blob.window, blob.batch_size, blob.width);
    println!("tensors: {}", blob.weights.len());
    let total: usize = blob.weights.iter().map(|t| t.data.len()).sum();
    println!("total f32 elements: {} ({:.1}M params)", total, total as f32 / 1e6);
    for t in blob.weights.iter().take(5) {
        println!("  {} {:?} {} elems", t.name, t.shape, t.data.len());
    }
    assert_eq!(bbpe.vocab_len(), 50265);
    assert_eq!((blob.stride, blob.window, blob.batch_size), (104, 144, 384));
    assert_eq!(blob.width, 768);
    assert_eq!(blob.weights.len(), 149);
    // bos/eos/unk ids for roberta
    assert_eq!(bbpe.piece_id("<s>"), Some(0));
    assert_eq!(bbpe.piece_id("</s>"), Some(2));
    assert_eq!(bbpe.piece_id("<unk>"), Some(3));

    // Build the burn encoder from the real weights (loads all 199 tensors).
    let enc = spacy_trf::model::RobertaEncoder::from_state_dict(
        RobertaConfig::roberta_base(),
        blob.weights,
        &default_device(),
    )
    .expect("encoder builds");
    assert_eq!(enc.config().num_hidden_layers, 12);
    println!("burn encoder loaded");

    // Forward a tiny known input: [bos, " Hello"=20920, eos]
    let ids = vec![0i64, 20920, 2];
    let out = enc.forward_seq(&ids);
    let data = out.to_data();
    let vals = data.try_to_vec::<f32>().expect("f32");
    let dims = out.dims().to_vec();
    assert_eq!(dims, vec![3, 768]);
    let norm: f32 = (0..768).map(|c| vals[c] * vals[c]).sum::<f32>().sqrt();
    println!("first real-token hidden row L2 norm: {norm:.4}");
    println!("first 6 values: {:?}", &vals[..6]);
}
