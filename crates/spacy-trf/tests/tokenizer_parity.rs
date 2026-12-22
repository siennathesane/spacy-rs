//! M4 (part 1): ByteBPE parity vs `curated_tokenizers.ByteBPEProcessor`
//! ground truth, using the exact vocab/merges shipped in
//! en_core_web_trf-3.8.0 (committed fixtures, venv-free).

use std::collections::HashMap;

use spacy_trf::bbpe::{encode_doc, ByteBpe};

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn build_bbpe() -> ByteBpe {
    let vocab: HashMap<String, i64> = serde_json::from_str(&std::fs::read_to_string(
        fixtures().join("roberta_vocab.json"),
    ).unwrap())
    .unwrap();
    let merges = std::fs::read_to_string(fixtures().join("roberta_merges.txt"))
        .unwrap()
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (a, b) = l.split_once(' ').expect("merge line format");
            (a.to_string(), b.to_string())
        })
        .collect();
    ByteBpe::new(vocab, merges)
}

#[test]
fn byte_bpe_matches_curated_tokenizers() {
    let bbpe = build_bbpe();
    assert_eq!(bbpe.vocab_len(), 50265);
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("tokenizer_cases.json")).unwrap())
            .unwrap();
    let texts = cases["texts"].as_array().unwrap();
    let expected_ids = cases["ids"].as_array().unwrap();
    let expected_pieces = cases["pieces"].as_array().unwrap();
    let unk_id = cases["unk_id"].as_i64().unwrap();
    let mut mismatches = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        let text = text.as_str().unwrap();
        let exp_ids: Vec<i64> = expected_ids[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let exp_pieces: Vec<String> = expected_pieces[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let got_pieces = bbpe.encode_pieces(text);
        let got_ids = bbpe.encode(text, unk_id);
        if got_pieces != exp_pieces || got_ids != exp_ids {
            mismatches.push(format!(
                "{text:?}: got {got_pieces:?} ids {got_ids:?}, want {exp_pieces:?} ids {exp_ids:?}"
            ));
        }
    }
    if !mismatches.is_empty() {
        panic!("{} BPE mismatches:\n{}", mismatches.len(), mismatches.join("\n"));
    }
}

#[test]
fn doc_encoding_contract_bos_eos_and_ws_lengths() {
    // `byte_bpe_encoder_forward` contract on a doc with a whitespace token.
    // "One paragraph.\n\nAnother..." — spaCy tokenizes "\n\n" as its own
    // whitespace token; it must contribute a 0-length entry and no pieces.
    let bbpe = build_bbpe();
    let bos = bbpe.piece_id("<s>").unwrap();
    let eos = bbpe.piece_id("</s>").unwrap();
    let unk = bbpe.piece_id("<unk>").unwrap();

    let tokens = [
        ("One", false),
        ("paragraph.", false),
        ("\n\n", true),
        ("Another", false),
        ("paragraph", false),
        ("after", false),
        ("two", false),
        ("newlines.", false),
    ];
    let ws = ["", " ", "", "", " ", " ", " ", ""]; // trailing ws of prev token
    let (ids, lens) = encode_doc(&bbpe, bos, eos, unk, &tokens, &ws).unwrap();
    assert_eq!(ids.first(), Some(&bos));
    assert_eq!(ids.last(), Some(&eos));
    assert_eq!(lens.first(), Some(&1));
    assert_eq!(lens.last(), Some(&1));
    assert_eq!(lens.len(), tokens.len() + 2);
    assert_eq!(lens[3], 0, "whitespace token contributes zero pieces");
    assert_eq!(
        ids.len() as i64,
        lens.iter().sum::<i64>(),
        "lengths sum to piece count"
    );
    // token 0 has no leading whitespace -> piece for "One" (no G-table byte)
    let one = &ids[1..1 + lens[1] as usize];
    assert_eq!(*one.first().unwrap(), bbpe.piece_id("One").unwrap());
    // token 1 encodes " paragraph." (leading space preserved)
    let para = &ids[1 + lens[1] as usize..][..lens[2] as usize];
    assert_eq!(*para.first().unwrap(), bbpe.piece_id("Ġparagraph").unwrap());
}
