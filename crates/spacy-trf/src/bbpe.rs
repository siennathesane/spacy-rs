//! GPT-2/RoBERTa byte-level BPE, mirroring `curated_tokenizers.ByteBPEProcessor`
//! (the piece encoder serialized inside trf model wheels, `bbpe_encoder.py`).
//!
//! Semantics (verified against the compiled `curated_tokenizers._bbpe` on the
//! en_core_web_trf blob): each input string's UTF-8 bytes are mapped through
//! the GPT-2 byte->unicode table, then the standard lowest-rank BPE merge
//! loop runs over the whole string (no regex pre-tokenization, no
//! lower-casing). Unknown pieces map to the `unk` id; the RoBERTa vocab
//! contains every single byte character, so this only triggers for
//! degenerate tables.
//!
//! The spaCy-side contract (`byte_bpe_encoder_forward`): `[BOS] + per-token
//! piece ids + [EOS]`, where each non-whitespace token is encoded from
//! `previous_token.whitespace + token.text` (GPT-2 keeps the preceding space)
//! and whitespace tokens contribute a 0-length entry. See `pipeline.rs`.

use std::collections::HashMap;

use crate::{Error, Result};

/// Byte -> unicode-char table from the original GPT-2 release (used by
/// RoBERTa); every one of the 256 bytes has a printable stand-in.
fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(33..=126); // '!'..'~'
    bs.extend(161..=172); // ¡..¬
    bs.extend(174..=255); // ®..ÿ
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        table[b as usize] = char::from_u32(c).expect("gpt2 byte map codepoint");
    }
    table
}

/// Byte-level BPE processor: vocab + merge ranks.
pub struct ByteBpe {
    vocab: HashMap<String, i64>,
    ranks: HashMap<(String, String), usize>,
    byte_map: [char; 256],
}

impl ByteBpe {
    pub fn new(vocab: HashMap<String, i64>, merges: Vec<(String, String)>) -> Self {
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, (a, b)) in merges.into_iter().enumerate() {
            ranks.insert((a, b), rank);
        }
        ByteBpe {
            vocab,
            ranks,
            byte_map: gpt2_byte_to_unicode(),
        }
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// id of a vocab piece (None when absent).
    pub fn piece_id(&self, piece: &str) -> Option<i64> {
        self.vocab.get(piece).copied()
    }

    /// Byte-level BPE over one string -> piece ids (`encode_as_ids`).
    pub fn encode(&self, text: &str, unk_id: i64) -> Vec<i64> {
        self.encode_pieces(text)
            .into_iter()
            .map(|p| self.vocab.get(&p).copied().unwrap_or(unk_id))
            .collect()
    }

    /// Byte-level BPE over one string -> piece strings (`encode_as_pieces`).
    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        let mut word: Vec<String> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_map[b as usize].to_string())
            .collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            // lowest-rank adjacent pair (strict `<` keeps the leftmost pair
            // on ties; ranks are unique per pair so this never matters)
            let mut best_rank = usize::MAX;
            let mut best_i = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_i = i;
                    }
                }
            }
            if best_i == usize::MAX {
                break;
            }
            let a = word[best_i].clone();
            let b = word[best_i + 1].clone();
            let mut merged: Vec<String> = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    // merge every non-overlapping occurrence left-to-right
                    let joined = format!("{a}{b}");
                    merged.push(joined);
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
            if word.len() == 1 {
                break;
            }
        }
        word
    }
}

/// Sanity-check helper used by tests: the full doc-level encoding contract of
/// `byte_bpe_encoder_forward` (BOS + per-token pieces with per-token lengths +
/// EOS). `tokens` are (text, is_space); `prev_ws[i]` is the trailing
/// whitespace string of token i-1 ("" for i == 0).
pub fn encode_doc(
    bbpe: &ByteBpe,
    bos_id: i64,
    eos_id: i64,
    unk_id: i64,
    tokens: &[(&str, bool)],
    prev_ws: &[&str],
) -> Result<(Vec<i64>, Vec<i64>)> {
    if tokens.len() != prev_ws.len() {
        return Err(Error::BadInput(format!(
            "token/prev_ws length mismatch: {} vs {}",
            tokens.len(),
            prev_ws.len()
        )));
    }
    let mut ids = vec![bos_id];
    let mut lens = vec![1i64];
    for (i, (text, is_space)) in tokens.iter().enumerate() {
        let pieces = if *is_space {
            Vec::new()
        } else {
            let mut joined = String::with_capacity(prev_ws[i].len() + text.len());
            joined.push_str(prev_ws[i]);
            joined.push_str(text);
            bbpe.encode(&joined, unk_id)
        };
        lens.push(pieces.len() as i64);
        ids.extend(pieces);
    }
    ids.push(eos_id);
    lens.push(1);
    Ok((ids, lens))
}
