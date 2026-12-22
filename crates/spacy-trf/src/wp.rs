//! WordPiece piece encoder, mirroring `curated_tokenizers.WordPieceProcessor`
//! (0.0.10, C++ core `wordpiece.cc/hh` + `_wordpiece.pyx` statically linked
//! into the wheels) plus the spaCy-side BERT preprocessing of
//! `spacy_curated_transformers/tokenization/wordpiece_encoder.py`
//! (`build_bert_wordpiece_encoder_v1` = the `BertWordpieceEncoder.v1`
//! architecture the zh/de/ca/it/pt/es trf wheels serialize as the
//! `wordpiece_encoder` blob node).
//!
//! The blob's `wordpiece_processor` attr is the newline-joined vocab list
//! (piece id = line index). `WordPieceProcessor.encode` walks the token one
//! greedy-longest-prefix match at a time: candidates are tried from the
//! longest prefix down to the EMPTY prefix (`reversed(range(len+1))`,
//! prefixes counted in Unicode characters), with `is_initial` only for the
//! first piece of a token and `##`-continuation lookups afterwards. A failed
//! match emits the sentinel id `-1` and stops; the caller
//! (`wordpiece_encoder_forward`) remaps `-1` to the `[UNK]` id. Note the
//! empty-prefix candidate: a vocab line "" (deepset German BERT vocab,
//! de_dep_news_trf id 26896) is an initial piece, so a token whose first
//! char has no vocab match encodes as `[<empty-piece-id>, -1]` — ported 1:1;
//! it terminates because after consuming the empty match the continuation
//! lookup runs with `is_initial=false` and the empty piece is not registered
//! there.
//!
//! Doc-encoding contract (`wordpiece_encoder_forward`): `[CLS] +
//! per-token piece ids + [SEP]`, one ragged length per token, whitespace
//! tokens contribute 0 pieces. Each non-whitespace token is encoded from
//! `token.text` (or `token.lower_` when `lowercase`) ALONE — the preceding
//! whitespace is NOT included (unlike byte-BPE), SentencePiece-style. The
//! spaCy-side BERT pipeline pre-splits the token on punctuation
//! (`_bert_preprocess`: ASCII punctuation ranges + Unicode category P*) and
//! encodes each chunk separately (each chunk starts as an initial piece).
//! Both shipping wordpiece wheels carry `lowercase=false` /
//! `strip_accents=false`; the flags are honored anyway so any future
//! uncased/accents-stripping wordpiece wheel behaves identically
//! (`_strip_accents`: NFD then drop Unicode category Mn).

use std::collections::HashMap;

use unicode_general_category::GeneralCategory;
use unicode_normalization::UnicodeNormalization;

use crate::{Error, Result};

/// WordPiece processor over a serialized BERT vocab (piece id = line index).
pub struct WordPiece {
    /// The vocab lines as serialized (with any `##` prefix); id = index.
    pieces: Vec<String>,
    /// `(piece-without-prefix, is_initial)` -> id.
    map: HashMap<(String, bool), i64>,
    /// `wordpiece_encoder` attrs `lowercase` / `strip_accents`.
    pub lowercase: bool,
    pub strip_accents: bool,
}

impl WordPiece {
    /// Build from the vocab lines (the raw `wordpiece_processor` payload
    /// split on `\n`) and the serialized encoder flags. `WordPieceProcessor`
    /// registers `##`-prefixed lines as continuation pieces, everything else
    /// (including the empty line) as initial pieces; duplicate lines are
    /// impossible by construction (id = line index) and are rejected.
    pub fn from_vocab(
        vocab: Vec<String>,
        lowercase: bool,
        strip_accents: bool,
    ) -> Result<Self> {
        let mut pieces: Vec<String> = Vec::with_capacity(vocab.len());
        let mut map = HashMap::with_capacity(vocab.len());
        for (id, line) in vocab.into_iter().enumerate() {
            let (piece, is_initial) = if let Some(stripped) = line.strip_prefix("##") {
                (stripped.to_string(), false)
            } else {
                (line.clone(), true)
            };
            if map
                .insert((piece.clone(), is_initial), id as i64)
                .is_some()
            {
                return Err(Error::BadModel(format!(
                    "duplicate wordpiece vocab entry {piece:?}"
                )));
            }
            pieces.push(line);
        }
        Ok(WordPiece {
            pieces,
            map,
            lowercase,
            strip_accents,
        })
    }

    /// Number of vocab entries (piece ids are `0..len`).
    pub fn vocab_len(&self) -> usize {
        self.pieces.len()
    }

    /// `WordPieceProcessor.get_initial`: id of a piece looked up as an
    /// INITIAL piece (`[CLS]`/`[SEP]`/`[UNK]`). Raises when absent.
    pub fn get_initial(&self, piece: &str) -> Result<i64> {
        self.map
            .get(&(piece.to_string(), true))
            .copied()
            .ok_or_else(|| {
                Error::BadModel(format!("wordpiece vocab has no initial piece {piece:?}"))
            })
    }

    /// id of a vocab piece (None when absent).
    pub fn piece_id(&self, piece: &str, is_initial: bool) -> Option<i64> {
        self.map.get(&(piece.to_string(), is_initial)).copied()
    }

    /// `WordPieceProcessor.encode`: `(ids, pieces)` where ids use the
    /// sentinel `-1` for a failed suffix match (piece `None`). Greedy
    /// longest-match-first INCLUDING the empty prefix, `##` continuations
    /// after the first piece.
    pub fn encode(&self, token: &str) -> (Vec<i64>, Vec<Option<String>>) {
        let chars: Vec<char> = token.chars().collect();
        let mut ids = Vec::new();
        let mut out = Vec::new();
        let mut prefix = String::new();
        let mut is_initial = true;
        let mut pos = 0usize;
        while pos < chars.len() {
            match self.find_longest_prefix(&chars[pos..], is_initial) {
                None => {
                    ids.push(-1);
                    out.push(None);
                    return (ids, out);
                }
                Some((plen, id)) => {
                    let chunk: String = chars[pos..pos + plen].iter().collect();
                    ids.push(id);
                    out.push(Some(format!("{prefix}{chunk}")));
                    pos += plen;
                    is_initial = false;
                    prefix = "##".to_string();
                }
            }
        }
        (ids, out)
    }

    /// `_find_longest_prefix`: longest vocab piece that is a prefix of
    /// `token` with the given initial flag. Prefix lengths are CHARACTER
    /// lengths (Python slices); the empty prefix participates in the search
    /// (matches an empty vocab line, see module docs).
    fn find_longest_prefix(&self, token: &[char], is_initial: bool) -> Option<(usize, i64)> {
        for plen in (0..=token.len()).rev() {
            let prefix: String = token[..plen].iter().collect();
            if let Some(&id) = self.map.get(&(prefix, is_initial)) {
                return Some((plen, id));
            }
        }
        None
    }

    /// The per-token part of `wordpiece_encoder_forward`: lowercase /
    /// strip-accents flags, `_bert_preprocess` punctuation splitting, greedy
    /// piece encoding per chunk, `-1` -> `unk_id` remap. (The `[CLS]`/`[SEP]`
    /// wrap lives in the pipeline, like the Python forward.)
    pub fn encode_token(&self, text: &str, unk_id: i64) -> Vec<i64> {
        let mut text = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };
        if self.strip_accents {
            text = strip_accents(&text);
        }
        let mut ids = Vec::new();
        for chunk in bert_preprocess(&text) {
            for id in self.encode(&chunk).0 {
                ids.push(if id == -1 { unk_id } else { id });
            }
        }
        ids
    }
}

/// `_is_bert_punctuation`: ASCII punctuation ranges (mirroring HF
/// transformers) or Unicode general category P*.
pub fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    if (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
    {
        return true;
    }
    matches!(
        unicode_general_category::get_general_category(ch),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
    )
}

/// `_bert_preprocess`: split a token on punctuation characters ('AWO-
/// Mitarbeiter' -> ['AWO', '-', 'Mitarbeiter']; each punctuation char is its
/// own chunk).
pub fn bert_preprocess(token: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut in_word = false;
    for ch in token.chars() {
        if is_bert_punctuation(ch) {
            tokens.push(ch.to_string());
            in_word = false;
        } else if in_word {
            if let Some(last) = tokens.last_mut() {
                last.push(ch);
            }
        } else {
            tokens.push(ch.to_string());
            in_word = true;
        }
    }
    tokens
}

/// `_strip_accents`: NFD decomposition, then drop Unicode category Mn
/// (nonspacing marks). Requires `unicode-normalization` + a general-category
/// table; both shipping wordpiece wheels carry `strip_accents=false`.
pub fn strip_accents(token: &str) -> String {
    token
        .nfd()
        .filter(|ch| {
            unicode_general_category::get_general_category(*ch)
                != GeneralCategory::NonspacingMark
        })
        .collect()
}
