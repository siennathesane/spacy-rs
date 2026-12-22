//! Port of `spacy/lang/zh/__init__.py` — the one language in spaCy v3.8.21
//! whose tokenizer is custom code instead of composed regexes.
//!
//! `ChineseTokenizer` supports three segmenters: "char" (default, no external
//! dependency), "jieba" and "pkuseg" (both require optional third-party
//! libraries and are out of scope, mirroring the ja/ko/th/vi exclusions).
//! The char segmenter splits the text into individual characters and
//! reconstructs the Doc via `spacy.util.get_words_and_spaces`, so that is
//! exactly what this port does. `ChineseDefaults` carry no tokenizer
//! exceptions, no prefixes/suffixes/infixes, no token_match and no url_match
//! (see `data/lang/zh.json` — stop words and like_num lists only).

use super::{try_rules, Error, LangRules, Result};
use spacy_core::{Doc, Vocab};
use std::sync::Arc;

/// Port of `ChineseTokenizer.__call__` with `segmenter == "char"`:
///
/// ```python
/// words = list(text)
/// words, spaces = util.get_words_and_spaces(words, text)
/// return Doc(self.vocab, words=words, spaces=spaces)
/// ```
pub fn tokenize(vocab: &Arc<Vocab>, text: &str) -> Result<Doc> {
    let words: Vec<&str> = text
        .char_indices()
        .map(|(i, c)| &text[i..i + c.len_utf8()])
        .collect();
    let (words, spaces) = get_words_spaces(&words, text)?;
    Ok(Doc::from_words_spaces(vocab, &words, &spaces))
}

/// The zh `Defaults` data (stop words, like_num lists; no tokenizer rules).
pub fn rules() -> LangRules {
    try_rules("zh").expect("embedded zh tokenizer rules are valid")
}

/// Port of `spacy.util.get_words_and_spaces` (Errors.E194 on mismatch).
///
/// Python operates on code-point offsets; the byte-offset bookkeeping here is
/// equivalent because every word is (by construction) a substring of `text`,
/// and slicing at `text_pos` only ever happens on char boundaries (`text_pos`
/// advances by slice lengths and by 1 only when `text[text_pos..]` starts
/// with the single-byte `' '`).
pub fn get_words_spaces<'a>(words: &[&'a str], text: &'a str) -> Result<(Vec<&'a str>, Vec<bool>)> {
    // E194 check: "".join("".join(words).split()) != "".join(text.split())
    // (Python str.split() with no args splits on str.isspace() runs and drops
    // the pieces; rejoining with "" is just whitespace removal, which uses
    // py_isspace for the U+001C-U+001F difference vs Rust char::is_whitespace.)
    let squash = |s: &str| -> String {
        s.chars().filter(|c| !crate::py_isspace(*c)).collect()
    };
    if squash(words.concat().as_str()) != squash(text) {
        return Err(Error::Segmentation(format!(
            "cannot align segmented words with the original text (Errors.E194): {words:?} vs {text:?}"
        )));
    }

    let mut text_words: Vec<&'a str> = Vec::new();
    let mut text_spaces: Vec<bool> = Vec::new();
    let mut text_pos = 0usize;
    // norm_words = [word for word in words if not word.isspace()]
    // (Python "".isspace() is False, so empty words are kept.)
    let norm_words: Vec<&'a str> = words
        .iter()
        .copied()
        .filter(|w| !(!w.is_empty() && w.chars().all(crate::py_isspace)))
        .collect();
    for word in norm_words {
        let word_start = text[text_pos..].find(word).ok_or_else(|| {
            Error::Segmentation(format!(
                "cannot align segmented words with the original text (Errors.E194): {word:?} not found after byte {text_pos}"
            ))
        })?;
        if word_start > 0 {
            text_words.push(&text[text_pos..text_pos + word_start]);
            text_spaces.push(false);
            text_pos += word_start;
        }
        text_words.push(word);
        text_spaces.push(false);
        text_pos += word.len();
        if text_pos < text.len() && text[text_pos..].starts_with(' ') {
            *text_spaces.last_mut().expect("at least one word pushed") = true;
            text_pos += 1;
        }
    }
    if text_pos < text.len() {
        text_words.push(&text[text_pos..]);
        text_spaces.push(false);
    }
    Ok((text_words, text_spaces))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tokenizer;

    #[test]
    fn char_segmentation_matches_python_shape() {
        // Ground truth: spacy.blank("zh").tokenizer("你好世界") ->
        //   ['你','好','世','界'] [False,False,False,False]
        // get_words_and_spaces DROPS whitespace words and marks the
        // preceding token's trailing space instead (no whitespace tokens).
        let vocab = Vocab::new();
        let doc = tokenize(&vocab, "你好世界").unwrap();
        assert_eq!(doc.len(), 4);
        assert_eq!(doc.spaces, [false, false, false, false]);
        assert_eq!(doc.text(), "你好世界");

        let doc = tokenize(&vocab, "你好 世界。").unwrap();
        assert_eq!(
            (0..doc.len()).map(|i| doc.word(i).to_string()).collect::<Vec<_>>(),
            ["你", "好", "世", "界", "。"]
        );
        assert_eq!(doc.spaces, [false, true, false, false, false]);

        let doc = tokenize(&vocab, "a b").unwrap();
        assert_eq!((0..doc.len()).map(|i| doc.word(i).to_string()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(doc.spaces, [true, false]);
    }

    #[test]
    fn get_words_spaces_alignment() {
        let (w, s) = get_words_spaces(&["你", "好", "世", "界"], "你好世界").unwrap();
        assert_eq!(w, ["你", "好", "世", "界"]);
        assert_eq!(s, [false, false, false, false]);
        // whitespace words are dropped; the space becomes the previous
        // token's trailing-space flag
        let (w, s) = get_words_spaces(&["a", " ", "b"], "a b").unwrap();
        assert_eq!(w, ["a", "b"]);
        assert_eq!(s, [true, false]);
        // non-space whitespace (not a single ASCII space) in the text
        // becomes an aligned chunk between words
        let (w, s) = get_words_spaces(&["a", "b"], "a\n\tb").unwrap();
        assert_eq!(w, ["a", "\n\t", "b"]);
        assert_eq!(s, [false, false, false]);
        // E194 on mismatch
        assert!(get_words_spaces(&["a", "b"], "ab c").is_err());
        // rules() builds a usable tokenizer shell (stop words present)
        let tok = Tokenizer::new(Vocab::new(), rules());
        assert!(!tok.rules.stop_words.is_empty());
    }
}
