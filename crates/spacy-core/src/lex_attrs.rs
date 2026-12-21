//! Port of `spacy/lang/lex_attrs.py` (plus the English overrides in
//! `spacy/lang/en/lex_attrs.py`), as applied by `Vocab._new_lexeme` via the
//! model's `lex_attr_getters`. Unicode predicates use the Python-exact
//! tables in `py_unicode` (Rust's `char` methods don't match `str` semantics).

use std::sync::LazyLock;

use crate::lex_attrs_data::{EN_NUM_WORDS, EN_ORDINAL_WORDS, TLDS, URL_PATTERN};
use crate::py_unicode;

/// Port of `_like_email = re.compile(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)").match`.
/// `re.match` anchors at the start only (not a full match), hence `^` here.
static LIKE_EMAIL: LazyLock<fancy_regex::Regex> =
    LazyLock::new(|| fancy_regex::Regex::new("^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+").unwrap());

/// Port of `URL_MATCH = re.compile("(?u)" + URL_PATTERN).match` from
/// `spacy/lang/tokenizer_exceptions.py`. The pattern itself carries `^`/`$`.
/// Needs fancy-regex for the negative-lookahead IP exclusions.
static URL_MATCH: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(&format!("(?u){URL_PATTERN}")).unwrap()
});

static TLDS_SET: LazyLock<std::collections::HashSet<&'static str>> =
    LazyLock::new(|| TLDS.iter().copied().collect());

static EN_NUM_WORDS_SET: LazyLock<std::collections::HashSet<&'static str>> =
    LazyLock::new(|| EN_NUM_WORDS.iter().copied().collect());

static EN_ORDINAL_WORDS_SET: LazyLock<std::collections::HashSet<&'static str>> =
    LazyLock::new(|| EN_ORDINAL_WORDS.iter().copied().collect());

/// Python `str.replace(",", "").replace(".", "")` semantics for like_num.
fn strip_commas_dots(s: &str) -> String {
    s.chars().filter(|&c| c != ',' && c != '.').collect()
}

/// Port of `spacy.lang.en.lex_attrs.like_num` (the English override that
/// ships with en_core_web_sm; replaces the generic `lex_attrs.like_num`).
pub fn like_num(text: &str) -> bool {
    let mut text = text;
    for sign in ["+", "-", "±", "~"] {
        if let Some(rest) = text.strip_prefix(sign) {
            text = rest;
            break;
        }
    }
    let text = strip_commas_dots(text);
    if py_unicode::py_is_digit_str(&text) {
        return true;
    }
    if text.matches('/').count() == 1 {
        if let Some((num, denom)) = text.split_once('/') {
            if py_unicode::py_is_digit_str(num) && py_unicode::py_is_digit_str(denom) {
                return true;
            }
        }
    }
    let text_lower = text.to_lowercase();
    if EN_NUM_WORDS_SET.contains(text_lower.as_str()) {
        return true;
    }
    if EN_ORDINAL_WORDS_SET.contains(text_lower.as_str()) {
        return true;
    }
    for suffix in ["st", "nd", "rd", "th"] {
        if let Some(base) = text_lower.strip_suffix(suffix) {
            if py_unicode::py_is_digit_str(base) {
                return true;
            }
        }
    }
    false
}

/// Port of `spacy.lang.lex_attrs.like_email`.
pub fn like_email(text: &str) -> bool {
    LIKE_EMAIL.is_match(text).unwrap_or(false)
}

/// Port of `spacy.lang.lex_attrs.like_url`.
pub fn like_url(text: &str) -> bool {
    // We're looking for things that function in text like URLs. So, valid URL
    // or not, anything they say http:// is going to be good.
    if text.starts_with("http://") || text.starts_with("https://") {
        return true;
    } else if text.starts_with("www.") && text.chars().count() >= 5 {
        return true;
    }
    // Python indexes text[0]/text[-1] here; an empty string would raise
    // IndexError in Python. Lexeme derivation never calls this on "" (the
    // empty lexeme is special-cased in vocab.pyx), so treat it as false.
    let first = match text.chars().next() {
        Some(c) => c,
        None => return false,
    };
    let last = match text.chars().next_back() {
        Some(c) => c,
        None => return false,
    };
    if first == '.' || last == '.' {
        return false;
    }
    if text.contains('@') {
        // prevent matches on e-mail addresses – check after splitting the text
        // to still allow URLs containing an '@' character (see #1715)
        return false;
    }
    if !text.contains('.') {
        return false;
    }
    // tld = text.rsplit(".", 1)[1].split(":", 1)[0]
    let after_last_dot = text.rsplit('.').next().unwrap_or("");
    let tld = after_last_dot.split(':').next().unwrap_or("");
    if tld.ends_with('/') {
        return true;
    }
    if py_unicode::py_is_alpha_str(tld) && TLDS_SET.contains(tld) {
        return true;
    }
    URL_MATCH.is_match(text).unwrap_or(false)
}

/// Port of `spacy.lang.lex_attrs.word_shape`.
pub fn word_shape(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() >= 100 {
        return "LONG".to_string();
    }
    let mut shape = String::new();
    let mut last = '\0';
    let mut seq: i32 = 0;
    for &c in &chars {
        let shape_char;
        if py_unicode::py_is_alpha(c) {
            if py_is_char_upper_for_shape(c) {
                shape_char = 'X';
            } else {
                shape_char = 'x';
            }
        } else if py_unicode::py_is_digit(c) {
            shape_char = 'd';
        } else {
            shape_char = c;
        }
        if shape_char == last {
            seq += 1;
        } else {
            seq = 0;
            last = shape_char;
        }
        if seq < 4 {
            shape.push(shape_char);
        }
    }
    shape
}

/// `char.isupper()` for the shape getter (Python char semantics: category Lu
/// or the char itself being an uppercase cased char — CPython uses
/// `Py_UNICODE_ISUPPER`, category Lu).
fn py_is_char_upper_for_shape(c: char) -> bool {
    py_unicode::py_char_is_upper(c)
}

/// Port of `spacy.lang.lex_attrs.lower` (Python `str.lower()`).
pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// Port of `spacy.lang.lex_attrs.prefix` (`string[0]`).
pub fn prefix(s: &str) -> &str {
    match s.chars().next() {
        Some(c) => &s[..c.len_utf8()],
        None => "",
    }
}

/// Port of `spacy.lang.lex_attrs.suffix` (`string[-3:]`).
pub fn suffix(s: &str) -> &str {
    if s.len() <= 3 {
        return s;
    }
    // last up to 3 chars, char-boundary safe
    let mut start = s.len();
    for _ in 0..3 {
        let prev = s[..start]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        start = prev;
    }
    &s[start..]
}

/// Port of `spacy.lang.lex_attrs.is_punct` (all chars category P*).
pub fn is_punct(text: &str) -> bool {
    for c in text.chars() {
        if !py_unicode::py_is_punct(c) {
            return false;
        }
    }
    true
}

/// Port of `spacy.lang.lex_attrs.is_ascii`.
pub fn is_ascii(text: &str) -> bool {
    text.chars().all(|c| (c as u32) < 128)
}

/// Port of `spacy.lang.lex_attrs.is_bracket`.
pub fn is_bracket(text: &str) -> bool {
    matches!(text, "(" | ")" | "[" | "]" | "{" | "}" | "<" | ">")
}

/// Port of `spacy.lang.lex_attrs.is_quote`.
pub fn is_quote(text: &str) -> bool {
    matches!(
        text,
        "\"" | "'" | "`" | "«" | "»" | "‘" | "’" | "‚" | "‛" | "“" | "”" | "„" | "‟" | "‹" | "›"
            | "❮" | "❯" | "''" | "``"
    )
}

/// Port of `spacy.lang.lex_attrs.is_left_punct`.
pub fn is_left_punct(text: &str) -> bool {
    matches!(
        text,
        "(" | "[" | "{" | "<" | "\"" | "'" | "«" | "‘" | "‚" | "‛" | "“" | "„" | "‟" | "‹" | "❮"
            | "``"
    )
}

/// Port of `spacy.lang.lex_attrs.is_right_punct`.
pub fn is_right_punct(text: &str) -> bool {
    matches!(text, ")" | "]" | "}" | ">" | "\"" | "'" | "»" | "’" | "”" | "›" | "❯" | "''")
}

/// Port of `spacy.lang.lex_attrs.is_currency` (all chars category Sc).
pub fn is_currency(text: &str) -> bool {
    for c in text.chars() {
        if !py_unicode::py_is_currency(c) {
            return false;
        }
    }
    true
}

/// Port of `spacy.lang.lex_attrs.is_alpha`.
pub fn is_alpha(s: &str) -> bool {
    py_unicode::py_is_alpha_str(s)
}

/// Port of `spacy.lang.lex_attrs.is_digit`.
pub fn is_digit(s: &str) -> bool {
    py_unicode::py_is_digit_str(s)
}

/// Port of `spacy.lang.lex_attrs.is_lower`.
pub fn is_lower(s: &str) -> bool {
    py_unicode::py_is_lower_str(s)
}

/// Port of `spacy.lang.lex_attrs.is_space`.
pub fn is_space(s: &str) -> bool {
    py_unicode::py_is_space_str(s)
}

/// Port of `spacy.lang.lex_attrs.is_title`.
pub fn is_title(s: &str) -> bool {
    py_unicode::py_is_title_str(s)
}

/// Port of `spacy.lang.lex_attrs.is_upper`.
pub fn is_upper(s: &str) -> bool {
    py_unicode::py_is_upper_str(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_num_english() {
        assert!(like_num("10.9"));
        assert!(like_num("10"));
        assert!(like_num("ten"));
        assert!(like_num("1/2"));
        assert!(like_num("-5"));
        assert!(like_num("±3"));
        assert!(like_num("1,000,000"));
        assert!(like_num("1st"));
        assert!(like_num("22nd"));
        assert!(like_num("third"));
        assert!(!like_num("apple"));
        assert!(!like_num("1/2/3"));
        assert!(like_num("1."));
        assert!(like_num("0"));
    }

    #[test]
    fn like_email_cases() {
        assert!(like_email("user@example.com"));
        assert!(like_email("first.last+tag@sub-domain.io"));
        assert!(!like_email("not-an-email"));
        assert!(like_email("a@b.c")); // match is anchored at start only
        assert!(like_email("user@example.com is here")); // not fullmatch
        assert!(!like_email("@example.com"));
        assert!(!like_email("user@"));
    }

    #[test]
    fn like_url_cases() {
        assert!(like_url("http://example.com"));
        assert!(like_url("https://foo.bar/baz"));
        assert!(like_url("www.google.com"));
        assert!(like_url("example.com"));
        assert!(like_url("example.com/"));
        assert!(like_url("example.co.uk:8080/path"));
        assert!(!like_url("example."));
        assert!(!like_url(".example"));
        assert!(!like_url("e@xample.com"));
        assert!(!like_url("nodot"));
        assert!(!like_url("foo@bar.baz.com/x@y")); // contains @ → false
    }

    #[test]
    fn shapes() {
        assert_eq!(word_shape("Hello"), "Xxxxx");
        assert_eq!(word_shape("HELLO"), "XXXX");
        assert_eq!(word_shape("123"), "ddd");
        assert_eq!(word_shape("AaaaAAAAA"), "XxxxXXXX");
        assert_eq!(word_shape("..."), "...");
        assert_eq!(word_shape("über"), "xxxx");
        assert_eq!(word_shape("北京"), "xx");
        let long: String = "a".repeat(100);
        assert_eq!(word_shape(&long), "LONG");
    }

    #[test]
    fn prefix_suffix() {
        assert_eq!(prefix("hello"), "h");
        assert_eq!(suffix("hello"), "llo");
        assert_eq!(suffix("ab"), "ab");
        assert_eq!(suffix("abc"), "abc");
        assert_eq!(prefix("ümlaut"), "ü");
    }

    #[test]
    fn unicode_predicates() {
        assert!(is_punct("!?"));
        assert!(!is_punct("a!"));
        assert!(is_space(" \t\n\u{001c}")); // Python isspace includes U+001C
        assert!(is_digit("123"));
        assert!(is_digit("²")); // Python isdigit: superscript two
        assert!(!is_digit("½"));
        assert!(is_alpha("café"));
        assert!(!is_alpha("Ⅷ")); // Nl: not Python isalpha
        assert!(is_lower("hello"));
        assert!(is_upper("HELLO"));
        assert!(is_title("Hello"));
        assert!(is_title("Hello"));
        assert!(!is_lower("helloA"));
        assert!(is_currency("$€¥"));
        assert!(!is_currency("$a"));
    }
}
