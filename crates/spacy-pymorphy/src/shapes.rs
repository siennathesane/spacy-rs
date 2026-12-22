//! Port of `pymorphy3.shapes` (`is_latin`, `is_punctuation`,
//! `is_roman_number`) plus the `NumberAnalyzer` int/float shape checks.
//! Python semantics use the ORIGINAL (non-lowercased) token for all of
//! these checks.

use unicode_general_category::{get_general_category, GeneralCategory};

/// `unicodedata.name(ch)` contains "LATIN". Implemented over the letter
/// blocks whose Unicode names carry "LATIN" (Basic Latin through Latin
/// Extended-F, IPA/phonetic Latin, fullwidth forms, letterlike symbols
/// included via Latin-1). Characters outside these blocks (math
/// alphanumerics, circled forms, PUA) are treated as non-Latin; for the
/// lemmatizer this is lemma-safe: a LATN-vs-UNKN disagreement yields the
/// identical normal_form (the token itself).
pub fn is_latin_char(ch: char) -> bool {
    match ch {
        'a'..='z' | 'A'..='Z' => true,
        // Latin-1 supplement letters (excludes U+00D7 U+00F7 signs and the
        // ordinal indicators U+00AA U+00BA, whose names lack "LATIN")
        '\u{00C0}'..='\u{00D6}' | '\u{00D8}'..='\u{00F6}' | '\u{00F8}'..='\u{00FF}' => true,
        // Latin Extended-A / Extended-B
        '\u{0100}'..='\u{017F}' | '\u{0180}'..='\u{024F}' => true,
        // IPA extensions + phonetic extensions (all named "LATIN LETTER ...")
        '\u{0250}'..='\u{02AF}' | '\u{1D00}'..='\u{1D7F}' | '\u{1D80}'..='\u{1DBF}' => true,
        // Latin Extended Additional / C / D / E
        '\u{1E00}'..='\u{1EFF}' | '\u{2C60}'..='\u{2C7F}' | '\u{A720}'..='\u{A7FF}'
        | '\u{AB30}'..='\u{AB6F}' => true,
        // halfwidth & fullwidth forms carry "HALFWIDTH/FULLWIDTH LATIN ..."
        '\u{FF21}'..='\u{FF3A}' | '\u{FF41}'..='\u{FF5A}' => true,
        _ => false,
    }
}

/// `shapes.is_latin`
pub fn is_latin(token: &str) -> bool {
    let mut any_alpha = false;
    for ch in token.chars() {
        if ch.is_alphabetic() {
            any_alpha = true;
            if !is_latin_char(ch) {
                return false;
            }
        }
    }
    any_alpha
}

/// `str.isspace()` (includes Python's extra \x1c..\x1f range).
fn py_isspace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&ch)
}

/// `shapes.is_punctuation`: non-empty, not all-space, every non-space char
/// has Unicode general category P*.
pub fn is_punctuation(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    let mut all_space = true;
    for ch in token.chars() {
        if !py_isspace(ch) {
            all_space = false;
            if !matches!(
                get_general_category(ch),
                GeneralCategory::ConnectorPunctuation | GeneralCategory::DashPunctuation
                    | GeneralCategory::OpenPunctuation | GeneralCategory::ClosePunctuation
                    | GeneralCategory::InitialPunctuation | GeneralCategory::FinalPunctuation
                    | GeneralCategory::OtherPunctuation
            ) {
                return false;
            }
        }
    }
    !all_space
}

/// `shapes.is_roman_number`: full match of
/// `M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})` IGNORECASE.
/// Implemented as an explicit backtracking matcher (the regex's `D?C{0,3}`
/// can backtrack into `XC` chains, e.g. "DCXC" matches). Python's `$`
/// also matches before one trailing newline; tokens never contain newlines
/// but the port keeps the semantics.
pub fn is_roman_number(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    let chars: Vec<char> = token.to_lowercase().chars().collect();
    let mut ends = vec![chars.len()];
    if chars.last() == Some(&'\n') {
        ends.push(chars.len() - 1);
    }
    ends.iter().any(|&end| {
        if end > chars.len() {
            return false;
        }
        let s = &chars[..end];
        // M{0,4}
        for m in (0..=4).rev() {
            if s.len() < m || s[..m].iter().any(|&c| c != 'm') {
                continue;
            }
            for &p1 in hundreds_ends(s, m).iter() {
                for &p2 in tens_ends(s, p1).iter() {
                    for &p3 in ones_ends(s, p2).iter() {
                        if p3 == s.len() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    })
}

/// (CM|CD|D?C{0,3}) — all end positions.
fn hundreds_ends(s: &[char], start: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    if starts_with_at(s, start, "cm") {
        ends.push(start + 2);
    }
    if starts_with_at(s, start, "cd") {
        ends.push(start + 2);
    }
    // D?C{0,3}: optional 'd' (greedy first), then 0..3 'c' (greedy first;
    // 0 repetitions always allowed so the greedy count always exists)
    for d in [1usize, 0] {
        let p = start + d;
        if d == 1 && s.get(start) != Some(&'d') {
            continue;
        }
        let max_c = (0..=3)
            .rev()
            .find(|&c| s[p..].len() >= c && s[p..p + c].iter().all(|&ch| ch == 'c'))
            .unwrap_or(0);
        ends.push(p + max_c);
    }
    ends
}

/// (XC|XL|L?X{0,3}) — all end positions.
fn tens_ends(s: &[char], start: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    if starts_with_at(s, start, "xc") {
        ends.push(start + 2);
    }
    if starts_with_at(s, start, "xl") {
        ends.push(start + 2);
    }
    for l in [1usize, 0] {
        let p = start + l;
        if l == 1 && s.get(start) != Some(&'l') {
            continue;
        }
        let max_x = (0..=3)
            .rev()
            .find(|&c| s[p..].len() >= c && s[p..p + c].iter().all(|&ch| ch == 'x'));
        if let Some(c) = max_x {
            ends.push(p + c);
        } else {
            ends.push(p);
        }
    }
    ends
}

/// (IX|IV|V?I{0,3}) — all end positions.
fn ones_ends(s: &[char], start: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    if starts_with_at(s, start, "ix") {
        ends.push(start + 2);
    }
    if starts_with_at(s, start, "iv") {
        ends.push(start + 2);
    }
    for v in [1usize, 0] {
        let p = start + v;
        if v == 1 && s.get(start) != Some(&'v') {
            continue;
        }
        let max_i = (0..=3)
            .rev()
            .find(|&c| s[p..].len() >= c && s[p..p + c].iter().all(|&ch| ch == 'i'));
        if let Some(c) = max_i {
            ends.push(p + c);
        } else {
            ends.push(p);
        }
    }
    ends
}

fn starts_with_at(s: &[char], pos: usize, needle: &str) -> bool {
    let n: Vec<char> = needle.chars().collect();
    s.len() >= pos + n.len() && s[pos..pos + n.len()] == n[..]
}

fn is_py_decimal(ch: char) -> bool {
    // Python int() accepts Unicode category Nd digits.
    matches!(
        unicode_general_category::get_general_category(ch),
        GeneralCategory::DecimalNumber
    )
}

/// `int(word)` success check (sign, Nd digits, single underscores between
/// digits, surrounding whitespace).
pub fn py_int_parses(word: &str) -> bool {
    let t = word.trim();
    let t = t.strip_prefix('+').or_else(|| t.strip_prefix('-')).unwrap_or(t);
    if t.is_empty() {
        return false;
    }
    let chars: Vec<char> = t.chars().collect();
    let mut prev_underscore = false;
    let mut prev_digit = false;
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            // underscores must sit between digits (no leading/trailing/double)
            if prev_underscore || !prev_digit || i + 1 == chars.len() {
                return false;
            }
            prev_underscore = true;
        } else if is_py_decimal(ch) {
            prev_underscore = false;
            prev_digit = true;
        } else {
            return false;
        }
    }
    prev_digit
}

/// `float(word.replace(',', '.'))` success check: standard Python float
/// grammar (sign, digits with optional single fraction, exponent,
/// inf/infinity/nan case-insensitive, underscores between digits,
/// surrounding whitespace).
pub fn py_float_parses(word: &str) -> bool {
    let t = word.trim();
    let t = t
        .strip_prefix('+')
        .or_else(|| t.strip_prefix('-'))
        .unwrap_or(t);
    if t.is_empty() {
        return false;
    }
    let lower = t.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" || lower == "nan" {
        return true;
    }
    let chars: Vec<char> = lower.chars().collect();
    let mut i = 0usize;
    let mut total_digits = 0usize;

    // mantissa part: digits [. digits] | . digits
    let mut saw_dot = false;
    let mut prev_underscore = false;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_digit() {
            total_digits += 1;
            prev_underscore = false;
        } else if ch == '_' {
            // underscores must sit between digits
            if prev_underscore || total_digits == 0 {
                return false;
            }
            prev_underscore = true;
        } else if ch == '.' && !saw_dot {
            saw_dot = true;
            prev_underscore = false;
        } else {
            break;
        }
        i += 1;
    }
    if prev_underscore {
        return false; // trailing underscore
    }
    if total_digits == 0 {
        return false; // ".5" with no leading digits is covered: '.' consumed,
                      // but then no digits either side
    }
    // Exponent part (only plain 'e'; already lowercased).
    if i < chars.len() && chars[i] == 'e' {
        i += 1;
        if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        prev_underscore = false;
        while i < chars.len() {
            let ch = chars[i];
            if ch.is_ascii_digit() {
                exp_digits += 1;
                prev_underscore = false;
            } else if ch == '_' {
                if prev_underscore || exp_digits == 0 {
                    return false;
                }
                prev_underscore = true;
            } else {
                break;
            }
            i += 1;
        }
        if prev_underscore || exp_digits == 0 {
            return false;
        }
    }
    i == chars.len()
}

/// True if the token contains at least one '-'.
pub fn contains_hyphen(word: &[char]) -> bool {
    word.contains(&'-')
}
