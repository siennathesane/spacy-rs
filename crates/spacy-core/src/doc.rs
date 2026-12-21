//! Port of `spacy/tokens/doc.pyx`, `token.pyx` and `span.pyx` (inference
//! parts): Doc construction from words/spaces, token attribute semantics,
//! entity IOB arrays, dependency heads and sentence boundaries.

use std::sync::Arc;

use spacy_strings::HashT;

use crate::vocab::Vocab;
use crate::{Error, Result, UNSET};

/// Port of `Token.iob_strings` (`attrs.IOB_STRINGS`): index == `TokenC.ent_iob`.
const IOB_STRINGS: [&str; 4] = ["", "I", "O", "B"];

/// One entity: token range [start, end) + label hash. `Ent` values are
/// derived from the doc's `ent_iob`/`ent_type` arrays exactly like the
/// `Doc.ents` property in doc.pyx; NER sets entities as (start, end, label)
/// spans via `Doc::set_ents`, matching the `ents` setter / `set_ents` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ent {
    pub start: usize,
    pub end: usize,
    pub label: HashT,
    pub kb_id: HashT,
}

/// Port of `spacy.tokens.Doc`. Attribute arrays are token-indexed, matching
/// the Cython layout (`TokenC` array). Unset annotations stay at UNSET (0 —
/// see the `UNSET` docs in lib.rs for what 0 means per attribute).
pub struct Doc {
    pub vocab: Arc<Vocab>,
    /// Token orth hashes (`words`).
    pub words: Vec<HashT>,
    /// Trailing whitespace per token (`TokenC.spacy`).
    pub spaces: Vec<bool>,
    /// `TokenC.norm` — token-level NORM override, 0 = unset (use the lexeme
    /// norm). The tokenizer sets this for fused exception tokens whose rule
    /// carries NORM (e.g. NBSP → "  "); token.norm reads the override first,
    /// exactly like token.pyx (`c.norm if c.norm != 0 else c.lex.norm`).
    pub norms_override: Vec<HashT>,
    /// Cached `"".join(t.text_with_ws)` — identical to the Cython `Doc.text`
    /// property (derived from words + spaces).
    text: String,
    /// `TokenC.idx` — character offset of each token in the doc
    /// (`idx[i] = idx[i-1] + len(word[i-1]) + spacy[i-1]`, char lengths).
    pub idx: Vec<usize>,
    pub tags: Vec<HashT>,
    pub pos: Vec<HashT>,
    pub lemmas: Vec<HashT>,
    pub morphs: Vec<HashT>,
    /// Head token index (absolute); root points at itself. Unset heads
    /// point at self. Mirrors `TokenC.head` (which stores a relative offset;
    /// `Token.head` resolves `doc[i + head]`, returning self when dep is
    /// unset). Pipes write absolute indices here.
    pub heads: Vec<usize>,
    pub deps: Vec<HashT>,
    /// `TokenC.ent_iob`: 0="" (unset), 1="I", 2="O", 3="B".
    ent_iob: Vec<u8>,
    /// `TokenC.ent_type`.
    ent_type: Vec<HashT>,
    /// `TokenC.ent_kb_id`.
    ent_kb_id: Vec<HashT>,
    /// `TokenC.sent_start` tri-state: 1 = sentence start, -1 = explicitly
    /// not a start, 0 = unset (`is_sent_start` → None). Token 0 is set to 1
    /// at construction (doc.pyx push_back / issue #2869).
    sent_start: Vec<i8>,
    pub cats: std::collections::HashMap<String, f32>,
}

impl Doc {
    /// The tokenizer's entry point (mirrors `Doc(vocab, words=..., spaces=...)`).
    /// Text is reconstructed from words + spaces exactly like the Cython
    /// constructor (`"".join(t.text_with_ws)`), so `doc.text` matches.
    /// Lexemes for every word are derived eagerly like `vocab.get` does in
    /// the Cython loop; an empty word raises like E031.
    pub fn from_words_spaces(vocab: &Arc<Vocab>, words: &[&str], spaces: &[bool]) -> Doc {
        assert_eq!(
            words.len(),
            spaces.len(),
            "E027: words and spaces must be the same length"
        );
        let n = words.len();
        let mut text = String::new();
        let mut word_hashes = Vec::with_capacity(n);
        let mut idx = Vec::with_capacity(n);
        let mut pos_char = 0usize;
        for (i, (w, sp)) in words.iter().zip(spaces.iter()).enumerate() {
            if w.is_empty() {
                panic!("E031: Empty string passed as token {i}");
            }
            // Doc.__init__ calls vocab.get(mem, word): interns + derives.
            let lex = vocab.get(w);
            word_hashes.push(lex.orth);
            idx.push(pos_char);
            pos_char += lex.length as usize;
            if *sp {
                pos_char += 1;
                text.push_str(w);
                text.push(' ');
            } else {
                text.push_str(w);
            }
        }
        let mut doc = Doc {
            vocab: vocab.clone(),
            words: word_hashes,
            spaces: spaces.to_vec(),
            norms_override: vec![0; n],
            idx,
            text,
            tags: vec![UNSET; n],
            pos: vec![UNSET; n],
            lemmas: vec![UNSET; n],
            morphs: vec![UNSET; n],
            heads: (0..n).collect(),
            deps: vec![UNSET; n],
            ent_iob: vec![0; n],
            ent_type: vec![UNSET; n],
            ent_kb_id: vec![UNSET; n],
            sent_start: vec![0; n],
            cats: std::collections::HashMap::new(),
        };
        if n > 0 {
            // push_back: "Set token.sent_start to 1 for first token" (#2869)
            doc.sent_start[0] = 1;
        }
        doc
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Set the token-level NORM override for token `i` (tokenizer exceptions;
    /// mirrors `Token.set_struct_attr(NORM)` on fused tokens).
    pub fn set_norm_override(&mut self, i: usize, norm: HashT) {
        if let Some(slot) = self.norms_override.get_mut(i) {
            *slot = norm;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn token(&self, i: usize) -> Token<'_> {
        Token { doc: self, i }
    }

    /// Whole doc text (`Doc.text`: `"".join(t.text_with_ws for t in self)`).
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn word(&self, i: usize) -> &str {
        let h = self.words[i];
        self.vocab.strings.get(h).unwrap_or("")
    }

    /// `doc[start:end]` (no negative indices; Python slice semantics apply
    /// at the call sites that need them).
    pub fn span(&self, start: usize, end: usize) -> Span<'_> {
        Span {
            doc: self,
            start,
            end,
            label: UNSET,
        }
    }

    /// Port of `Doc.has_annotation` (subset of attrs used at inference).
    /// Empty docs are always annotated; SENT_START checks tokens 1.. (token
    /// 0 is always a start by construction); HEAD has no unset state so it
    /// is checked via DEP (doc.pyx).
    pub fn has_annotation(&self, attr: DocAttr, require_complete: bool) -> bool {
        if self.len() == 0 {
            return true;
        }
        // docs of length 1 always have sentence boundaries (doc.pyx)
        if attr == DocAttr::SentStart && self.len() == 1 {
            return true;
        }
        let any_or_all = |values: &[HashT], range_start: usize, require_complete: bool| {
            let slice = &values[range_start.min(values.len())..];
            if require_complete {
                slice.iter().all(|&v| v != 0)
            } else {
                slice.iter().any(|&v| v != 0)
            }
        };
        match attr {
            DocAttr::Head | DocAttr::Dep => any_or_all(&self.deps, 0, require_complete),
            DocAttr::Tag => any_or_all(&self.tags, 0, require_complete),
            DocAttr::Pos => any_or_all(&self.pos, 0, require_complete),
            DocAttr::Lemma => any_or_all(&self.lemmas, 0, require_complete),
            DocAttr::Morph => any_or_all(&self.morphs, 0, require_complete),
            DocAttr::EntIob => any_or_all(
                &self.ent_iob.iter().map(|&v| v as HashT).collect::<Vec<_>>(),
                0,
                require_complete,
            ),
            DocAttr::SentStart => any_or_all(
                &self.sent_start.iter().map(|&v| v as HashT).collect::<Vec<_>>(),
                1,
                require_complete,
            ),
        }
    }

    /// Port of `Doc.sents`: sentence token ranges. Errors like E030 when
    /// sentence boundaries are unset.
    pub fn sents(&self) -> Result<Vec<(usize, usize)>> {
        if !self.has_annotation(DocAttr::SentStart, false) {
            return Err(Error::SentencesUnset);
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        for i in 1..self.len() {
            if self.sent_start[i] == 1 {
                out.push((start, i));
                start = i;
            }
        }
        if start != self.len() {
            out.push((start, self.len()));
        }
        Ok(out)
    }

    /// `token.is_sent_start` (tri-state: None when unset).
    pub fn is_sent_start(&self, i: usize) -> Option<bool> {
        match self.sent_start[i] {
            0 => None,
            v if v < 0 => Some(false),
            _ => Some(true),
        }
    }

    /// `token.is_sent_start` setter (port of `Token.is_sent_start` setter).
    pub fn set_sent_start(&mut self, i: usize, value: Option<bool>) {
        if self.has_annotation(DocAttr::Dep, false) {
            panic!("E043: Cannot set sentence boundaries on a parsed document");
        }
        self.sent_start[i] = match value {
            None => 0,
            Some(true) => 1,
            Some(false) => -1,
        };
    }

    /// Port of the `ents` setter + `set_ents` (default="outside"): entities
    /// are given as (start, end, label) token ranges with a label hash.
    /// Zero-label spans are ignored (as in set_ents); tokens outside any
    /// span become "O"; the IOB-fixup loop from set_ents is applied so the
    /// stored ent_iob array is always consistent.
    pub fn set_ents(&mut self, entities: &[(usize, usize, HashT)]) {
        let n = self.len();
        // Ignore spans with missing labels (set_ents).
        let entities: Vec<(usize, usize, HashT)> =
            entities.iter().copied().filter(|&(_, _, l)| l != 0).collect();
        // Overlap check (E1010).
        let mut seen = std::collections::HashSet::new();
        for &(start, end, _) in &entities {
            for i in start..end {
                if !seen.insert(i) {
                    panic!("E1010: Unable to set overlapping entities at token {i}.");
                }
            }
        }
        // Set entity tokens: B at start, I inside.
        for &(start, end, label) in &entities {
            for i in start..end {
                self.ent_iob[i] = if i == start { 3 } else { 1 };
                self.ent_type[i] = label;
            }
        }
        // Default "outside" for all other tokens.
        for i in 0..n {
            if !seen.contains(&i) {
                self.ent_type[i] = 0;
                self.ent_iob[i] = 2;
            }
        }
        self.fix_ent_iob();
    }

    /// Port of the inconsistency-fixup loop at the end of `Doc.set_ents`.
    fn fix_ent_iob(&mut self) {
        for i in 0..self.len().saturating_sub(1) {
            // I must follow B or I: convert I to B
            if (self.ent_iob[i] == 0 || self.ent_iob[i] == 2) && self.ent_iob[i + 1] == 1 {
                self.ent_iob[i + 1] = 3;
            }
            // Change of type with BI or II: convert second I to B
            if self.ent_type[i] != self.ent_type[i + 1]
                && (self.ent_iob[i] == 3 || self.ent_iob[i] == 1)
                && self.ent_iob[i + 1] == 1
            {
                self.ent_iob[i + 1] = 3;
            }
        }
    }

    /// Port of `Doc.ents`: derive entity spans from the ent_iob/ent_type
    /// arrays. `I` without an open entity panics (E093 — corrupted data;
    /// impossible when the only writer is `set_ents`). Spans with empty
    /// labels are dropped (incl. the "B with empty type = blocked" case).
    pub fn ents(&self) -> Vec<Ent> {
        let mut output = Vec::new();
        let mut start: isize = -1;
        let mut label: HashT = 0;
        for i in 0..self.len() {
            let iob = self.ent_iob[i];
            if iob == 1 {
                if start == -1 {
                    panic!("E093: ent_iob sequence is inconsistent at token {i}");
                }
            } else if iob == 2 || iob == 0 || (iob == 3 && self.ent_type[i] == 0) {
                if start != -1 {
                    output.push(Ent {
                        start: start as usize,
                        end: i,
                        label,
                        kb_id: 0,
                    });
                }
                start = -1;
                label = 0;
            } else if iob == 3 {
                if start != -1 {
                    output.push(Ent {
                        start: start as usize,
                        end: i,
                        label,
                        kb_id: 0,
                    });
                }
                start = i as isize;
                label = self.ent_type[i];
            }
        }
        if start != -1 {
            output.push(Ent {
                start: start as usize,
                end: self.len(),
                label,
                kb_id: 0,
            });
        }
        // remove empty-label spans
        output.retain(|o| o.label != 0);
        output
    }

    /// Raw IOB value (`token.ent_iob`): 0="" 1="I" 2="O" 3="B".
    pub fn ent_iob(&self, i: usize) -> u8 {
        self.ent_iob[i]
    }

    /// Raw entity type hash (`token.ent_type`).
    pub fn ent_type(&self, i: usize) -> HashT {
        self.ent_type[i]
    }

    /// Port of `Doc.from_array`'s HEAD+DEP path (`Doc(vocab, words, spaces,
    /// heads=..., deps=...)`): validate heads, store absolute heads + dep
    /// hashes, and — when any dep is set — recompute the parse state
    /// (`set_children_from_heads`), which includes the sentence starts.
    /// Missing dep labels are stored as UNSET ("" == MISSING_DEP, hash 0).
    pub fn set_heads_deps(&mut self, heads: &[usize], deps: &[HashT]) -> Result<()> {
        let n = self.len();
        if heads.len() != n {
            return Err(Error::LengthMismatch { expected: n, got: heads.len() });
        }
        if deps.len() != n {
            return Err(Error::LengthMismatch { expected: n, got: deps.len() });
        }
        // from_array E190 check: heads must be within the document.
        for (i, &h) in heads.iter().enumerate() {
            if h >= n {
                return Err(Error::HeadOutOfBounds { index: i, value: h });
            }
        }
        self.heads = heads.to_vec();
        self.deps = deps.to_vec();
        // "if HEAD in attrs and DEP in attrs: if array[:, col].any():
        //  set_children_from_heads(self.c, 0, length)"
        if self.deps.iter().any(|&d| d != 0) {
            self.set_children_from_heads();
        }
        Ok(())
    }

    /// Port of `set_children_from_heads` (doc.pyx): recompute l_edge/r_edge
    /// (up to 10 fixup iterations for non-projectivity), then set sentence
    /// starts: all -1, then 1 at the l_edge of every token with
    /// `head == 0` and dep set (i.e. every parse root's subtree start).
    pub fn set_children_from_heads(&mut self) {
        let n = self.len();
        // relative head offsets, as in TokenC.head
        let rel: Vec<isize> = (0..n).map(|i| self.heads[i] as isize - i as isize).collect();
        let mut l_edge: Vec<usize> = (0..n).collect();
        let mut r_edge: Vec<usize> = (0..n).collect();
        let mut l_kids = vec![0u32; n];
        let mut r_kids = vec![0u32; n];

        let mut loop_count = 0u32;
        loop {
            // left edges
            for i in 0..n {
                let head = (i as isize + rel[i]) as usize;
                if loop_count == 0 && i < head {
                    l_kids[head] += 1;
                }
                if l_edge[i] < l_edge[head] {
                    l_edge[head] = l_edge[i];
                }
            }
            // right edges (reverse)
            for i in (0..n).rev() {
                let head = (i as isize + rel[i]) as usize;
                if loop_count == 0 && i > head {
                    r_kids[head] += 1;
                }
                if r_edge[i] > r_edge[head] {
                    r_edge[head] = r_edge[i];
                }
                if l_edge[i] < l_edge[head] {
                    l_edge[head] = l_edge[i];
                }
            }
            // heads_within_sents check
            let sent_starts: std::collections::HashSet<usize> = (0..n)
                .filter(|&i| rel[i] == 0)
                .map(|i| l_edge[i])
                .collect();
            let mut ok = true;
            let mut curr_sent_start = 0usize;
            let mut curr_sent_end;
            for i in 0..n {
                if (i > 0 && sent_starts.contains(&i)) || i == n - 1 {
                    curr_sent_end = i;
                    for j in curr_sent_start..curr_sent_end {
                        let abs_head = (j as isize + rel[j]) as usize;
                        if abs_head < curr_sent_start || abs_head >= curr_sent_end + 1 {
                            ok = false;
                        }
                    }
                    curr_sent_start = i;
                }
            }
            if ok {
                break;
            }
            if loop_count > 10 {
                break;
            }
            loop_count += 1;
        }

        // Set sentence starts
        self.sent_start.iter_mut().for_each(|v| *v = -1);
        for i in 0..n {
            if rel[i] == 0 && self.deps[i] != 0 {
                self.sent_start[l_edge[i]] = 1;
            }
        }
        let _ = (l_kids, r_kids);
    }
}

/// Attribute selector for `Doc.has_annotation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocAttr {
    Tag,
    Pos,
    Lemma,
    Morph,
    Dep,
    Head,
    EntIob,
    SentStart,
}

/// Port of `spacy.tokens.Token` accessors (inference-relevant ones).
pub struct Token<'a> {
    pub doc: &'a Doc,
    pub i: usize,
}

impl<'a> Token<'a> {
    fn lexeme(&self) -> crate::vocab::Lexeme {
        self.doc.vocab.get_by_orth(self.doc.words[self.i])
    }

    pub fn text(&self) -> &'a str {
        self.doc.word(self.i)
    }

    /// Port of `Token.text_with_ws`: `orth_ + " " if spacy`.
    pub fn text_with_ws(&self) -> String {
        let mut s = self.doc.word(self.i).to_string();
        if self.doc.spaces[self.i] {
            s.push(' ');
        }
        s
    }

    /// Port of `Token.whitespace_`.
    pub fn whitespace_(&self) -> &'static str {
        if self.doc.spaces[self.i] {
            " "
        } else {
            ""
        }
    }

    /// `Token.idx` — character offset within the doc.
    pub fn idx(&self) -> usize {
        self.doc.idx[self.i]
    }

    pub fn orth(&self) -> HashT {
        self.doc.words[self.i]
    }

    /// Fine-grained tag: `strings[token.tag]` (UNSET → "").
    pub fn tag_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.tags[self.i]).unwrap_or("")
    }

    /// Coarse POS: `parts_of_speech.NAMES[token.pos]` — the strings store
    /// resolves the small POS enum values (84..103) to names via the symbol
    /// table; NO_TAG (0) → "".
    pub fn pos_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.pos[self.i]).unwrap_or("")
    }

    pub fn lemma_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.lemmas[self.i]).unwrap_or("")
    }

    pub fn dep_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.deps[self.i]).unwrap_or("")
    }

    /// Port of `Token.morph` / `morph_` (`MorphAnalysis.to_json`): unset (0)
    /// and the EMPTY_MORPH string ("_") both render as "".
    pub fn morph_(&self) -> String {
        crate::morphology::render_morph(
            self.doc.morphs[self.i],
            &self.doc.vocab.strings,
            &self.doc.vocab.morphology,
        )
    }

    /// `token.has_morph`.
    pub fn has_morph(&self) -> bool {
        self.doc.morphs[self.i] != 0
    }

    /// Port of `Token.head`: returns self when dep is unset (`missing_head`
    /// is `dep == 0`), otherwise `doc[heads[i]]` (absolute seam).
    pub fn head(&self) -> Token<'a> {
        if self.doc.deps[self.i] == 0 {
            return Token { doc: self.doc, i: self.i };
        }
        Token {
            doc: self.doc,
            i: self.doc.heads[self.i],
        }
    }

    /// Absolute index of `token.head` (== self when dep unset).
    pub fn head_index(&self) -> usize {
        self.head().i
    }

    /// Port of `Token.is_sent_start` (tri-state).
    pub fn is_sent_start(&self) -> Option<bool> {
        self.doc.is_sent_start(self.i)
    }

    /// Port of `Token.is_sent_end`: always True for the last token; derived
    /// from the next token's is_sent_start otherwise.
    pub fn is_sent_end(&self) -> Option<bool> {
        if self.i + 1 == self.doc.len() {
            return Some(true);
        }
        match self.doc.is_sent_start(self.i + 1) {
            None => None,
            Some(v) => Some(v),
        }
    }

    /// `token.ent_iob` (int): 0="" 1="I" 2="O" 3="B".
    pub fn ent_iob(&self) -> u8 {
        self.doc.ent_iob(self.i)
    }

    /// `token.ent_iob_` string (`IOB_STRINGS[ent_iob]`).
    pub fn ent_iob_(&self) -> &'static str {
        IOB_STRINGS[self.doc.ent_iob(self.i) as usize]
    }

    /// `token.ent_type` hash.
    pub fn ent_type(&self) -> HashT {
        self.doc.ent_type(self.i)
    }

    /// `token.ent_type_` string (UNSET → "").
    pub fn ent_type_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.ent_type(self.i)).unwrap_or("")
    }

    /// `token.ent_kb_id` hash.
    pub fn ent_kb_id(&self) -> HashT {
        self.doc.ent_kb_id[self.i]
    }

    /// `token.ent_kb_id_` string (UNSET → "").
    pub fn ent_kb_id_(&self) -> &'a str {
        self.doc.vocab.strings.get(self.doc.ent_kb_id[self.i]).unwrap_or("")
    }

    // ---- lexeme-backed attributes (Token delegates to the token's lexeme) ----

    pub fn lower_(&self) -> String {
        self.str_attr(self.lexeme().lower)
    }

    pub fn norm_(&self) -> String {
        // token.norm: c.norm if c.norm != 0 else c.lex.norm (token.pyx)
        let norm = match self.doc.norms_override.get(self.i) {
            Some(&n) if n != 0 => n,
            _ => self.lexeme().norm,
        };
        self.str_attr(norm)
    }

    pub fn shape_(&self) -> String {
        self.str_attr(self.lexeme().shape)
    }

    pub fn prefix_(&self) -> String {
        self.str_attr(self.lexeme().prefix)
    }

    pub fn suffix_(&self) -> String {
        self.str_attr(self.lexeme().suffix)
    }

    pub fn lang_(&self) -> String {
        self.str_attr(self.lexeme().lang)
    }

    pub fn length(&self) -> usize {
        self.lexeme().length as usize
    }

    fn str_attr(&self, h: HashT) -> String {
        self.doc.vocab.strings.get(h).unwrap_or("").to_string()
    }

    /// `token.is_*` / like_* flags, from the lexeme flag bitfield.
    pub fn is_alpha(&self) -> bool {
        self.lexeme().flags.is_alpha
    }

    pub fn is_ascii(&self) -> bool {
        self.lexeme().flags.is_ascii
    }

    pub fn is_digit(&self) -> bool {
        self.lexeme().flags.is_digit
    }

    pub fn is_lower(&self) -> bool {
        self.lexeme().flags.is_lower
    }

    pub fn is_upper(&self) -> bool {
        self.lexeme().flags.is_upper
    }

    pub fn is_title(&self) -> bool {
        self.lexeme().flags.is_title
    }

    pub fn is_punct(&self) -> bool {
        self.lexeme().flags.is_punct
    }

    pub fn is_space(&self) -> bool {
        self.lexeme().flags.is_space
    }

    pub fn is_stop(&self) -> bool {
        self.lexeme().flags.is_stop
    }

    pub fn is_bracket(&self) -> bool {
        self.lexeme().flags.is_bracket
    }

    pub fn is_quote(&self) -> bool {
        self.lexeme().flags.is_quote
    }

    pub fn is_left_punct(&self) -> bool {
        self.lexeme().flags.is_left_punct
    }

    pub fn is_right_punct(&self) -> bool {
        self.lexeme().flags.is_right_punct
    }

    pub fn is_currency(&self) -> bool {
        self.lexeme().flags.is_currency
    }

    pub fn like_url(&self) -> bool {
        self.lexeme().flags.like_url
    }

    pub fn like_num(&self) -> bool {
        self.lexeme().flags.like_num
    }

    pub fn like_email(&self) -> bool {
        self.lexeme().flags.like_email
    }
}

/// Port of `spacy.tokens.Span` (label only; vectors/underscore not ported).
pub struct Span<'a> {
    pub doc: &'a Doc,
    pub start: usize,
    pub end: usize,
    pub label: HashT,
}

impl<'a> Span<'a> {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }

    pub fn token(&self, i: usize) -> Token<'a> {
        self.doc.token(self.start + i)
    }

    /// Port of `Span.text`: `text_with_ws` with one trailing space removed
    /// when the last token has whitespace (`text = text[:-1]`).
    pub fn text(&self) -> String {
        let mut s = self.text_with_ws();
        if self.len() > 0 && self.doc.spaces[self.end - 1] {
            s.pop();
        }
        s
    }

    /// Port of `Span.text_with_ws`: `"".join(t.text_with_ws)`.
    pub fn text_with_ws(&self) -> String {
        let mut s = String::new();
        for i in self.start..self.end {
            s.push_str(self.doc.word(i));
            if self.doc.spaces[i] {
                s.push(' ');
            }
        }
        s
    }

    /// Port of `Span.start_char`: `doc[start].idx` (or len(doc.text) when
    /// the span starts at the end of the doc).
    pub fn start_char(&self) -> usize {
        if self.start < self.doc.len() {
            self.doc.idx[self.start]
        } else {
            self.doc.text().chars().count()
        }
    }

    /// Port of `Span.end_char` (exclusive): `doc[end-1].idx + len(word)`.
    pub fn end_char(&self) -> usize {
        let start_char = self.start_char();
        if self.start == self.end {
            return start_char;
        }
        self.doc.idx[self.end - 1] + self.doc.word(self.end - 1).chars().count()
    }
    /// `span.label_` (UNSET → "").
    pub fn label_(&self) -> String {
        self.doc
            .vocab
            .strings
            .get(self.label)
            .unwrap_or("")
            .to_string()
    }

    /// Port of `Span.sent`/`Doc.sents`-based lookup: the sentence containing
    /// `self.start`. Errors like E030 when boundaries are unset.
    pub fn sent(&self) -> Result<Span<'a>> {
        if !self.doc.has_annotation(DocAttr::SentStart, false) {
            return Err(Error::SentencesUnset);
        }
        let mut start = self.start;
        while start > 0 && self.doc.sent_start[start] != 1 {
            start -= 1;
        }
        let mut end = self.start + 1;
        while end < self.doc.len() && self.doc.sent_start[end] != 1 {
            end += 1;
        }
        Ok(Span {
            doc: self.doc,
            start,
            end,
            label: UNSET,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::Vocab;

    fn doc_from(vocab: &Arc<Vocab>, text: &str) -> Doc {
        // simple whitespace tokenizer for tests
        let mut words = Vec::new();
        let mut spaces = Vec::new();
        for (i, w) in text.split(' ').enumerate() {
            let last = i == text.split(' ').count() - 1;
            if !w.is_empty() {
                words.push(w);
                spaces.push(!last);
            }
        }
        if words.is_empty() {
            return Doc::from_words_spaces(vocab, &[], &[]);
        }
        Doc::from_words_spaces(vocab, &words, &spaces)
    }

    #[test]
    fn text_reconstruction() {
        let vocab = Vocab::new();
        let d = doc_from(&vocab, "Hello world!");
        assert_eq!(d.text(), "Hello world!");
        assert_eq!(d.len(), 2);
        assert_eq!(d.token(0).text_with_ws(), "Hello ");
        assert_eq!(d.token(1).whitespace_(), "");
        let d = doc_from(&vocab, "a  b");
        assert_eq!(d.text(), "a b"); // test helper collapses runs; see fixture tests
        let d = Doc::from_words_spaces(&vocab, &["a", " ", "b"], &[true, false, false]);
        assert_eq!(d.text(), "a  b");
        assert_eq!(d.idx, vec![0, 2, 3]);
        let d = doc_from(&vocab, "x ");
        assert_eq!(d.text(), "x ");
        let d = Doc::from_words_spaces(&vocab, &[], &[]);
        assert_eq!(d.text(), "");
        assert!(d.is_empty());
        assert!(d.has_annotation(DocAttr::SentStart, false));
    }

    #[test]
    fn trailing_space_kept() {
        let vocab = Vocab::new();
        let d = doc_from(&vocab, "x ");
        assert_eq!(d.text(), "x ");
        let s = d.span(0, 1);
        assert_eq!(s.text_with_ws(), "x ");
        assert_eq!(s.text(), "x");
        assert_eq!(s.start_char(), 0);
        assert_eq!(s.end_char(), 1);
    }

    #[test]
    fn ents_iob() {
        let vocab = Vocab::new();
        let words = ["Apple", "is", "hiring", "in", "London", "."];
        let spaces = [true, true, true, true, false, false];
        let mut d = Doc::from_words_spaces(&vocab, &words, &spaces);
        let apple = vocab.intern("Apple");
        let org = vocab.intern("ORG");
        let london = vocab.intern("London");
        let gpe = vocab.intern("GPE");
        d.set_ents(&[(0, 1, org), (4, 5, gpe)]);
        let iobs: Vec<&str> = (0..d.len()).map(|i| d.token(i).ent_iob_()).collect();
        assert_eq!(iobs, ["B", "O", "O", "O", "B", "O"]);
        assert_eq!(d.token(0).ent_type_(), "ORG");
        let ents = d.ents();
        assert_eq!(ents.len(), 2);
        assert_eq!(ents[0].start, 0);
        assert_eq!(ents[0].end, 1);
        assert_eq!(ents[0].label, org);
        assert_eq!(ents[1].label, gpe);
        assert_eq!(d.token(2).ent_type_(), "");
        let _ = (apple, london);
    }

    #[test]
    fn heads_and_sents() {
        let vocab = Vocab::new();
        let words = ["She", "runs", "fast"];
        let spaces = [true, true, false];
        let mut d = Doc::from_words_spaces(&vocab, &words, &spaces);
        let dep = vocab.intern("nsubj");
        let root = vocab.intern("ROOT");
        let advmod = vocab.intern("advmod");
        d.set_heads_deps(&[1, 1, 1], &[dep, root, advmod]).unwrap();
        // head resolution: roots point at self
        assert_eq!(d.token(0).head_index(), 1);
        assert_eq!(d.token(1).head_index(), 1);
        assert_eq!(d.token(2).head_index(), 1);
        assert_eq!(d.token(1).head().i, 1);
        // sentence starts recomputed from parse: root at 1 → sent start at
        // l_edge of root. With this tree the root's l_edge is 0.
        assert_eq!(d.is_sent_start(0), Some(true));
        let sents = d.sents().unwrap();
        assert_eq!(sents, vec![(0, 3)]);
    }

    #[test]
    fn morph_accessor() {
        let vocab = Vocab::new();
        let mut d = doc_from(&vocab, "dogs");
        assert_eq!(d.token(0).morph_(), "");
        assert!(!d.token(0).has_morph());
        let k = d.vocab.morphology.add(&d.vocab.strings, "Number=Plur");
        d.morphs[0] = k;
        assert_eq!(d.token(0).morph_(), "Number=Plur");
        assert!(d.token(0).has_morph());
        let ke = d.vocab.morphology.add(&d.vocab.strings, "");
        d.morphs[0] = ke;
        assert_eq!(d.token(0).morph_(), "");
    }
}
