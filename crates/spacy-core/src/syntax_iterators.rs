//! Port of the per-language syntax iterators wiring
//! (`spacy/language.py` `Language.syntax_iterators` -> `spacy/vocab.pyx`
//! `Vocab(get_noun_chunks=defaults.syntax_iterators.get("noun_chunks"))` ->
//! `spacy/tokens/doc.pyx` `Doc.noun_chunks`) plus the ENGLISH base noun
//! phrase iterator from `spacy/lang/en/syntax_iterators.py` (spaCy
//! v3.8.21).
//!
//! Extension point for other languages: implement
//! `fn(&Doc) -> Result<Vec<(usize, usize, HashT)>>` (start token, end token
//! exclusive, label hash) and register it in [`syntax_iterator`]'s table
//! under `("<lang>", "noun_chunks")` (the same shape as the Python
//! `SYNTAX_ITERATORS` dicts); wire it onto a Vocab with
//! [`wire_noun_chunks`]. Only `en` ships in this port: `zh` and other
//! languages need their own segmentation-specific iterators (zh additionally
//! relies on compound-name tokens from its tokenizer exceptions).

use spacy_strings::HashT;

use crate::doc::{Doc, DocAttr};
use crate::vocab::Vocab;
use crate::{Error, Result};

/// Port of `spacy.lang.en.syntax_iterators.noun_chunks` (works on a Doc;
/// the Python version also accepts a Span, which this port does not model —
/// spans carry no `left_edge` state of their own).
///
/// Detect base noun phrases from a dependency parse:
/// - `np_deps` = the dep labels `["oprd", "nsubj", "dobj", "nsubjpass",
///   "pcomp", "pobj", "dative", "appos", "attr", "ROOT"]` in source order;
/// - a token whose POS is NOUN/PROPN/PRON and whose dep is in `np_deps`
///   starts a chunk at its left edge;
/// - a `conj` token walks up while its head is also a `conj` (and the
///   chain descends), and counts as a chunk when the top of the chain is
///   an NP head;
/// - nested chunks are suppressed via `prev_end` (left_edge <= prev_end).
///
/// Requires the dependency parse (E029 otherwise).

/// A noun chunk iterator: yields (start token, end token exclusive, label
/// hash) — the port of `Iterator[Tuple[int, int, int]]`.
pub type NounChunksFn = fn(&Doc) -> Result<Vec<(usize, usize, HashT)>>;

/// The language registry: `SYNTAX_ITERATORS` per language. Only the
/// `noun_chunks` iterator is ported; add entries per language here.
pub fn syntax_iterator(lang: &str, name: &str) -> Option<NounChunksFn> {
    if name != "noun_chunks" {
        return None;
    }
    match lang {
        "en" => Some(en_noun_chunks),
        _ => None,
    }
}

/// Port of the `Vocab.__init__` wiring:
/// `get_noun_chunks=defaults.syntax_iterators.get("noun_chunks")`.
/// Call after setting `vocab.lang` (e.g. at package-load time).
pub fn wire_noun_chunks(vocab: &mut Vocab) {
    vocab.get_noun_chunks = syntax_iterator(&vocab.lang, "noun_chunks");
}

/// Port of `spacy.lang.en.syntax_iterators.noun_chunks` (works on a Doc;
/// the Python version also accepts a Span, which this port does not model —
/// spans carry no `left_edge` state of their own).
///
/// Detect base noun phrases from a dependency parse:
/// - `np_deps` = dep labels [nsubj, dobj, oprd, obj?...] — exactly
///   `["nsubj", "dobj", "oprd", "nsubjpass", "pcomp", "pobj", "dative",
///   "appos", "attr", "ROOT"]` in the source order.
/// - a token whose POS is NOUN/PROPN/PRON and whose dep is in `np_deps`
///   starts a chunk at its left edge;
/// - a `conj` token walks up while its head is also a `conj` (and the
///   chain descends), and counts as a chunk when the top of the chain is
///   an NP head;
/// - nested chunks are suppressed via `prev_end` (left_edge <= prev_end).
///
/// Requires the dependency parse (E029 otherwise).
pub fn en_noun_chunks(doc: &Doc) -> Result<Vec<(usize, usize, HashT)>> {
    if !doc.has_annotation(DocAttr::Dep, false) {
        return Err(Error::Other(
            "E029: `noun_chunks` requires the dependency parse, which requires a statistical model to be installed and loaded. For more info, see the documentation:\nhttps://spacy.io/usage/models".into(),
        ));
    }
    let np_deps: Vec<HashT> = [
        "oprd", "nsubj", "dobj", "nsubjpass", "pcomp", "pobj", "dative", "appos", "attr", "ROOT",
    ]
    .iter()
    .map(|label| doc.vocab.strings.add(label))
    .collect();
    let conj = doc.vocab.strings.add("conj");
    let np_label = doc.vocab.strings.add("NP");
    let mut out = Vec::new();
    let mut prev_end: isize = -1;
    for i in 0..doc.len() {
        // word.pos in (NOUN, PROPN, PRON): parts_of_speech symbol ids
        const NOUN: HashT = 92;
        const PROPN: HashT = 96;
        const PRON: HashT = 95;
        if doc.pos[i] != NOUN && doc.pos[i] != PROPN && doc.pos[i] != PRON {
            continue;
        }
        // Prevent nested chunks from being produced
        if (doc.l_edge[i] as isize) <= prev_end {
            continue;
        }
        let dep = doc.deps[i];
        if np_deps.contains(&dep) {
            prev_end = i as isize;
            out.push((doc.l_edge[i], i + 1, np_label));
        } else if dep == conj {
            // If the head is an NP, and we're coordinated to it, we're an NP
            let mut head = resolve_head(doc, i);
            while doc.deps[head] == conj && resolve_head(doc, head) < head {
                head = resolve_head(doc, head);
            }
            if np_deps.contains(&doc.deps[head]) {
                prev_end = i as isize;
                out.push((doc.l_edge[i], i + 1, np_label));
            }
        }
    }
    Ok(out)
}

/// `word.head.i` (token.pyx): `doc[c.head + i]`, returning the token itself
/// when its dep is unset (`missing_head`).
fn resolve_head(doc: &Doc, i: usize) -> usize {
    if doc.deps[i] == 0 {
        i
    } else {
        doc.heads[i]
    }
}

impl Doc {
    /// Port of the `Doc.noun_chunks` property: yields the base noun phrases
    /// as (start, end, label hash) triples via the vocab's registered
    /// iterator (E894 when the language has none).
    pub fn noun_chunks(&self) -> Result<Vec<(usize, usize, HashT)>> {
        match self.vocab.get_noun_chunks {
            None => Err(Error::Other(format!(
                "E894: The 'noun_chunks' syntax iterator is not implemented for language '{}'.",
                self.vocab.lang
            ))),
            Some(iter) => iter(self),
        }
    }
}
