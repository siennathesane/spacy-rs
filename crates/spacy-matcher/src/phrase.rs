//! `PhraseMatcher`: efficient long-form matching over Doc patterns.
//! Port of `spacy/matcher/phrasematcher.pyx` (v3.8.21) — the FlashText-derived
//! trie with preshed `MapStruct` node maps (see `preshed.rs`), the exact
//! `find_matches` scan (two terminal-emit points per step, `while/else`
//! semantics on doc end), `add` with the E155 annotation checks, and
//! `remove` with the path-pruning walk (`terminal_keys == [key]`).
//!
//! Key handling parity: Python keys are stored as given, but int keys crash
//! at add time (`vocab.strings[key]` → E018 KeyError), so this port accepts
//! string keys only. The terminal label for a key is `strings.add(key)`
//! (reserved symbol names map to their symbol IDs).

use std::collections::HashMap;
use std::sync::Arc;

use spacy_core::{Doc, DocAttr, Vocab};
use spacy_strings::HashT;

use crate::attrs::{ids, token_struct_attr};
use crate::matcher::{Match, MatchCallback};
use crate::preshed::PreshMap;
use crate::{Error, Result};

/// `PhraseMatcher._terminal_hash` (phrasematcher.pyx).
const TERMINAL_HASH: HashT = 826361138722620965;

/// Trie node. A terminal child of node N is the node at
/// `N.children[TERMINAL_HASH]`; the labels registered for it are the KEYS of
/// the terminal child's own map (values NULL), exactly like the Python
/// `map_set(mem, terminal_map, strings[key], NULL)` structure. Iterating a
/// map reproduces preshed cell order (see `preshed.rs`).
#[derive(Debug)]
struct Node {
    children: PreshMap<usize>,
}

impl Node {
    fn new() -> Node {
        Node { children: PreshMap::new() }
    }

    fn terminal(&self) -> Option<usize> {
        self.children.get(TERMINAL_HASH).copied()
    }

    fn set_label(&mut self, label: HashT) {
        self.children.set(label, Some(0));
    }

    fn clear_label(&mut self, label: HashT) {
        self.children.clear(label);
    }
}

/// The `PhraseMatcher`.
pub struct PhraseMatcher {
    pub(crate) vocab: Arc<Vocab>,
    /// resolved attr id (`self.attr`)
    pub(crate) attr: HashT,
    pub(crate) attr_name: String,
    pub(crate) validate: bool,
    root: usize,
    nodes: Vec<Node>,
    /// `self._docs`: key → phrases (attr-hash sequences), insertion order
    /// (Python's set order is hash-based and unobservable except in remove()
    /// tie-breaking, documented as a deviation).
    docs: HashMap<String, Vec<Vec<HashT>>>,
    callbacks: HashMap<String, Option<MatchCallback>>,
}

impl PhraseMatcher {
    /// `PhraseMatcher(vocab, attr="ORTH", validate=False)` (Python default
    /// `validate=False`). Attr names resolve like Python: uppercased,
    /// `TEXT` → `ORTH`, `IS_SENT_START` → `SENT_START`, checked against the
    /// token-pattern schema field names, then `IDS`.
    pub fn new(vocab: Arc<Vocab>, attr: &str) -> Result<PhraseMatcher> {
        Self::with_attr(vocab, attr, false)
    }

    pub fn with_attr(vocab: Arc<Vocab>, attr: &str, validate: bool) -> Result<PhraseMatcher> {
        let (attr_id, attr_name) = resolve_attr(attr)?;
        Ok(PhraseMatcher {
            vocab,
            attr: attr_id,
            attr_name,
            validate,
            root: 0,
            nodes: vec![Node::new()],
            docs: HashMap::new(),
            callbacks: HashMap::new(),
        })
    }

    /// `PhraseMatcher(vocab, attr=<int attr id>)`.
    pub fn with_attr_id(vocab: Arc<Vocab>, attr: HashT) -> PhraseMatcher {
        PhraseMatcher {
            vocab,
            attr,
            attr_name: String::new(),
            validate: false,
            root: 0,
            nodes: vec![Node::new()],
            docs: HashMap::new(),
            callbacks: HashMap::new(),
        }
    }

    pub fn attr_name(&self) -> &str {
        &self.attr_name
    }

    /// The `validate` flag (Python uses it only for the W012 annotation
    /// warning, which is not ported).
    pub fn validate(&self) -> bool {
        self.validate
    }

    /// Number of match IDs (`__len__` = `len(self._callbacks)`).
    pub fn len(&self) -> usize {
        self.callbacks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.callbacks.is_empty()
    }

    /// `__contains__(key)`.
    pub fn contains(&self, key: &str) -> bool {
        self.callbacks.contains_key(key)
    }

    /// `PhraseMatcher.add(key, docs)`. An empty `docs` list still registers
    /// the key (Python sets `self._callbacks[key]` unconditionally). Docs of
    /// length 0 are skipped.
    pub fn add(&mut self, key: &str, docs: &[Doc]) -> Result<()> {
        self.add_with(key, docs, None)
    }

    /// `PhraseMatcher.add(key, docs, on_match=...)`.
    pub fn add_with(&mut self, key: &str, docs: &[Doc], on_match: Option<MatchCallback>) -> Result<()> {
        // `_ = self.vocab[key]`: intern the key (reserved symbols → symbol id)
        let label = self.vocab.strings.add(key);
        self.callbacks.insert(key.to_string(), on_match);
        let doc_list = self.docs.entry(key.to_string()).or_default();

        for doc in docs {
            if doc.len() == 0 {
                continue;
            }
            // E155: annotation-backed attrs must be set on the pattern doc
            for (attr, pipe) in [
                (ids::TAG(), "tagger"),
                (ids::POS(), "morphologizer or tagger+attribute_ruler"),
                (ids::MORPH(), "morphologizer or tagger+attribute_ruler"),
                (ids::LEMMA(), "lemmatizer"),
                (ids::DEP(), "parser"),
            ] {
                if self.attr == attr && !has_annotation(doc, attr) {
                    return Err(Error::MissingAnnotation {
                        pipe,
                        attr: self.vocab.strings.get(attr).unwrap_or("").to_string(),
                    });
                }
            }
            let keyword: Vec<HashT> = (0..doc.len())
                .map(|i| token_struct_attr(doc, i, self.attr))
                .collect();
            if !doc_list.contains(&keyword) {
                doc_list.push(keyword.clone());
            }
            // trie insert (idempotent, exactly like repeated map_set calls)
            let mut current = self.root;
            for &token in &keyword {
                if token == TERMINAL_HASH {
                    // W021 in Python (warning + break); unreachable in practice
                    break;
                }
                let next = self.nodes[current].children.get(token).copied();
                current = match next {
                    Some(next) => next,
                    None => {
                        let idx = self.nodes.len();
                        self.nodes.push(Node::new());
                        self.nodes[current].children.set(token, Some(idx));
                        idx
                    }
                };
            }
            let terminal = match self.nodes[current].terminal() {
                Some(term) => term,
                None => {
                    let idx = self.nodes.len();
                    self.nodes.push(Node::new());
                    self.nodes[current].children.set(TERMINAL_HASH, Some(idx));
                    idx
                }
            };
            // map_set is idempotent; presence only (NULL value)
            self.nodes[terminal].set_label(label);
        }
        Ok(())
    }

    /// `PhraseMatcher.remove(key)` (KeyError in Python). Prunes trie paths
    /// per the Python walk.
    pub fn remove(&mut self, key: &str) -> Result<()> {
        let Some(phrases) = self.docs.get(key).cloned() else {
            return Err(Error::MissingKey(key.to_string()));
        };
        let label = self.vocab.strings.add(key);
        let mut sorted = phrases;
        // sorted(key=lambda x: len(x), reverse=True) — stable: ties keep
        // insertion order (deviation: Python's set iteration order)
        sorted.sort_by(|a, b| b.len().cmp(&a.len()));
        for keyword in sorted {
            let mut path: Vec<(usize, HashT)> = Vec::new(); // (parent node, child key)
            let mut current = self.root;
            let mut missing = false;
            for &token in &keyword {
                match self.nodes[current].children.get(token).copied() {
                    Some(next) => {
                        path.push((current, token));
                        current = next;
                    }
                    None => {
                        missing = true;
                        break;
                    }
                }
            }
            path.push((current, TERMINAL_HASH));
            if missing {
                continue;
            }
            if let Some(term) = self.nodes[current].terminal() {
                // terminal_keys = [strings[k] for k in iter(terminal_map)]
                let terminal_keys: Vec<String> = self.nodes[term]
                    .children
                    .iter()
                    .map(|(k, _)| self.vocab.strings.get(k).unwrap_or("").to_string())
                    .collect();
                if terminal_keys == vec![key.to_string()] {
                    // prune the whole path
                    while let Some((node_idx, key_to_remove)) = path.pop() {
                        self.nodes[node_idx].children.clear(key_to_remove);
                        if self.nodes[node_idx].children.filled() == 1 {
                            continue;
                        } else {
                            break;
                        }
                    }
                } else {
                    // otherwise simply remove the label
                    self.nodes[term].clear_label(label);
                }
            }
        }
        self.callbacks.remove(key);
        self.docs.remove(key);
        Ok(())
    }

    /// `PhraseMatcher(doclike)` over a full doc.
    pub fn call(&self, doc: &Doc) -> Vec<Match> {
        self.call_range(doc, 0, doc.len())
    }

    /// `PhraseMatcher(span)` — note Python returns ABSOLUTE token offsets
    /// for spans (unlike Matcher, which returns span-relative ones).
    pub fn call_span(&self, span: &spacy_core::Span<'_>) -> Vec<Match> {
        self.call_range(span.doc, span.start, span.end)
    }

    /// `find_matches` (nogil loop) over `[start_idx, end_idx)`.
    pub fn call_range(&self, doc: &Doc, start_idx: usize, end_idx: usize) -> Vec<Match> {
        let mut matches = Vec::new();
        if end_idx == 0 || start_idx >= end_idx {
            // if doc is empty (or None) just return empty list
            return matches;
        }
        let mut idx = start_idx;
        while idx < end_idx {
            let start = idx;
            let token = token_struct_attr(doc, idx, self.attr);
            let mut current = self.root;
            if let Some(&next) = self.nodes[current].children.get(token) {
                current = next;
                let mut idy = idx + 1;
                loop {
                    // emit labels of the terminal child (map_iter cell order);
                    // covers both the in-loop emissions and the while-else
                    // final emission when idy reaches end_idx
                    if let Some(term) = self.nodes[current].terminal() {
                        for (label, _) in self.nodes[term].children.iter() {
                            matches.push(Match { pattern: label, start, end: idy });
                        }
                    }
                    if idy >= end_idx {
                        break;
                    }
                    let inner_token = token_struct_attr(doc, idy, self.attr);
                    match self.nodes[current].children.get(inner_token).copied() {
                        Some(next) => {
                            current = next;
                            idy += 1;
                        }
                        None => break,
                    }
                }
            }
            // current_node = self.c_map
            idx += 1;
        }
        // callbacks, in match order (Python iterates `matches` and looks up
        // the callback by the label string)
        for (i, m) in matches.iter().enumerate() {
            if let Some(key_str) = self.vocab.strings.get(m.pattern) {
                if let Some(Some(cb)) = self.callbacks.get(key_str) {
                    cb(doc, i, &matches);
                }
            }
        }
        matches
    }

    /// The registered phrases for a key (attr-hash sequences).
    pub fn get_docs(&self, key: &str) -> Option<&[Vec<HashT>]> {
        self.docs.get(key).map(|v| v.as_slice())
    }
}

impl std::fmt::Debug for PhraseMatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhraseMatcher")
            .field("attr", &self.attr_name)
            .field("keys", &self.callbacks.len())
            .finish()
    }
}

/// `attr` resolution (phrasematcher.pyx `__init__`): uppercased, `TEXT` →
/// `ORTH`, `IS_SENT_START` → `SENT_START`, must be a token-pattern schema
/// field, then `IDS`. Returns (attr id, normalized name).
fn resolve_attr(attr: &str) -> Result<(HashT, String)> {
    let mut name = attr.to_uppercase();
    if name == "TEXT" {
        name = "ORTH".to_string();
    }
    if name == "IS_SENT_START" {
        name = "SENT_START".to_string();
    }
    if !crate::pattern::SCHEMA_ATTRS.contains(&name.as_str()) {
        return Err(Error::UnknownAttr(attr.to_string()));
    }
    let id = crate::attrs::attr_id(&name).ok_or_else(|| Error::UnknownAttr(attr.to_string()))?;
    Ok((id, name))
}

fn has_annotation(doc: &Doc, attr: HashT) -> bool {
    let doc_attr = if attr == ids::TAG() {
        DocAttr::Tag
    } else if attr == ids::POS() {
        DocAttr::Pos
    } else if attr == ids::MORPH() {
        DocAttr::Morph
    } else if attr == ids::LEMMA() {
        DocAttr::Lemma
    } else if attr == ids::DEP() {
        DocAttr::Dep
    } else {
        return true;
    };
    doc.has_annotation(doc_attr, false)
}
