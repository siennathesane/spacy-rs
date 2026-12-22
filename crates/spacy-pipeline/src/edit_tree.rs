//! Port of spaCy's edit-tree lemmatizer:
//! - `spacy/pipeline/_edit_tree_internals/edit_trees.pyx` (`EditTrees`):
//!   the tree structure (match node: prefix_len/suffix_len/prefix_tree/
//!   suffix_tree; substitution node: orig/subst), the exact `apply`
//!   recursion with the ValueError -> None (inapplicable) path, and the
//!   package serialization format (msgpack `{"trees": [node dicts]}`, the
//!   `trees` file of a `trainable_lemmatizer` component dir).
//! - `spacy/pipeline/edit_tree_lemmatizer.py` (`EditTreeLemmatizer`, the
//!   factory "trainable_lemmatizer"): a tagger-shaped model over a tok2vec
//!   predicts per-token edit-tree labels; the top_k retry loop picks the
//!   first applicable tree, tree_id -1 means "no applicable tree" and falls
//!   back to the `backoff` token attribute (default "orth" = token text).
//!
//! Inference only: tree CONSTRUCTION (`EditTrees.add`, the LCS recursion)
//! is a training-side concern — packages ship pre-built trees and the
//! labels list in the component cfg, which is all this module consumes.
//!
//! Node dict serialization keys (`_tree2dict`/`_dict2tree` + the pydantic
//! schemas): match nodes carry `prefix_len` / `suffix_len` / `prefix_tree` /
//! `suffix_tree` (tree ids; `UINT32_MAX` = no subtree); substitution nodes
//! carry `orig` / `subst` (string-store hashes as u64 in `to_bytes` output;
//! the `from_json` path also accepts plain strings).

use crate::msgpack::MsgValue;
use crate::nn_seam;
use crate::{Doc, Error, Pipe, Result};
use spacy_nn::Layer;
use spacy_strings::StringStore;
use std::sync::Arc;

/// `NULL_TREE_ID` (edit_trees.pxd): `UINT32_MAX` marks an absent subtree.
pub const NULL_TREE_ID: u32 = u32::MAX;

/// The `TOP_K_GUARDRAIL` constant (edit_tree_lemmatizer.py): above this
/// top_k, guesses are computed from an argsort instead of repeated argmax.
pub const TOP_K_GUARDRAIL: usize = 20;

/// One serialized edit-tree node (`EditTreeC`).
#[derive(Debug, Clone, PartialEq)]
pub enum EditTreeNode {
    Match {
        prefix_len: usize,
        suffix_len: usize,
        prefix_tree: u32,
        suffix_tree: u32,
    },
    Subst {
        /// String-store hash resolved at load time (Python compares
        /// `form_part == self.strings[orig]` at apply time; resolving
        /// eagerly keeps `apply` pure string logic).
        orig: String,
        subst: String,
    },
}

/// Container for edit trees (`EditTrees`), inference side.
#[derive(Debug, Clone, Default)]
pub struct EditTrees {
    nodes: Vec<EditTreeNode>,
}

impl EditTrees {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, tree_id: u32) -> Option<&EditTreeNode> {
        self.nodes.get(tree_id as usize)
    }

    /// `EditTrees.from_bytes`: msgpack `{"trees": [node dicts]}`. Substitution
    /// hashes resolve through `strings` (the pipe's vocab store — spaCy's
    /// `EditTrees` carries its own StringStore reference to the vocab's).
    pub fn from_bytes(&mut self, data: &[u8], strings: &StringStore) -> Result<()> {
        let v = crate::msgpack::decode(data)?;
        self.from_msgpack(&v, strings)
    }

    /// The decoded shape of the `trees` file.
    pub fn from_msgpack(&mut self, v: &MsgValue, strings: &StringStore) -> Result<()> {
        let dicts = v
            .get("trees")
            .and_then(|t| t.as_array())
            .ok_or_else(|| Error::BadModel("trees file: missing 'trees' array".into()))?;
        self.nodes.clear();
        self.nodes.reserve(dicts.len());
        for dict in dicts {
            self.nodes.push(parse_node(dict, strings)?);
        }
        Ok(())
    }

    /// `EditTrees.apply`: the exact `_apply` recursion. Returns `None` when
    /// the tree is inapplicable to the form (Python raises ValueError inside
    /// `_apply` and `apply` catches it), and Err on out-of-range ids (the
    /// uncaught `IndexError` E1030 path) or on an unresolved substitution
    /// string.
    pub fn apply(&self, tree_id: u32, form: &str) -> Result<Option<String>> {
        let Some(_) = self.nodes.get(tree_id as usize) else {
            return Err(Error::Component(format!(
                "edit tree id {tree_id} out of range ({} trees)",
                self.nodes.len()
            )));
        };
        let mut pieces = Vec::new();
        match self.apply_inner(tree_id, form, &mut pieces) {
            Ok(()) => Ok(Some(pieces.concat())),
            Err(ApplyError::Inapplicable) => Ok(None),
            Err(ApplyError::Fatal(e)) => Err(e),
        }
    }

    fn apply_inner(&self, tree_id: u32, form_part: &str, pieces: &mut Vec<String>) -> std::result::Result<(), ApplyError> {
        let node = &self.nodes[tree_id as usize];
        match node {
            EditTreeNode::Match {
                prefix_len,
                suffix_len,
                prefix_tree,
                suffix_tree,
            } => {
                let n = form_part.chars().count();
                if prefix_len + suffix_len > n {
                    // Errors.E1029 -> ValueError -> apply() returns None
                    return Err(ApplyError::Inapplicable);
                }
                let suffix_start = n - suffix_len;
                if *prefix_tree != NULL_TREE_ID {
                    self.apply_inner(
                        *prefix_tree,
                        &char_slice(form_part, 0, *prefix_len),
                        pieces,
                    )?;
                }
                pieces.push(char_slice(form_part, *prefix_len, suffix_start));
                if *suffix_tree != NULL_TREE_ID {
                    self.apply_inner(
                        *suffix_tree,
                        &char_slice(form_part, suffix_start, n),
                        pieces,
                    )?;
                }
                Ok(())
            }
            EditTreeNode::Subst { orig, subst } => {
                if form_part == orig {
                    pieces.push(subst.clone());
                    Ok(())
                } else {
                    // Errors.E1029 -> ValueError -> apply() returns None
                    Err(ApplyError::Inapplicable)
                }
            }
        }
    }
}

enum ApplyError {
    Inapplicable,
    Fatal(Error),
}

impl From<Error> for ApplyError {
    fn from(e: Error) -> Self {
        ApplyError::Fatal(e)
    }
}

/// Slice by CODE POINT indices (Python string slices operate on code
/// points, not bytes).
fn char_slice(s: &str, start: usize, end: usize) -> String {
    s.chars().skip(start).take(end - start).collect()
}

fn parse_node(dict: &MsgValue, strings: &StringStore) -> Result<EditTreeNode> {
    if let Some(v) = dict.get("prefix_len") {
        let prefix_len = usize::try_from(v.as_i64().ok_or_else(|| {
            Error::BadModel("tree node: bad prefix_len".into())
        })?)
        .map_err(|_| Error::BadModel("tree node: negative prefix_len".into()))?;
        let suffix_len = usize::try_from(
            dict.get("suffix_len")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Error::BadModel("tree node: bad suffix_len".into()))?,
        )
        .map_err(|_| Error::BadModel("tree node: negative suffix_len".into()))?;
        let prefix_tree = tree_id_field(dict, "prefix_tree")?;
        let suffix_tree = tree_id_field(dict, "suffix_tree")?;
        Ok(EditTreeNode::Match {
            prefix_len,
            suffix_len,
            prefix_tree,
            suffix_tree,
        })
    } else {
        let orig = string_field(dict, "orig", strings)?;
        let subst = string_field(dict, "subst", strings)?;
        Ok(EditTreeNode::Subst { orig, subst })
    }
}

fn tree_id_field(dict: &MsgValue, key: &str) -> Result<u32> {
    let v = dict
        .get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| Error::BadModel(format!("tree node: bad {key}")))?;
    u32::try_from(v).map_err(|_| Error::BadModel(format!("tree node: {key} out of u32 range")))
}

/// `orig`/`subst`: u64 string-store hashes in serialized trees (plain
/// strings are also schema-valid via the `from_json` path).
fn string_field(dict: &MsgValue, key: &str, strings: &StringStore) -> Result<String> {
    match dict.get(key) {
        Some(MsgValue::Str(s)) => Ok(s.clone()),
        Some(MsgValue::Int(n)) => {
            let hash = u64::try_from(*n)
                .map_err(|_| Error::BadModel(format!("tree node: negative {key} hash")))?;
            strings
                .get(hash)
                .map(str::to_owned)
                .ok_or_else(|| Error::BadModel(format!(
                    "tree node: {key} hash {hash} not in the string store"
                )))
        }
        _ => Err(Error::BadModel(format!("tree node: bad {key}"))),
    }
}

/// The trainable lemmatizer (`EditTreeLemmatizer`, factory
/// "trainable_lemmatizer"). The model is a tagger-shaped graph
/// (chain(tok2vec, with_array(softmax)) — scored through [`nn_seam`]) whose
/// output classes index `labels` (the tree ids in the component cfg).
#[derive(Debug, Clone)]
pub struct EditTreeLemmatizer {
    pub name: String,
    pub model: Arc<Layer>,
    pub trees: Arc<EditTrees>,
    /// `cfg["labels"]`: tree id per model output class.
    pub labels: Vec<u32>,
    /// Backoff token attribute for tree_id -1 (`None` = leave unset).
    pub backoff: Option<String>,
    /// `min_tree_freq` (training-side pruning knob; kept for cfg parity).
    pub min_tree_freq: i64,
    pub overwrite: bool,
    pub top_k: usize,
}

/// The special "no applicable tree" identifier used in guesses.
const NO_TREE: i64 = -1;

impl EditTreeLemmatizer {
    /// True when the serialized model is a Tok2VecListener graph (no
    /// FeatureExtractor; de-style packages): `Language::pipe` must feed the
    /// shared upstream tensor through [`EditTreeLemmatizer::guesses_from_tensor`].
    pub fn is_listener(&self) -> bool {
        nn_seam::feature_columns(&self.model).is_none()
    }

    /// `predict` for one doc (batch-of-one): scores -> guesses. The model
    /// sees the doc's feature ids (nn_seam), exactly like the Senter /
    /// Morphologizer seam for embedded-tok2vec graphs.
    pub fn predict(&self, doc: &Doc) -> Result<Vec<i64>> {
        if doc.is_empty() {
            // the all-docs-empty guard returns (0, n_labels) guesses
            return Ok(Vec::new());
        }
        let scores = nn_seam::tag_scores(&self.model, doc)?;
        let texts: Vec<&str> = (0..doc.len()).map(|i| doc.word(i)).collect();
        Ok(self.scores_to_guesses(&scores, &texts))
    }

    /// Listener seam: score the doc through the Tok2VecListener graph with
    /// the shared upstream tensor (`self.model.predict([tokvecs])`), then
    /// convert scores to guesses like [`EditTreeLemmatizer::predict`].
    pub fn guesses_from_tensor(&self, doc: &Doc, tokvecs: &ndarray::Array2<f32>) -> Result<Vec<i64>> {
        if doc.is_empty() {
            return Ok(Vec::new());
        }
        let scores = match self.model.forward(&spacy_nn::Input::Array2(tokvecs.clone()))? {
            spacy_nn::Input::Array2(a) => a,
            spacy_nn::Input::List2(mut xs) if xs.len() == 1 => xs.remove(0),
            other => {
                return Err(Error::Unsupported(format!(
                    "trainable lemmatizer forward returned {other:?}; expected per-doc Array2"
                )))
            }
        };
        let texts: Vec<&str> = (0..doc.len()).map(|i| doc.word(i)).collect();
        Ok(self.scores_to_guesses(&scores, &texts))
    }

    /// `predict` routed to the `_scores2guesses_*` helper matching top_k.
    /// `texts[i]` is `doc[i].text`.
    pub fn scores_to_guesses(&self, scores: &ndarray::Array2<f32>, texts: &[&str]) -> Vec<i64> {
        if self.top_k == 1 {
            self.scores_to_guesses_top_k_equals_1(scores, texts)
        } else if self.top_k <= TOP_K_GUARDRAIL {
            self.scores_to_guesses_top_k_greater_1(scores, texts)
        } else {
            self.scores_to_guesses_top_k_guardrail(scores, texts)
        }
    }

    /// `_scores2guesses_top_k_equals_1`: argmax class, kept only when its
    /// tree applies to the token text; otherwise -1.
    fn scores_to_guesses_top_k_equals_1(
        &self,
        scores: &ndarray::Array2<f32>,
        texts: &[&str],
    ) -> Vec<i64> {
        let mut guesses = Vec::with_capacity(texts.len());
        for (i, &text) in texts.iter().enumerate() {
            let candidate = argmax(scores.row(i));
            let tree_id = self.labels[candidate];
            let guess = if self.applies(tree_id, text) {
                tree_id as i64
            } else {
                NO_TREE
            };
            guesses.push(guess);
        }
        guesses
    }

    /// `_scores2guesses_top_k_greater_1`: repeatedly take the argmax; when
    /// its tree is inapplicable, zero it out with `f32::MIN` (the numpy
    /// `doc_scores[i, candidate] = np.finfo(np.float32).min` mask) and
    /// retry, at most `min(top_k, n_labels)` times; exhausted -> -1.
    fn scores_to_guesses_top_k_greater_1(
        &self,
        scores: &ndarray::Array2<f32>,
        texts: &[&str],
    ) -> Vec<i64> {
        let top_k = self.top_k.min(self.labels.len());
        let mut guesses = Vec::with_capacity(texts.len());
        for (i, &text) in texts.iter().enumerate() {
            let mut row = scores.row(i).to_vec();
            let mut guess = NO_TREE;
            for _ in 0..top_k {
                let candidate = argmax(ndarray::aview1(&row));
                let tree_id = self.labels[candidate];
                if self.applies(tree_id, text) {
                    guess = tree_id as i64;
                    break;
                }
                row[candidate] = f32::MIN; // np.finfo(np.float32).min
            }
            guesses.push(guess);
        }
        guesses
    }

    /// `_scores2guesses_top_k_guardrail`: descending argsort of the row, the
    /// first applicable candidate among the top_k wins, else -1. (numpy's
    /// quicksort tie order is unspecified; ties keep the lowest class index,
    /// which matches distinct-score behavior exactly.)
    fn scores_to_guesses_top_k_guardrail(
        &self,
        scores: &ndarray::Array2<f32>,
        texts: &[&str],
    ) -> Vec<i64> {
        let top_k = self.top_k;
        let mut guesses = Vec::with_capacity(texts.len());
        for (i, &text) in texts.iter().enumerate() {
            let row = scores.row(i);
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| {
                row[a]
                    .partial_cmp(&row[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.cmp(&a))
            });
            // np.argsort ascending [..., : -top_k - 1 : -1]: the last top_k
            // indices in descending-score order (clamped at the row start).
            let take = top_k.min(order.len());
            let candidates = &order[order.len() - take..];
            let mut guess = NO_TREE;
            for &candidate in candidates.iter().rev() {
                let tree_id = self.labels[candidate];
                if self.applies(tree_id, text) {
                    guess = tree_id as i64;
                    break;
                }
            }
            guesses.push(guess);
        }
        guesses
    }

    /// `self.trees.apply(tree_id, token.text) is not None`; an out-of-range
    /// id is a package error (Python's uncaught IndexError).
    fn applies(&self, tree_id: u32, text: &str) -> bool {
        match self.trees.apply(tree_id, text) {
            Ok(out) => out.is_some(),
            Err(e) => panic!("edit tree lemmatizer: {e}"),
        }
    }

    /// `set_annotations`: unset lemmas (or all, with overwrite) receive the
    /// applied tree's lemma; -1 guesses take the `backoff` attribute.
    pub fn set_annotations(&self, doc: &mut Doc, guesses: &[i64]) -> Result<()> {
        assert_eq!(guesses.len(), doc.len(), "guess/doc length mismatch");
        for i in 0..doc.len() {
            if !(self.overwrite || doc.lemmas[i] == spacy_core::UNSET) {
                continue;
            }
            let tree_id = guesses[i];
            if tree_id == NO_TREE {
                if let Some(backoff) = &self.backoff {
                    doc.lemmas[i] = backoff_attr(doc, i, backoff)?;
                }
            } else {
                let lemma = self
                    .trees
                    .apply(u32::try_from(tree_id).map_err(|_| {
                        Error::Component("edit tree guess out of range".into())
                    })?, doc.word(i))?
                    .ok_or_else(|| {
                        // prediction guarantees applicability; a None here is
                        // the Python TypeError on lemma_ = None
                        Error::Component(format!(
                            "edit tree {} unexpectedly inapplicable to '{}'",
                            tree_id,
                            doc.word(i)
                        ))
                    })?;
                doc.lemmas[i] = doc.vocab.strings.add(&lemma);
            }
        }
        Ok(())
    }
}

fn argmax(row: ndarray::ArrayView1<f32>) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (j, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = j;
        }
    }
    best
}

/// `getattr(doc[j], self.backoff)` for the attribute names the backoff can
/// take. Non-underscore names return the HASH-valued token attributes
/// (`token.orth` is the text's string-store hash — `lemma_` then resolves
/// to the same string), underscore names intern fresh strings.
fn backoff_attr(doc: &Doc, i: usize, backoff: &str) -> Result<spacy_strings::HashT> {
    match backoff {
        "orth" | "text" => Ok(doc.words[i]),
        "orth_" | "text_" => Ok(doc.vocab.strings.add(doc.word(i))),
        "lower" => Ok(doc.vocab.get_lexeme(doc.words[i]).lower),
        "lower_" => Ok(doc.vocab.strings.add(doc.word(i).to_lowercase().as_str())),
        other => Err(Error::Unsupported(format!(
            "edit tree lemmatizer backoff attribute '{other}'"
        ))),
    }
}

impl Pipe for EditTreeLemmatizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        let guesses = self.predict(doc)?;
        self.set_annotations(doc, &guesses)
    }
}

impl From<EditTreeLemmatizer> for crate::Component {
    fn from(l: EditTreeLemmatizer) -> crate::Component {
        crate::Component::EditTreeLemmatizer(l)
    }
}
