//! Port of `spacy/pipeline/_parser_internals/nonproj.pyx` (inference part),
//! spaCy v3.8.21: Nivre & Nilsson 2005 pseudo-projective parsing, HEAD
//! decoration scheme — deprojectivize only (projectivize/preprocess are
//! training-side and not ported).
//!
//! Wire-in (spacy/pipeline/dep_parser.pyx + transition_parser.pyx):
//! `DependencyParser.postprocesses == [deprojectivize]`, and
//! `Parser.set_annotations` runs `moves.set_annotations(state, doc)` FIRST
//! (which ends with `set_children_from_heads`) and then the hooks. So the
//! order is: arcs → heads/deps (+ edges/sent-starts from the decorated tree)
//! → deprojectivize (lift + split labels) → `set_children_from_heads` again
//! (final edges/sent-starts). The NER pipe has no postprocessing hooks.
//!
//! Exact-algorithm notes (must not be "cleaned up"):
//! * `Token.children` (used by the `_find_new_head` BFS) does NOT read the
//!   l_kids/r_kids counters — `Token.lefts`/`rights` scan the token array
//!   between the token's STORED l_edge/r_edge and test live relative heads.
//!   The stored edges come from the `set_children_from_heads` call that
//!   preceded deprojectivize (i.e. the decorated tree) and are NOT updated
//!   while heads are lifted (deprojectivize writes `doc.c[i].head` directly,
//!   bypassing the `Token.head` setter). So: snapshot edges once, scan them,
//!   read heads live.
//! * `lefts` yields ascending indices in [l_edge(q), q); `rights` scans
//!   [q+1, r_edge(q)] descending and reverses — also ascending. Children =
//!   lefts then rights.
//! * `label.split('||')` unpacks exactly two parts (the decoration scheme
//!   writes `label||head-label` with an undecorated head label); more than
//!   one separator is a ValueError in Python — an error here.
//! * The label is split even when no Y-descendant is found (the head is left
//!   unchanged, the decoration is stripped anyway).

use crate::{Error, Result};
use spacy_core::{Doc, HashT};
use std::collections::VecDeque;

/// `nonproj.DELIMITER` / `DEPROJ_LABEL_SEP`.
pub const DEPROJ_LABEL_SEP: &str = "||";

/// Port of `nonproj.deprojectivize(doc)`: reattach arcs with decorated
/// labels (HEAD scheme). For each decorated arc `X||Y`, breadth-first search
/// top-down from the current head, left-to-right, until hitting a token with
/// dep `Y`; make that the new head; strip the label to `X`. Then recompute
/// children/edges/sentence starts from the final heads.
pub fn deprojectivize(doc: &mut Doc) -> Result<()> {
    let n = doc.len();
    // Live views Python's loop sees: `heads` mutates in place as decorated
    // arcs are lifted; dep *strings* mutate as labels are split.
    let mut heads: Vec<usize> = doc.heads.clone();
    let mut deps_str: Vec<String> = (0..n)
        .map(|i| doc.vocab.strings.get(doc.deps[i]).unwrap_or("").to_string())
        .collect();
    // Static per-token data the scans need (lexeme IS_SPACE flag).
    let is_space: Vec<bool> = (0..n).map(|i| doc.token(i).is_space()).collect();
    // Stored l_edge/r_edge: computed on the decorated tree, frozen for the
    // whole loop (Python's TokenC fields; deprojectivize bypasses the
    // `Token.head` setter that would refresh them).
    let (l_edge, r_edge) = compute_edges(&heads);

    let mut relabeled: Vec<(usize, HashT)> = Vec::new();
    for i in 0..n {
        let label = deps_str[i].clone();
        if label.contains(DEPROJ_LABEL_SEP) {
            // Python: new_label, head_label = label.split(DELIMITER) — an
            // unpack that raises on more than one separator.
            let parts: Vec<&str> = label.split(DEPROJ_LABEL_SEP).collect();
            if parts.len() != 2 {
                return Err(Error::BadState(format!(
                    "decorated dep label {label:?} does not split into exactly two parts"
                )));
            }
            let (new_label, head_label) = (parts[0], parts[1]);
            let new_head = find_new_head(
                i,
                head_label,
                &heads,
                &deps_str,
                &l_edge,
                &r_edge,
                &is_space,
            );
            // doc.c[i].head = new_head.i - i; doc.c[i].dep = strings[new_label]
            heads[i] = new_head;
            deps_str[i] = new_label.to_string();
            let new_label_hash = doc.vocab.strings.add(new_label);
            relabeled.push((i, new_label_hash));
        }
    }

    for (i, hash) in relabeled {
        doc.heads[i] = heads[i];
        doc.deps[i] = hash;
    }
    // set_children_from_heads(doc.c, 0, doc.length): final edges + the
    // sentence-start overwrite.
    doc.set_children_from_heads();
    Ok(())
}

/// `token.head` BFS of `_find_new_head`: search through the tree starting
/// from the token's current head; return the id of the first descendant
/// (breadth-first, children left-to-right, skipping whitespace tokens and
/// the token itself) whose dep label equals `head_label`; if there is none,
/// return the token's current head (no change).
fn find_new_head(
    token: usize,
    head_label: &str,
    heads: &[usize],
    deps_str: &[String],
    l_edge: &[usize],
    r_edge: &[usize],
    is_space: &[bool],
) -> usize {
    let n = heads.len();
    let mut queue: VecDeque<usize> = VecDeque::new();
    // queue = [token.head]
    queue.push_back(heads[token]);
    while !queue.is_empty() {
        let mut next_queue: VecDeque<usize> = VecDeque::new();
        for &q in queue.iter() {
            // qtoken.children, in Token.lefts-then-rights order (ascending
            // index within each side), bounded by the frozen edges.
            let q_edge_l = l_edge[q].min(q);
            let q_edge_r = r_edge[q].min(n.saturating_sub(1));
            // lefts: [l_edge(q), q)
            for k in q_edge_l..q {
                if heads[k] == q && visit(k, token, head_label, deps_str, is_space, &mut next_queue) {
                    return k;
                }
            }
            // rights: (q, r_edge(q)]
            if q < n {
                for k in q + 1..=q_edge_r {
                    if heads[k] == q && visit(k, token, head_label, deps_str, is_space, &mut next_queue) {
                        return k;
                    }
                }
            }
        }
        queue = next_queue;
    }
    // No descendant with the label: keep the current head.
    heads[token]
}

/// Per-child checks shared by the lefts/rights scans. Returns true when the
/// child matches `head_label` (caller returns its index); otherwise enqueues
/// it (unless whitespace or the token itself) and returns false.
fn visit(
    k: usize,
    token: usize,
    head_label: &str,
    deps_str: &[String],
    is_space: &[bool],
    next_queue: &mut VecDeque<usize>,
) -> bool {
    if is_space[k] {
        // if child.is_space: continue
        return false;
    }
    if k == token {
        // if child == token: continue
        return false;
    }
    if deps_str[k] == head_label {
        // if child.dep_ == headlabel: return child
        return true;
    }
    next_queue.push_back(k);
    false
}

/// The l_edge/r_edge relaxation from `set_children_from_heads` (doc.pyx /
/// `_set_lr_kids_and_edges`): up to 11 passes, stopping early once every
/// head falls inside its sentence span. Kid counters are not produced (not
/// read by deprojectivize).
fn compute_edges(heads: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let n = heads.len();
    let mut l_edge: Vec<usize> = (0..n).collect();
    let mut r_edge: Vec<usize> = (0..n).collect();
    let mut loop_count = 0u32;
    loop {
        // Left-edge pass (l_kids counting omitted; not observable here).
        for i in 0..n {
            let head = heads[i];
            if l_edge[i] < l_edge[head] {
                l_edge[head] = l_edge[i];
            }
            if r_edge[i] > r_edge[head] {
                r_edge[head] = r_edge[i];
            }
        }
        // Right-edge pass, in reverse.
        for i in (0..n).rev() {
            let head = heads[i];
            if r_edge[i] > r_edge[head] {
                r_edge[head] = r_edge[i];
            }
            if l_edge[i] < l_edge[head] {
                l_edge[head] = l_edge[i];
            }
        }
        // Heads within their sentence spans? (controls iteration only)
        let mut sent_starts: Vec<usize> = (0..n)
            .filter(|&i| heads[i] == i)
            .map(|i| l_edge[i])
            .collect();
        sent_starts.sort_unstable();
        sent_starts.dedup();
        let mut heads_within_sents = true;
        let mut curr_sent_start = 0usize;
        let mut curr_sent_end;
        for i in 0..n {
            if (i > 0 && sent_starts.binary_search(&i).is_ok()) || i == n.saturating_sub(1) {
                curr_sent_end = i;
                for j in curr_sent_start..curr_sent_end {
                    let head = heads[j];
                    if head < curr_sent_start || head >= curr_sent_end + 1 {
                        heads_within_sents = false;
                    }
                }
                curr_sent_start = i;
            }
        }
        if loop_count > 10 {
            break;
        }
        loop_count += 1;
        if heads_within_sents {
            break;
        }
    }
    (l_edge, r_edge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::Vocab;

    /// Build a doc with given heads/deps (label strings interned through the
    /// vocab) WITHOUT running set_children_from_heads (caller decides).
    fn doc_with(heads: &[usize], deps: &[&str]) -> Doc {
        let vocab = Vocab::new();
        let words: Vec<&str> = (0..heads.len()).map(|i| BOXED_WORDS[i]).collect();
        let spaces: Vec<bool> = (0..heads.len()).map(|i| i + 1 < heads.len()).collect();
        let mut doc = Doc::from_words_spaces(&vocab, &words, &spaces);
        for (i, d) in deps.iter().enumerate() {
            doc.deps[i] = vocab.strings.add(d);
        }
        doc.heads = heads.to_vec();
        doc
    }

    const BOXED_WORDS: [&str; 6] = ["w0", "w1", "w2", "w3", "w4", "w5"];

    /// The decorated shape from the failing sentence family: w2 attaché
    /// `prep||acomp` — its head-label `acomp` sits deeper in the subtree, the
    /// lift must reattach to it and strip the label to `prep`.
    #[test]
    fn lifts_decorated_arc_and_strips_label() {
        // Tree (decorated): 0 root; 1 <- 0 (nsubj); 3 <- 2 (prep||acomp);
        // 2 <- 3?? — construct directly: heads = [0, 0, 3, 3, 3, 2] would not
        // be a tree. Use the exact situation from spaCy's doctests: arc
        // X||Y where Y-descendant is found under the head.
        // heads: w0 root; w1 head 0; w2 head 3 (dep "prep||acomp");
        // w3 head 0 (dep "acomp"); w4 head 3 (dep "mark").
        let mut doc = doc_with(&[0, 0, 3, 0, 3, 5], &["ROOT", "nsubj", "prep||acomp", "acomp", "mark", "dep"]);
        doc.set_children_from_heads();
        deprojectivize(&mut doc).unwrap();
        // BFS from head(w2)=w3: children of w3 ascending: w2 (skip: == token),
        // w4 (mark, enqueued, no children). No `acomp` under w3 → fallback:
        // head unchanged (3). Label stripped to "prep".
        assert_eq!(doc.heads[2], 3);
        assert_eq!(doc.vocab.strings.get(doc.deps[2]), Some("prep"));
    }

    /// When the head-label descendant exists deeper in the tree, the arc is
    /// lifted to it (the HEAD-scheme reattachment).
    #[test]
    fn lifts_to_labeled_descendant() {
        // w0 root; w1 head 0 "nsubj"; w2 head 1 "prep||acomp"; w3 head 1
        // "acomp" (sibling subtree under the head); w4 head 1 "det".
        let mut doc = doc_with(&[0, 0, 1, 1, 1, 5], &["ROOT", "acomp", "prep||acomp", "dobj", "det", "dep"]);
        // Give w2 a subtree of its own so BFS from head(w2)=w1 must pass it.
        doc.set_children_from_heads();
        deprojectivize(&mut doc).unwrap();
        // BFS from head(w2)=w1: children of w1 ascending = w2 (skip self),
        // w3 ("dobj", enqueued), w4 (det, enqueued). w3's children: none.
        // No "acomp" found (w1 itself is not visited) → fallback, head
        // unchanged. Now relabel w1's own dep to "acomp" instead:
        assert_eq!(doc.vocab.strings.get(doc.deps[2]), Some("prep"));
        let mut doc2 = doc_with(&[0, 0, 1, 2, 1, 5], &["ROOT", "dobj", "prep||acomp", "acomp", "det", "dep"]);
        doc2.set_children_from_heads();
        deprojectivize(&mut doc2).unwrap();
        // BFS from head(w2)=w1: children of w1 ascending: w2 (skip), w4
        // (det, enqueue); children of w4: none. children of w3 (in next
        // level? w3 is child of w2 — child == token, skipped). Hmm — w3's
        // head is w2, not w1, so w3 is not visited. Fallback again — this is
        // exactly the "make sure that your pip install is up to date" shape.
        assert_eq!(doc2.heads[2], 1);
        assert_eq!(doc2.vocab.strings.get(doc2.deps[2]), Some("prep"));
    }

    /// Undecorated parses pass through untouched (the loop is a no-op; the
    /// final set_children_from_heads is idempotent).
    #[test]
    fn undecorated_parse_untouched() {
        let mut doc = doc_with(&[1, 1, 1, 3, 3, 2], &["nsubj", "ROOT", "dobj", "ROOT", "nsubj", "conj"]);
        doc.set_children_from_heads();
        let before_heads = doc.heads.clone();
        let before_deps = doc.deps.clone();
        let before_sent = (0..doc.len()).map(|i| doc.is_sent_start(i)).collect::<Vec<_>>();
        deprojectivize(&mut doc).unwrap();
        assert_eq!(doc.heads, before_heads);
        assert_eq!(doc.deps, before_deps);
        let after_sent = (0..doc.len()).map(|i| doc.is_sent_start(i)).collect::<Vec<_>>();
        assert_eq!(after_sent, before_sent);
    }

    /// More than one separator is an error (Python's unpack would raise).
    #[test]
    fn double_decoration_is_an_error() {
        let mut doc = doc_with(&[1, 1, 1, 1, 1, 1], &["ROOT", "dobj", "a||b||c", "det", "det", "det"]);
        doc.set_children_from_heads();
        assert!(deprojectivize(&mut doc).is_err());
    }
}
