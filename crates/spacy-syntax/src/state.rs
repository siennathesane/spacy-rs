//! Port of `spacy/pipeline/_parser_internals/_state.pxd` (`StateC`) and the
//! Python-facing surface of `stateclass.pyx` (`StateClass`), spaCy v3.8.21.
//!
//! The state is shared by the arc-eager parser and the Bilu-Moore NER. All
//! label ids are raw `HashT` (u64) — nothing in here touches the string store.
//!
//! Differences from the C++ original (all observable-behavior preserving for
//! greedy inference; see crate docs):
//! * `_left_arcs` / `_right_arcs` are `HashMap<i32, Vec<Arc>>` instead of
//!   `std::unordered_map` (whose iteration order is unspecified in C++ too).
//!   Arc insertion / tombstone / pop semantics are preserved exactly; only the
//!   iteration order of `arcs()` can differ, which no inference path depends on.
//! * Token presets (`TokenC` fields the machine reads: `sent_start`,
//!   `ent_iob`, `ent_type`, the `IS_SPACE` lexeme flag) are snapshotted into
//!   `TokenPresets` at state construction instead of being read live from a
//!   `const TokenC*`.

use spacy_core::{Doc, HashT};
use std::collections::{BTreeSet, HashMap};

/// Missing token id (`B(0)` past the end of the buffer etc.).
pub const NO_TOKEN: i32 = -1;

/// One arc: `head -> child` carrying a label hash (`ArcC` in _state.pxd).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arc {
    pub head: i32,
    pub child: i32,
    pub label: HashT,
}

/// One entity (`SpanC` in structs.pxd). `end == -1` means the entity is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntState {
    pub start: i32,
    pub end: i32,
    pub label: HashT,
}

/// Snapshot of the per-token `TokenC` fields the transition machines read:
/// `sent_start` (tri-state 1 / 0 / -1), `ent_iob` (0/1/2/3), `ent_type` and
/// the `IS_SPACE` lexeme flag.
#[derive(Debug, Clone, Default)]
pub struct TokenPresets {
    pub sent_start: Vec<i8>,
    pub ent_iob: Vec<u8>,
    pub ent_type: Vec<HashT>,
    pub is_space: Vec<bool>,
}

impl TokenPresets {
    /// Snapshot presets from a [`Doc`], mirroring exactly what
    /// `StateC(doc.c, n)` sees in the TokenC array: `sent_start` tri-state,
    /// `ent_iob` / `ent_type`, and the `IS_SPACE` lexeme flag.
    pub fn from_doc(doc: &Doc) -> TokenPresets {
        let n = doc.len();
        let sent_start = (0..n)
            .map(|i| match doc.is_sent_start(i) {
                None => 0i8,
                Some(true) => 1,
                Some(false) => -1,
            })
            .collect();
        let ent_iob = (0..n).map(|i| doc.ent_iob(i)).collect();
        let ent_type = (0..n).map(|i| doc.ent_type(i)).collect();
        let is_space = (0..n).map(|i| doc.token(i).is_space()).collect();
        TokenPresets {
            sent_start,
            ent_iob,
            ent_type,
            is_space,
        }
    }
}

/// Value-of a preset token (`safe_get(i)` in _state.pxd): out-of-range reads
/// return the empty token, whose relevant fields are all zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPreset {
    pub sent_start: i8,
    pub ent_iob: u8,
    pub ent_type: HashT,
    pub is_space: bool,
}

impl Default for TokenPreset {
    fn default() -> Self {
        TokenPreset {
            sent_start: 0,
            ent_iob: 0,
            ent_type: 0,
            is_space: false,
        }
    }
}

/// Port of `StateC`. One parse state over a fixed token sequence.
#[derive(Debug, Clone)]
pub struct State {
    pub length: usize,
    /// Batch offset: this doc's first token index within a multi-doc batch
    /// (`init_batch` accumulates `offset += len(doc)`); feature token ids are
    /// shifted by it.
    pub offset: usize,
    /// Index of the first unconsumed buffer token.
    pub b_i: usize,
    /// Parse stack, bottom-first (`S(i)` reads from the top).
    pub stack: Vec<usize>,
    /// Tokens put back onto the buffer by `unshift`, most-recent first at the
    /// tail (`B(i)` reads from the tail).
    pub rebuffer: Vec<usize>,
    /// Entity stack; the back element is the currently open (or last closed)
    /// entity.
    pub ents: Vec<EntState>,
    /// Tokens that were unshifted and may not be shifted again until a
    /// LeftArc marks them reshiftable.
    pub unshiftable: Vec<u8>,
    /// heads[child] = head, or `NO_TOKEN` if unattached.
    pub heads: Vec<i32>,
    /// head -> arcs with head > child, insertion order (tombstones preserved).
    pub left_arcs: HashMap<i32, Vec<Arc>>,
    /// head -> arcs with head <= child, insertion order (tombstones preserved).
    pub right_arcs: HashMap<i32, Vec<Arc>>,
    /// Sentence starts set dynamically by BREAK (`_sent_starts`).
    pub sent_starts_set: BTreeSet<usize>,
    /// Immutable `TokenC` preset snapshot.
    pub presets: TokenPresets,
}

impl State {
    /// Fresh state over `length` tokens (`new StateC(tokens, length)` with the
    /// given preset snapshot and batch offset).
    pub fn new(length: usize, presets: TokenPresets, offset: usize) -> State {
        assert_eq!(presets.sent_start.len(), length, "preset length mismatch");
        State {
            length,
            offset,
            b_i: 0,
            stack: Vec::new(),
            rebuffer: Vec::new(),
            ents: Vec::new(),
            unshiftable: vec![0; length],
            heads: vec![NO_TOKEN; length],
            left_arcs: HashMap::new(),
            right_arcs: HashMap::new(),
            sent_starts_set: BTreeSet::new(),
            presets,
        }
    }

    /// States for a one-doc batch (offset 0).
    pub fn from_doc(doc: &Doc) -> State {
        State::new(doc.len(), TokenPresets::from_doc(doc), 0)
    }

    /// Port of `TransitionSystem.init_batch`: one state per doc, offsets
    /// accumulating across the batch.
    pub fn init_batch(docs: &[&Doc]) -> Vec<State> {
        let mut offset = 0;
        docs.iter()
            .map(|doc| {
                let st = State::new(doc.len(), TokenPresets::from_doc(doc), offset);
                offset += doc.len();
                st
            })
            .collect()
    }

    // -- accessors ---------------------------------------------------------

    /// `S(i)`: i-th stack item from the top, or -1.
    pub fn s(&self, i: i32) -> i32 {
        if i < 0 {
            return NO_TOKEN;
        }
        let i = i as usize;
        if i >= self.stack.len() {
            return NO_TOKEN;
        }
        self.stack[self.stack.len() - (i + 1)] as i32
    }

    /// `B(i)`: i-th buffer item, or -1 past the end. Reads the rebuffered
    /// tail first, then advances into the unconsumed token range.
    pub fn b(&self, i: i32) -> i32 {
        if i < 0 {
            return NO_TOKEN;
        }
        let i = i as usize;
        if i < self.rebuffer.len() {
            return self.rebuffer[self.rebuffer.len() - (i + 1)] as i32;
        }
        let idx = self.b_i as i64 + (i as i64 - self.rebuffer.len() as i64);
        if idx < 0 || idx >= self.length as i64 {
            NO_TOKEN
        } else {
            idx as i32
        }
    }

    /// `safe_get(i)` + the preset fields: out-of-range reads see the empty
    /// token (all-zero preset values).
    pub fn tok(&self, i: i32) -> TokenPreset {
        if i < 0 || i >= self.length as i32 {
            return TokenPreset::default();
        }
        let i = i as usize;
        TokenPreset {
            sent_start: self.presets.sent_start[i],
            ent_iob: self.presets.ent_iob[i],
            ent_type: self.presets.ent_type[i],
            is_space: self.presets.is_space[i],
        }
    }

    /// `H(child)`: head of child, or -1 (unset / out of range).
    pub fn h(&self, child: i32) -> i32 {
        if child < 0 || child >= self.length as i32 {
            return NO_TOKEN;
        }
        self.heads[child as usize]
    }

    /// `E(i)`: start of the current (back) entity, or -1 if none.
    pub fn e(&self, _i: i32) -> i32 {
        self.ents.last().map(|e| e.start).unwrap_or(NO_TOKEN)
    }

    /// `nth_child` over one arc map: idx is 1-based counting from the map-tail
    /// backwards (i.e. most recently added first); tombstoned arcs are skipped.
    fn nth_child(map: &HashMap<i32, Vec<Arc>>, head: i32, idx: i32) -> i32 {
        if idx < 1 {
            return NO_TOKEN;
        }
        let Some(arcs) = map.get(&head) else {
            return NO_TOKEN;
        };
        let mut child_index = 0;
        for arc in arcs.iter().rev() {
            if arc.child != NO_TOKEN {
                child_index += 1;
                if child_index == idx {
                    return arc.child;
                }
            }
        }
        NO_TOKEN
    }

    /// `L(head, idx)`: idx-th leftmost child.
    pub fn l(&self, head: i32, idx: i32) -> i32 {
        Self::nth_child(&self.left_arcs, head, idx)
    }

    /// `R(head, idx)`: idx-th rightmost child.
    pub fn r(&self, head: i32, idx: i32) -> i32 {
        Self::nth_child(&self.right_arcs, head, idx)
    }

    fn n_arcs(map: &HashMap<i32, Vec<Arc>>, head: i32) -> i32 {
        map.get(&head)
            .map(|arcs| arcs.iter().filter(|a| a.child != NO_TOKEN).count() as i32)
            .unwrap_or(0)
    }

    /// `n_L(head)`.
    pub fn n_l(&self, head: i32) -> i32 {
        Self::n_arcs(&self.left_arcs, head)
    }

    /// `n_R(head)`.
    pub fn n_r(&self, head: i32) -> i32 {
        Self::n_arcs(&self.right_arcs, head)
    }

    /// `l_edge(word)`: arc-eager states track edges as the word itself.
    pub fn l_edge(&self, word: i32) -> i32 {
        word
    }

    /// `r_edge(word)`: arc-eager states track edges as the word itself.
    pub fn r_edge(&self, word: i32) -> i32 {
        word
    }

    /// `is_sent_start(word)`: preset 1 or dynamically marked by BREAK.
    pub fn is_sent_start(&self, word: i32) -> bool {
        if word < 0 || word >= self.length as i32 {
            return false;
        }
        if self.presets.sent_start[word as usize] == 1 {
            return true;
        }
        self.sent_starts_set.contains(&(word as usize))
    }

    /// `cannot_sent_start(word)`: preset -1 (explicitly not a sentence start).
    pub fn cannot_sent_start(&self, word: i32) -> bool {
        if word < 0 || word >= self.length as i32 {
            return false;
        }
        self.presets.sent_start[word as usize] == -1
    }

    /// `set_sent_start(word, value)`: marks value >= 1 in the dynamic set.
    pub fn set_sent_start(&mut self, word: i32, value: i32) {
        if value >= 1 && word >= 0 && word < self.length as i32 {
            self.sent_starts_set.insert(word as usize);
        }
    }

    /// `has_head(child)`.
    pub fn has_head(&self, child: i32) -> bool {
        self.h(child) >= 0
    }

    /// `is_unshiftable(item)`.
    pub fn is_unshiftable(&self, item: i32) -> bool {
        if item < 0 || item as usize >= self.unshiftable.len() {
            return false;
        }
        self.unshiftable[item as usize] != 0
    }

    /// `set_reshiftable(item)`.
    pub fn set_reshiftable(&mut self, item: i32) {
        if item >= 0 && item < self.unshiftable.len() as i32 {
            self.unshiftable[item as usize] = 0;
        }
    }

    /// `empty()`: stack empty.
    pub fn empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// `eol()`: buffer exhausted.
    pub fn eol(&self) -> bool {
        self.buffer_length() == 0
    }

    /// `is_final()`.
    pub fn is_final(&self) -> bool {
        self.stack_depth() <= 0 && self.eol()
    }

    /// `entity_is_open()`.
    pub fn entity_is_open(&self) -> bool {
        self.ents.last().map(|e| e.end == -1).unwrap_or(false)
    }

    /// `stack_depth()`.
    pub fn stack_depth(&self) -> i32 {
        self.stack.len() as i32
    }

    /// `buffer_length()`.
    pub fn buffer_length(&self) -> i32 {
        (self.length - self.b_i) as i32 + self.rebuffer.len() as i32
    }

    /// `get_ent()`: the back entity, or the all-zero span when empty.
    pub fn get_ent(&self) -> EntState {
        self.ents
            .last()
            .copied()
            .unwrap_or(EntState {
                start: 0,
                end: 0,
                label: 0,
            })
    }

    // -- mutations ---------------------------------------------------------

    /// `push()`: move B(0) onto the stack.
    pub fn push(&mut self) {
        let b0 = if !self.rebuffer.is_empty() {
            self.rebuffer.pop().unwrap()
        } else {
            let b0 = self.b_i;
            self.b_i += 1;
            b0
        };
        self.stack.push(b0);
    }

    /// `pop()`.
    pub fn pop(&mut self) {
        self.stack.pop();
    }

    /// `unshift()`: pop S(0) back onto the buffer and bar re-shifting it.
    pub fn unshift(&mut self) {
        let s0 = *self.stack.last().unwrap();
        self.unshiftable[s0] = 1;
        self.rebuffer.push(s0);
        self.stack.pop();
    }

    /// `force_final()`: desperate exit (argmax found no valid move).
    pub fn force_final(&mut self) {
        self.stack.clear();
        self.b_i = self.length;
    }

    /// `add_arc(head, child, label)`: replaces an existing head of `child`.
    pub fn add_arc(&mut self, head: i32, child: i32, label: HashT) {
        if self.has_head(child) {
            let old = self.h(child);
            self.del_arc(old, child);
        }
        let arc = Arc {
            head,
            child,
            label,
        };
        let map = if head > child {
            &mut self.left_arcs
        } else {
            &mut self.right_arcs
        };
        map.entry(head).or_default().push(arc);
        self.heads[child as usize] = head;
    }

    /// `del_arc(h_i, c_i)`: pop the arc if it is last in its bucket, else
    /// tombstone it (head/child = -1), preserving insertion order.
    pub fn del_arc(&mut self, h_i: i32, c_i: i32) {
        let map = if h_i > c_i {
            &mut self.left_arcs
        } else {
            &mut self.right_arcs
        };
        let Some(arcs) = map.get_mut(&h_i) else {
            return;
        };
        if arcs.is_empty() {
            return;
        }
        let last = *arcs.last().unwrap();
        if last.head == h_i && last.child == c_i {
            arcs.pop();
        } else {
            // C++ iterates range(size-1): the last element is only handled by
            // the pop_back branch above.
            let scan_end = arcs.len().saturating_sub(1);
            for arc in arcs.iter_mut().take(scan_end) {
                if arc.head == h_i && arc.child == c_i {
                    arc.head = NO_TOKEN;
                    arc.child = NO_TOKEN;
                    arc.label = 0;
                    break;
                }
            }
        }
    }

    /// `open_ent(label)`.
    pub fn open_ent(&mut self, label: HashT) {
        let start = self.b(0);
        self.ents.push(EntState {
            start,
            end: -1,
            label,
        });
    }

    /// `close_ent()`.
    pub fn close_ent(&mut self) {
        let end = self.b(0) + 1;
        if let Some(e) = self.ents.last_mut() {
            e.end = end;
        }
    }

    /// All live arcs (`get_arcs`): left-map arcs then right-map arcs,
    /// skipping tombstones. Iteration order of the maps is implementation
    /// defined (unordered_map in C++); sort for comparisons.
    pub fn arcs(&self) -> Vec<Arc> {
        let mut out = Vec::new();
        for map in [&self.left_arcs, &self.right_arcs] {
            for arcs in map.values() {
                for &arc in arcs {
                    if arc.head != NO_TOKEN && arc.child != NO_TOKEN {
                        out.push(arc);
                    }
                }
            }
        }
        out
    }

    // -- feature table -----------------------------------------------------

    /// `set_context_tokens(ids, n)`: exact feature token-index table from
    /// _state.pxd, for n in {1, 2, 3, 6, 8, 13}. Missing values are -1. The
    /// n == 13 branch reproduces the resulting layout of the Cython code
    /// (ids[6] is assigned twice; the second assignment wins). Ids are
    /// shifted by the batch offset at the end.
    pub fn set_context_tokens(&self, ids: &mut [i32]) {
        let _g = crate::prof::Guard::new(&crate::prof::T_CONTEXT);
        let n = ids.len();
        match n {
            1 => {
                ids[0] = self.b(0);
            }
            2 => {
                ids[0] = self.b(0);
                ids[1] = self.s(0);
            }
            3 => {
                ids[0] = self.b(0);
                // First word of entity, if any
                if self.entity_is_open() {
                    ids[1] = self.e(0);
                } else {
                    ids[1] = NO_TOKEN;
                }
                // Last word of entity, if within entity
                if ids[0] == NO_TOKEN || ids[1] == NO_TOKEN {
                    ids[2] = NO_TOKEN;
                } else {
                    ids[2] = ids[0] - 1;
                }
            }
            8 => {
                ids[0] = self.b(0);
                ids[1] = self.b(1);
                ids[2] = self.s(0);
                ids[3] = self.s(1);
                ids[4] = self.s(2);
                ids[5] = self.l(self.b(0), 1);
                ids[6] = self.l(self.s(0), 1);
                ids[7] = self.r(self.s(0), 1);
            }
            13 => {
                ids[0] = self.b(0);
                ids[1] = self.b(1);
                ids[2] = self.s(0);
                ids[3] = self.s(1);
                ids[4] = self.s(2);
                ids[5] = self.l(self.s(0), 1);
                // Cython assigns ids[6] twice; the R(S(0), 1) wins.
                ids[6] = self.r(self.s(0), 1);
                ids[7] = self.l(self.b(0), 1);
                ids[8] = self.r(self.s(0), 2);
                ids[9] = self.l(self.s(1), 1);
                ids[10] = self.l(self.s(1), 2);
                ids[11] = self.r(self.s(1), 1);
                ids[12] = self.r(self.s(1), 2);
            }
            6 => {
                for id in ids.iter_mut() {
                    *id = NO_TOKEN;
                }
                if self.b(0) >= 0 {
                    ids[0] = self.b(0);
                }
                if self.entity_is_open() {
                    let ent = self.get_ent();
                    let mut j = 1usize;
                    for i in ent.start..self.b(0) {
                        ids[j] = i;
                        j += 1;
                        if j >= 6 {
                            break;
                        }
                    }
                }
            }
            _ => {
                // Cython: "# TODO error =/" then falls through silently.
            }
        }
        for id in ids.iter_mut() {
            if *id >= 0 {
                *id += self.offset as i32;
            } else {
                *id = NO_TOKEN;
            }
        }
    }

    /// Convenience: feature token ids as a vector.
    pub fn context_tokens(&self, n: usize) -> Vec<i32> {
        let mut ids = vec![NO_TOKEN; n];
        self.set_context_tokens(&mut ids);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// State over 6 tokens: stack [2,1,0] (2 on top), B(0)=3, B(1)=4,
    /// arc 1<-2 labelled, arc 2->3 labelled, entity open at [3..).
    fn fixture_state() -> State {
        let mut st = State::new(
            6,
            TokenPresets {
                sent_start: vec![1, 0, 0, 0, 0, 0],
                ent_iob: vec![0; 6],
                ent_type: vec![0; 6],
                is_space: vec![false; 6],
            },
            0,
        );
        // Push 3 tokens: stack [0,1,2] (2 on top), B(0)=3, B(1)=4.
        for _ in 0..3 {
            st.push();
        }
        assert_eq!(st.stack, vec![0, 1, 2]);
        assert_eq!(st.b(0), 3);
        assert_eq!(st.b(1), 4);
        // arcs: 1 <- 2 (left), 2 -> 3 (right); entity open at 3.
        st.add_arc(2, 1, 700);
        st.add_arc(2, 3, 701);
        st.open_ent(702);
        st
    }

    #[test]
    fn feature_table_n8() {
        let st = fixture_state();
        // B0=3 B1=4 S0=2 S1=1 S2=0 L(B0,1)=-1 L(S0,1)=1 R(S0,1)=3
        assert_eq!(st.context_tokens(8), vec![3, 4, 2, 1, 0, -1, 1, 3]);
    }

    #[test]
    fn feature_table_n13_overwrite_quirk() {
        let st = fixture_state();
        // ids[6] is assigned twice in the Cython; R(S(0),1) wins over
        // L(S(0),2). ids[8] = R(S(0),2) = -1.
        assert_eq!(
            st.context_tokens(13),
            vec![3, 4, 2, 1, 0, 1, 3, -1, -1, -1, -1, -1, -1]
        );
    }

    #[test]
    fn feature_table_n3_and_n6() {
        let mut st = fixture_state();
        // n=3: [B0, E0 (entity open at 3), B0-1]
        assert_eq!(st.context_tokens(3), vec![3, 3, 2]);
        // n=6: ids[0]=B0, then the entity tokens strictly before B0 —
        // ent.start == B0 here, so the range is empty.
        assert_eq!(st.context_tokens(6), vec![3, -1, -1, -1, -1, -1]);
        // ids[2] is only B0-1 when BOTH ids[0] and ids[1] are set; a closed
        // or absent entity makes E0 -1, which forces ids[2] to -1 too.
        st.close_ent();
        assert_eq!(st.context_tokens(3), vec![3, -1, -1]);
        st.ents.clear();
        assert_eq!(st.context_tokens(3), vec![3, -1, -1]);
    }

    #[test]
    fn offset_shifts_feature_ids() {
        let mut st = fixture_state();
        st.offset = 100;
        assert_eq!(st.context_tokens(8), vec![103, 104, 102, 101, 100, -1, 101, 103]);
    }

    #[test]
    fn del_arc_tombstones_and_pops() {
        let presets = TokenPresets {
            sent_start: vec![1, 0, 0, 0],
            ent_iob: vec![0; 4],
            ent_type: vec![0; 4],
            is_space: vec![false; 4],
        };
        let mut st = State::new(4, presets, 0);
        st.add_arc(3, 1, 10);
        st.add_arc(3, 2, 20);
        // L(3,1) reads from the tail: most recently added child first.
        assert_eq!(st.l(3, 1), 2);
        assert_eq!(st.l(3, 2), 1);
        // Re-head child 1: old arc tombstoned (not popped, it is not last).
        st.add_arc(0, 1, 30);
        assert_eq!(st.h(1), 0);
        assert_eq!(st.l(3, 1), 2);
        assert_eq!(st.l(3, 2), -1);
        // Deleting the (now) last arc pops it.
        st.add_arc(0, 2, 40);
        assert_eq!(st.h(2), 0);
        assert_eq!(st.l(3, 1), -1);
    }
}
