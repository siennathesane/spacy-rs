//! Port of `spacy/pipeline/_parser_internals/arc_eager.pyx` (ArcEager
//! transition system), spaCy v3.8.21 — move encoding, per-move validity,
//! transitions, moves-table construction, and annotation write-back.
//!
//! Move encoding (`cdef enum` order, do not change):
//! `SHIFT=0, REDUCE=1, LEFT=2, RIGHT=3, BREAK=4`; `MOVE_NAMES = ["S","D","L","R","B"]`
//! (REDUCE is named "D"). Each (move, label) pair is one class; the class
//! index is the row order of the moves table, built by `initialize_actions`.

use crate::{Error, Result};
use crate::state::State;
use crate::transition::{
    initialize_actions_impl, resolve_named_move, Interner, LabelFreqs, Move, Transition,
    TransitionSystem,
};
use spacy_core::{Doc, HashT};

pub const SHIFT: u32 = 0;
pub const REDUCE: u32 = 1;
pub const LEFT: u32 = 2;
pub const RIGHT: u32 = 3;
pub const BREAK: u32 = 4;
pub const N_MOVES: usize = 5;

pub const MOVE_NAMES: [&str; N_MOVES] = ["S", "D", "L", "R", "B"];

/// Port of `ArcEager(TransitionSystem)`. Holds the flat moves table plus the
/// label-frequency bookkeeping that `add_action` / `initialize_actions` need
/// (mirrors `TransitionSystem.labels`).
#[derive(Debug, Clone, Default)]
pub struct ArcEager {
    /// `strings.add("ROOT")` — set via [`ArcEager::with_root_label`] /
    /// production constructors. Unlabelled systems may leave it 0.
    pub root_label: HashT,
    pub table: Vec<Transition>,
    pub labels: LabelFreqs,
}

impl ArcEager {
    pub fn new() -> ArcEager {
        ArcEager::default()
    }

    /// Production-style construction: intern "ROOT" through the interner.
    pub fn with_interner(interner: Interner) -> ArcEager {
        ArcEager {
            root_label: interner("ROOT"),
            ..ArcEager::default()
        }
    }

    pub fn with_root_label(root_label: HashT) -> ArcEager {
        ArcEager {
            root_label,
            ..ArcEager::default()
        }
    }

    /// Fixture/deserialization path: build the table from exact (move, label)
    /// rows in class order.
    pub fn from_table(root_label: HashT, rows: Vec<(u32, HashT, bool)>) -> ArcEager {
        ArcEager {
            root_label,
            table: rows
                .into_iter()
                .enumerate()
                .map(|(clas, (kind, label, is_subtok))| Transition {
                    clas,
                    kind,
                    label,
                    is_subtok,
                })
                .collect(),
            labels: Vec::new(),
        }
    }

    /// Port of `ArcEager.get_actions` (labels-only path; the `examples` /
    /// `min_freq` branches are training-only and not ported).
    pub fn get_actions(
        left_labels: &[&str],
        right_labels: &[&str],
        learn_tokens: bool,
    ) -> [std::collections::HashMap<String, i64>; N_MOVES] {
        let mut actions: [std::collections::HashMap<String, i64>; N_MOVES] = Default::default();
        actions[SHIFT as usize].insert(String::new(), 1);
        actions[REDUCE as usize].insert(String::new(), 1);
        for label in left_labels {
            actions[LEFT as usize].insert(label.to_string(), 1);
            actions[SHIFT as usize].insert(label.to_string(), 1);
        }
        for label in right_labels {
            actions[RIGHT as usize].insert(label.to_string(), 1);
            actions[REDUCE as usize].insert(label.to_string(), 1);
        }
        // Ensure these actions are present
        actions[BREAK as usize].entry("ROOT".to_string()).or_insert(0);
        if learn_tokens {
            actions[RIGHT as usize].entry("subtok".to_string()).or_insert(0);
            actions[LEFT as usize].entry("subtok".to_string()).or_insert(0);
        }
        // Used for backoff
        actions[RIGHT as usize].entry("dep".to_string()).or_insert(0);
        actions[LEFT as usize].entry("dep".to_string()).or_insert(0);
        actions
    }

    /// Port of `TransitionSystem.initialize_actions` (with the arc-eager
    /// `add_action`). Defines class order — see module docs.
    pub fn initialize_actions(
        &mut self,
        interner: Interner,
        labels_by_action: &[std::collections::HashMap<String, i64>],
    ) {
        initialize_actions_impl(
            &mut self.table,
            &mut self.labels,
            &mut |table, labels, interner, action, label| {
                Self::add_action_impl(table, labels, interner, action, label)
            },
            interner,
            labels_by_action,
        );
    }

    /// Port of `TransitionSystem.add_action`.
    pub fn add_action(&mut self, interner: Interner, action: u32, label_name: &str) -> bool {
        Self::add_action_impl(&mut self.table, &mut self.labels, interner, action, label_name)
    }

    fn add_action_impl(
        table: &mut Vec<Transition>,
        labels: &mut LabelFreqs,
        interner: Interner,
        action: u32,
        label_name: &str,
    ) -> bool {
        let label_id = interner(label_name);
        if table
            .iter()
            .any(|t| t.kind == action && t.label == label_id)
        {
            return false;
        }
        table.push(Transition {
            clas: table.len(),
            kind: action,
            label: label_id,
            is_subtok: label_name == "subtok",
        });
        while labels.len() <= action as usize {
            labels.push(std::collections::HashMap::new());
        }
        let freqs = &mut labels[action as usize];
        let mut new_freq = if freqs.is_empty() {
            -1
        } else {
            *freqs.values().min().unwrap()
        };
        if new_freq > 0 {
            new_freq = 0;
        }
        freqs.insert(label_name.to_string(), new_freq - 1);
        true
    }

    /// Port of `ArcEager.lookup_transition(name_or_id)`: int -> table row;
    /// name -> split label (strict `strings[label]` lookup) -> (move, label)
    /// row.
    pub fn lookup_transition(&self, strings: &spacy_core::StringStore, name: &str) -> Result<Transition> {
        if let Ok(i) = name.parse::<usize>() {
            return self
                .table
                .get(i)
                .copied()
                .ok_or_else(|| Error::UnknownTransition(name.to_string()));
        }
        let (kind, label) = resolve_named_move(name, &MOVE_NAMES, &|label_str| {
            strings
                .find(label_str)
                .ok_or_else(|| Error::UnknownLabel(label_str.to_string()))
        })?;
        self.table
            .iter()
            .copied()
            .find(|t| t.kind == kind && t.label == label)
            .ok_or_else(|| Error::UnknownTransition(name.to_string()))
    }

    /// `move_name(move, label)` — needs the store to render label strings.
    pub fn move_name(&self, strings: &spacy_core::StringStore, kind: u32, label: HashT) -> String {
        let label_str = strings.get(label).unwrap_or("");
        if label_str.is_empty() {
            MOVE_NAMES[kind as usize].to_string()
        } else {
            format!("{}-{}", MOVE_NAMES[kind as usize], label_str)
        }
    }

    /// `class_name(clas)`.
    pub fn class_name(&self, strings: &spacy_core::StringStore, clas: usize) -> String {
        let t = self.transition(clas);
        self.move_name(strings, t.kind, t.label)
    }

    /// The logical `Move` for a class index.
    pub fn move_of(&self, clas: usize) -> Move {
        let t = self.transition(clas);
        Move::new(t.kind, t.label)
    }

    /// Initial state over one doc (`init_batch` of one).
    pub fn init_state(doc: &Doc) -> State {
        State::from_doc(doc)
    }

    /// States for a doc batch with accumulating offsets (`init_batch`).
    pub fn init_batch(docs: &[&Doc]) -> Vec<State> {
        State::init_batch(docs)
    }
}

impl TransitionSystem for ArcEager {
    fn transitions(&self) -> &[Transition] {
        &self.table
    }

    /// Per-move validity, exact port of `Shift.is_valid` / `Reduce.is_valid` /
    /// `LeftArc.is_valid` / `RightArc.is_valid` / `Break.is_valid` with the
    /// transition's own label. The `label == SUBTOK_LABEL` checks map to the
    /// construction-time `is_subtok` flag (see `Transition`).
    fn is_valid(&self, t: &Transition, st: &State) -> bool {
        match t.kind {
            SHIFT => {
                // If stack is empty; at least two words in sentence; word has
                // not been shifted before.
                if st.stack_depth() == 0 {
                    true
                } else if st.buffer_length() < 2 {
                    false
                } else if st.is_sent_start(st.b(0)) {
                    false
                } else {
                    !st.is_unshiftable(st.b(0))
                }
            }
            REDUCE => {
                if st.stack_depth() == 0 {
                    false
                } else if st.buffer_length() == 0 {
                    true
                } else if st.stack_depth() == 1 && st.cannot_sent_start(st.l_edge(st.b(0))) {
                    false
                } else {
                    true
                }
            }
            LEFT => {
                if st.stack_depth() == 0 {
                    false
                } else if st.buffer_length() == 0 {
                    false
                } else if st.is_sent_start(st.b(0)) {
                    false
                } else {
                    !(t.is_subtok && st.s(0) != st.b(0) - 1)
                }
            }
            RIGHT => {
                if st.stack_depth() == 0 {
                    false
                } else if st.buffer_length() == 0 {
                    false
                } else if st.is_sent_start(st.b(0)) {
                    false
                } else {
                    !(t.is_subtok && st.s(0) != st.b(0) - 1)
                }
            }
            BREAK => {
                if st.buffer_length() < 2 {
                    false
                } else if st.b(1) != st.b(0) + 1 {
                    false
                } else if st.is_sent_start(st.b(1)) {
                    false
                } else {
                    !st.cannot_sent_start(st.b(1))
                }
            }
            _ => false,
        }
    }

    /// Per-move state update (`Shift.transition` etc.), exact port.
    fn apply(&self, t: &Transition, st: &mut State) {
        match t.kind {
            SHIFT => {
                st.push();
            }
            REDUCE => {
                if st.has_head(st.s(0)) || st.stack_depth() == 1 {
                    st.pop();
                } else {
                    st.unshift();
                }
            }
            LEFT => {
                st.add_arc(st.b(0), st.s(0), t.label);
                // If we change the stack, it's okay to remove the shifted
                // mark, as we can't get in an infinite loop this way.
                st.set_reshiftable(st.b(0));
                st.pop();
            }
            RIGHT => {
                st.add_arc(st.s(0), st.b(0), t.label);
                st.push();
            }
            BREAK => {
                st.set_sent_start(st.b(1), 1);
            }
            _ => {}
        }
    }

    /// Port of `ArcEager.set_valid`: compute the five move-level validities
    /// with label 0, then per transition use them unless the transition
    /// carries the special "subtok" label (which gets its own check).
    fn set_valid(&self, st: &State) -> Vec<i32> {
        let mut base = [0i32; N_MOVES];
        for (i, kind) in [SHIFT, REDUCE, LEFT, RIGHT, BREAK].iter().enumerate() {
            let t = Transition {
                clas: 0,
                kind: *kind,
                label: 0,
                is_subtok: false,
            };
            base[i] = self.is_valid(&t, st) as i32;
        }
        self.table
            .iter()
            .map(|t| {
                if t.is_subtok {
                    self.is_valid(t, st) as i32
                } else {
                    base[t.kind as usize]
                }
            })
            .collect()
    }

    /// Apply by class index.
    fn apply_clas(&self, clas: usize, st: &mut State) {
        let t = *self.transition(clas);
        self.apply(&t, st);
    }

    /// Port of `ArcEager.set_annotations`: arcs write absolute heads + dep
    /// label hashes; unattached tokens become roots carrying `root_label`;
    /// then `set_children_from_heads` (spacy-core's exact port of doc.pyx)
    /// recomputes edges and overwrites the sentence starts.
    fn set_annotations(&self, st: &State, doc: &mut Doc) -> Result<()> {
        for arc in st.arcs() {
            let child = arc.child as usize;
            if child >= doc.len() {
                return Err(Error::BadState(format!(
                    "arc child {child} out of range (doc len {})",
                    doc.len()
                )));
            }
            doc.heads[child] = arc.head as usize;
            doc.deps[child] = arc.label;
        }
        for i in 0..doc.len() {
            if doc.heads[i] == i {
                doc.deps[i] = self.root_label;
            }
        }
        doc.set_children_from_heads();
        Ok(())
    }

    fn add_action(&mut self, interner: Interner, action: u32, label_name: &str) -> bool {
        Self::add_action_impl(&mut self.table, &mut self.labels, interner, action, label_name)
    }
}
