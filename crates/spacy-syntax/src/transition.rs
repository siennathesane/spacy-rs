//! Transition-table machinery shared by the arc-eager parser and the
//! Bilu-Moore NER. Port of `transition_system.pyx` (the `Transition` record,
//! `initialize_actions`, `add_action`) plus the `set_valid` /
//! `c_transition_batch` interfaces used by `transition_parser.pyx`.

use crate::{Error, Result};
use crate::state::State;
use spacy_core::{Doc, HashT};

/// A row of the moves table (`Transition` in transition_system.pxd): `kind`
/// is the system-specific move encoding (see `arc_eager` / `ner` modules),
/// `label` the label hash (0 for unlabelled moves), `clas` the class index
/// used by the model output layer (== index in the table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    pub clas: usize,
    pub kind: u32,
    pub label: HashT,
    /// True only for the special "subtok" label (hash of `"subtok"`), which
    /// gets per-transition validity checks in the arc-eager `set_valid`.
    /// We compare the label *string* at table-construction time instead of
    /// hashing in hot paths; equal to Python's `label == SUBTOK_LABEL` check
    /// because SUBTOK_LABEL is exactly `hash_string("subtok")`.
    pub is_subtok: bool,
}

/// System-level move encoding + label. The logical move as used by callers
/// that drive states directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    /// System-specific move int (arc-eager: SHIFT=0..BREAK=4; NER:
    /// MISSING=0..OUT=5).
    pub kind: u32,
    /// Label hash (0 for unlabelled moves).
    pub label: HashT,
}

impl Move {
    pub fn new(kind: u32, label: HashT) -> Move {
        Move { kind, label }
    }
}

/// A label interner: production passes `|s| strings.add(s)`; tests pass a
/// fixture lookup so the state machines never depend on hashing being
/// implemented.
pub type Interner<'a> = &'a dyn Fn(&str) -> HashT;

/// Behaviors shared by both transition systems (`TransitionSystem` base
/// class). Concrete systems implement the per-move validity + application.
pub trait TransitionSystem {
    /// The moves table; `clas` == index.
    fn transitions(&self) -> &[Transition];

    fn n_moves(&self) -> usize {
        self.transitions().len()
    }

    fn transition(&self, clas: usize) -> &Transition {
        &self.transitions()[clas]
    }

    /// Per-transition validity (`self.c[i].is_valid(st, self.c[i].label)`).
    fn is_valid_clas(&self, clas: usize, st: &State) -> bool {
        let t = self.transition(clas);
        self.is_valid(t, st)
    }

    /// Per-transition validity with the transition's own label.
    fn is_valid(&self, t: &Transition, st: &State) -> bool;

    /// Apply the transition's state update (`t.do(st, t.label)`).
    fn apply(&self, t: &Transition, st: &mut State);

    /// Apply by class index.
    fn apply_clas(&self, clas: usize, st: &mut State) {
        let t = *self.transition(clas);
        self.apply(&t, st);
    }

    /// `set_valid` (TransitionSystem default): per-transition validity.
    /// The arc-eager system overrides this with the label-0 fast path.
    fn set_valid(&self, st: &State) -> Vec<i32> {
        self.transitions()
            .iter()
            .map(|t| self.is_valid(t, st) as i32)
            .collect()
    }

    /// `set_annotations(state, doc)`: write the finished state onto the Doc.
    fn set_annotations(&self, st: &State, doc: &mut Doc) -> Result<()>;

    /// `add_action`: append a (move, label) transition if new; returns whether
    /// the table grew. `initialize_actions` relies on the made-up frequency
    /// bookkeeping in `labels_mut()`.
    fn add_action(&mut self, interner: Interner, action: u32, label_name: &str) -> bool;
}

/// Frequency bookkeeping mirroring `TransitionSystem.labels`:
/// action -> label name -> freq (may be negative for synthesized entries).
pub type LabelFreqs = Vec<std::collections::HashMap<String, i64>>;

/// Port of `TransitionSystem.initialize_actions` (shared by both systems,
/// parameterized by the system-specific `add_action`).
///
/// Iterates actions in ascending int order, labels by (freq, name) ascending
/// then reversed (freq desc, name desc). Negative-freq entries are added in a
/// second pass, sorted descending. This ordering defines the model's class
/// indices, so it must not be reordered.
pub fn initialize_actions_impl(
    table: &mut Vec<Transition>,
    labels: &mut LabelFreqs,
    add_action: &mut dyn FnMut(&mut Vec<Transition>, &mut LabelFreqs, Interner, u32, &str) -> bool,
    interner: Interner,
    labels_by_action: &[std::collections::HashMap<String, i64>],
) {
    table.clear();
    labels.clear();
    for (action, freqs) in labels_by_action.iter().enumerate() {
        let action = action as u32;
        while labels.len() <= action as usize {
            labels.push(std::collections::HashMap::new());
        }
        let mut sorted_labels: Vec<(i64, &String)> =
            freqs.iter().map(|(l, f)| (*f, l)).collect();
        sorted_labels.sort();
        sorted_labels.reverse();
        let mut added_labels: Vec<(i64, String)> = Vec::new();
        let mut added_actions: std::collections::HashMap<String, Vec<u32>> =
            std::collections::HashMap::new();
        for (freq, label_str) in sorted_labels {
            if freq < 0 {
                added_labels.push((freq, label_str.clone()));
                added_actions
                    .entry(label_str.clone())
                    .or_default()
                    .push(action);
            } else {
                add_action(table, labels, interner, action, label_str);
                labels[action as usize].insert(label_str.clone(), freq);
            }
        }
        // Added (freq < 0) labels sort by (freq, label) descending.
        added_labels.sort();
        added_labels.reverse();
        for (freq, label_str) in added_labels {
            let Some(actions) = added_actions.get(&label_str) else {
                continue;
            };
            for &action in actions {
                add_action(table, labels, interner, action, &label_str);
                labels[action as usize].insert(label_str.clone(), freq);
            }
        }
    }
}

/// Port of `TransitionSystem.lookup_transition` for string names: split the
/// first `-`, resolve the label, find the (move, label) row. The caller
/// supplies the label resolution (arc-eager uses `store.find`, i.e. a strict
/// lookup; NER uses `store.add`). `move_name` here is the single-letter code
/// ("S", "D", ...).
pub fn resolve_named_move(
    name: &str,
    move_names: &[&str],
    resolve_label: &dyn Fn(&str) -> Result<HashT>,
) -> Result<(u32, HashT)> {
    let (move_str, label_str) = match name.split_once('-') {
        Some((m, l)) => (m, l),
        None => (name, ""),
    };
    let label = if label_str.is_empty() {
        0
    } else {
        resolve_label(label_str)?
    };
    let Some(kind) = move_names.iter().position(|&m| m == move_str) else {
        return Err(Error::UnknownMoveName(name.to_string()));
    };
    Ok((kind as u32, label))
}
