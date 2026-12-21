//! Port of `spacy/pipeline/_parser_internals/ner.pyx` (`BiluoPushDown`,
//! Bilu-Moore transition system), spaCy v3.8.21 — move encoding, per-move
//! validity (incl. preset-entity interaction), transitions, moves-table
//! construction (the `U-` / `O` special cases), and entity write-back.
//!
//! Move encoding (`cdef enum` order, do not change):
//! `MISSING=0, BEGIN=1, IN=2, LAST=3, UNIT=4, OUT=5`;
//! `MOVE_NAMES = ["M","B","I","L","U","O"]`. Class rows: one per
//! (B/I/L/U, entity label) plus unlabelled `UNIT` ("U-") and `OUT` ("O").
//! MISSING is a pseudo-transition (always invalid, never in the table).

use crate::{Error, Result};
use crate::state::State;
use crate::transition::{
    initialize_actions_impl, resolve_named_move, Interner, LabelFreqs, Move, Transition,
    TransitionSystem,
};
use spacy_core::{Doc, HashT};

pub const MISSING: u32 = 0;
pub const BEGIN: u32 = 1;
pub const IN: u32 = 2;
pub const LAST: u32 = 3;
pub const UNIT: u32 = 4;
pub const OUT: u32 = 5;
pub const N_MOVES: usize = 6;

pub const MOVE_NAMES: [&str; N_MOVES] = ["M", "B", "I", "L", "U", "O"];

/// Port of `BiluoPushDown(TransitionSystem)`.
#[derive(Debug, Clone, Default)]
pub struct BiluMooreNer {
    pub table: Vec<Transition>,
    pub labels: LabelFreqs,
}

impl BiluMooreNer {
    pub fn new() -> BiluMooreNer {
        BiluMooreNer::default()
    }

    /// Fixture/deserialization path: build the table from exact (move, label)
    /// rows in class order.
    pub fn from_table(rows: Vec<(u32, HashT, bool)>) -> BiluMooreNer {
        BiluMooreNer {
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

    /// Port of `BiluoPushDown.get_actions` (labels-only path; examples are
    /// training-only). OUT and UNIT get the empty label; entity types are
    /// added for BEGIN / IN / LAST / UNIT.
    pub fn get_actions(
        entity_types: &[&str],
    ) -> [std::collections::HashMap<String, i64>; N_MOVES] {
        let mut actions: [std::collections::HashMap<String, i64>; N_MOVES] = Default::default();
        actions[OUT as usize].insert(String::new(), 1);
        actions[UNIT as usize].insert(String::new(), 1);
        for entity_type in entity_types {
            for action in [BEGIN, IN, LAST, UNIT] {
                actions[action as usize].insert(entity_type.to_string(), 1);
            }
        }
        actions
    }

    /// Port of `TransitionSystem.initialize_actions` (with the NER
    /// `add_action`). Defines class order.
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

    pub fn add_action(&mut self, interner: Interner, action: u32, label_name: &str) -> bool {
        Self::add_action_impl(&mut self.table, &mut self.labels, interner, action, label_name)
    }

    /// Port of `BiluoPushDown.add_action`: OUT only keeps the empty label,
    /// MISSING is rejected outright.
    fn add_action_impl(
        table: &mut Vec<Transition>,
        labels: &mut LabelFreqs,
        interner: Interner,
        action: u32,
        label_name: &str,
    ) -> bool {
        let label_id = interner(label_name);
        if action == OUT && label_id != 0 {
            return false;
        }
        if action == MISSING {
            return false;
        }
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
            is_subtok: false,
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

    /// Port of `BiluoPushDown.lookup_transition`: name -> (move, label), with
    /// labels interned through `strings.add` (not a strict lookup). The
    /// MISSING pseudo-transition is returned for '-' / '' / None-names.
    pub fn lookup_transition(&self, strings: &spacy_core::StringStore, name: &str) -> Result<Transition> {
        if name == "-" || name.is_empty() {
            return Ok(Transition {
                clas: usize::MAX,
                kind: MISSING,
                label: 0,
                is_subtok: false,
            });
        }
        let (kind, label) = resolve_named_move(name, &MOVE_NAMES, &|label_str| {
            Ok(strings.add(label_str))
        })?;
        self.table
            .iter()
            .copied()
            .find(|t| t.kind == kind && t.label == label)
            .ok_or_else(|| Error::UnknownTransition(name.to_string()))
    }

    /// Port of `BiluoPushDown.move_name`: OUT is always "O"; MISSING "M";
    /// everything else is MOVE_NAMES[move] + "-" + label string (an unlabelled
    /// UNIT renders as "U-").
    pub fn move_name(&self, strings: &spacy_core::StringStore, kind: u32, label: HashT) -> String {
        if kind == OUT {
            "O".to_string()
        } else if kind == MISSING {
            "M".to_string()
        } else {
            format!("{}-{}", MOVE_NAMES[kind as usize], strings.get(label).unwrap_or(""))
        }
    }

    /// The logical `Move` for a class index.
    pub fn move_of(&self, clas: usize) -> Move {
        let t = self.transition(clas);
        Move::new(t.kind, t.label)
    }

    /// Initial state over one doc.
    pub fn init_state(doc: &Doc) -> State {
        State::from_doc(doc)
    }

    /// States for a doc batch with accumulating offsets.
    pub fn init_batch(docs: &[&Doc]) -> Vec<State> {
        State::init_batch(docs)
    }

    /// Port of `Parser._ensure_labels_are_added` + `BiluoPushDown.add_action`:
    /// entity labels present on the docs are added for B/I/L/U (OUT rejects
    /// non-empty labels). Returns whether any class row was added, in which
    /// case the model must be resized (new rows start as unseen classes).
    pub fn ensure_labels_are_added(&mut self, docs: &[&Doc]) -> bool {
        let mut added = false;
        let mut labels: Vec<String> = Vec::new();
        for doc in docs {
            for e in doc.ents() {
                if e.label != 0 {
                    let s = doc.vocab.strings.get(e.label).unwrap_or("").to_string();
                    if !s.is_empty() && !labels.contains(&s) {
                        labels.push(s);
                    }
                }
            }
        }
        for label in labels {
            for action in [BEGIN, IN, LAST, UNIT, OUT] {
                if TransitionSystem::add_action(self, &|s| doc_intern(docs, s), action, &label) {
                    added = true;
                }
            }
        }
        added
    }
}

fn doc_intern<'a>(docs: &[&'a Doc], s: &str) -> HashT {
    // Intern through the first doc's vocab (all docs share a vocab in a
    // pipeline batch).
    if let Some(doc) = docs.first() {
        doc.vocab.strings.add(s)
    } else {
        0
    }
}

impl TransitionSystem for BiluMooreNer {
    fn transitions(&self) -> &[Transition] {
        &self.table
    }

    /// Per-move validity, exact port of `Missing` / `Begin` / `In` / `Last` /
    /// `Unit` / `Out.is_valid` (with preset-entity interaction).
    fn is_valid(&self, t: &Transition, st: &State) -> bool {
        let label = t.label;
        match t.kind {
            MISSING => false,
            BEGIN => {
                let b0 = st.tok(st.b(0));
                if st.entity_is_open() {
                    return false;
                }
                if st.buffer_length() < 2 {
                    // If we're the last token of the input, we can't B.
                    return false;
                }
                if label == 0 {
                    return false;
                }
                if b0.ent_iob == 1 {
                    // Ensure we don't clobber preset entities.
                    return false;
                }
                if b0.ent_iob == 3 {
                    // In a preset entity: require matching label and that the
                    // next token is marked I (else U is the right move).
                    if label != b0.ent_type {
                        return false;
                    }
                    if st.tok(st.b(1)).ent_iob != 1 {
                        return false;
                    }
                    return true;
                }
                if st.tok(st.b(1)).ent_iob == 3 {
                    // If the next word is B, we can't B now.
                    return false;
                }
                if st.tok(st.b(1)).sent_start == 1 {
                    // Don't allow entities to extend across sentence boundaries.
                    return false;
                }
                // Don't allow entities to start on whitespace.
                !b0.is_space
            }
            IN => {
                if !st.entity_is_open() {
                    return false;
                }
                if st.buffer_length() < 2 {
                    // If we're at the end, we can't I.
                    return false;
                }
                let ent = st.get_ent();
                let b0 = st.tok(st.b(0));
                if label == 0 {
                    return false;
                }
                if ent.label != label {
                    return false;
                }
                if b0.ent_iob == 3 {
                    return false;
                }
                if st.tok(st.b(1)).ent_iob == 3 {
                    // If we know the next word is B, we can't be I (must be L).
                    return false;
                }
                if b0.ent_iob == 1 {
                    if st.tok(st.b(1)).ent_iob == 0 || st.tok(st.b(1)).ent_iob == 2 {
                        // If next preset is missing or O, this can't be I.
                        return false;
                    }
                    if label != b0.ent_type {
                        return false;
                    }
                    return true;
                }
                if st.b(1) != -1 && st.tok(st.b(1)).sent_start == 1 {
                    return false;
                }
                true
            }
            LAST => {
                let b0 = st.tok(st.b(0));
                if label == 0 {
                    return false;
                }
                if !st.entity_is_open() {
                    return false;
                }
                if b0.ent_iob == 1 && st.tok(st.b(1)).ent_iob != 1 {
                    // Preset entity has I followed by not-I: it's an L.
                    return label == b0.ent_type;
                }
                if st.get_ent().label != label {
                    return false;
                }
                if st.tok(st.b(1)).ent_iob == 1 {
                    // If a preset entity has I next, we can't L here.
                    return false;
                }
                true
            }
            UNIT => {
                let b0 = st.tok(st.b(0));
                if label == 0 {
                    // Only allowed if it's a preset blocked annotation.
                    return b0.ent_type == 0 && b0.ent_iob == 3;
                }
                if st.entity_is_open() {
                    return false;
                }
                if st.tok(st.b(1)).ent_iob == 1 {
                    // If next token is In, we can't be Unit -- must be Begin.
                    return false;
                }
                if b0.ent_iob == 3 {
                    // Preset entity: require matching label; ignore whitespace.
                    return label == b0.ent_type;
                }
                !b0.is_space
            }
            OUT => {
                let b0 = st.tok(st.b(0));
                if st.entity_is_open() {
                    return false;
                }
                if b0.ent_iob == 3 {
                    return false;
                }
                if b0.ent_iob == 1 {
                    return false;
                }
                true
            }
            _ => false,
        }
    }

    /// Per-move state update, exact port (`open/close_ent` + advance).
    fn apply(&self, t: &Transition, st: &mut State) {
        match t.kind {
            MISSING => {}
            BEGIN => {
                st.open_ent(t.label);
                st.push();
                st.pop();
            }
            IN => {
                st.push();
                st.pop();
            }
            LAST => {
                st.close_ent();
                st.push();
                st.pop();
            }
            UNIT => {
                st.open_ent(t.label);
                st.close_ent();
                st.push();
                st.pop();
            }
            OUT => {
                st.push();
                st.pop();
            }
            _ => {}
        }
    }

    /// Port of `BiluoPushDown.set_annotations`: live ents become Doc
    /// entities (`Doc.set_ents(ents, default="unmodified")` — spans with an
    /// empty label are dropped; preset entities outside the new ones are
    /// kept). The merged span list is written through spacy-core's
    /// `set_ents`, which reproduces the final IOB state exactly: B/I inside
    /// spans (label hash on every token), O everywhere else. (Delta vs
    /// Python: "blocked" preset spans — ent_iob 3 with unset type, which
    /// spacy-core's `set_ents` input cannot express — become O.)
    fn set_annotations(&self, st: &State, doc: &mut Doc) -> Result<()> {
        let mut new_ents: Vec<(usize, usize, HashT)> = st
            .ents
            .iter()
            .filter(|e| e.start != -1 && e.end != -1 && e.label != 0)
            .map(|e| (e.start as usize, e.end as usize, e.label))
            .collect();
        if new_ents.len() > 1 {
            new_ents.sort_by_key(|e| e.0);
        }
        // Keep preset ents that don't overlap a new ent ("unmodified").
        let mut ents: Vec<(usize, usize, HashT)> = Vec::new();
        for preset in doc.ents() {
            let overlaps = new_ents
                .iter()
                .any(|e| e.0 < preset.end && preset.start < e.1);
            if !overlaps {
                ents.push((preset.start, preset.end, preset.label));
            }
        }
        ents.extend(new_ents);
        doc.set_ents(&ents);
        Ok(())
    }

    fn add_action(&mut self, interner: Interner, action: u32, label_name: &str) -> bool {
        Self::add_action_impl(&mut self.table, &mut self.labels, interner, action, label_name)
    }
}
