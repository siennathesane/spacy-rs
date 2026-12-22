//! Beam decoding: port of thinc `extra/search.pyx` (`Beam`, thinc 10.0.0,
//! vendored at `.venv/lib/python3.12/site-packages/thinc/extra/search.pyx`)
//! plus spaCy's `_beam_utils.BeamBatch` and the `Parser.beam_parse` loop
//! (`spacy/pipeline/_parser_internals/_beam_utils.pyx` +
//! `spacy/pipeline/transition_parser.pyx`), spaCy v3.8.21.
//!
//! Exactness notes (all verified against the Cython sources):
//! * Beam candidate scores are **accumulated raw move scores** in `f32`
//!   (thinc `weight_t = float`). No softmax/log-prob conversion happens at
//!   prediction time; the only softmax is the `beam_density` cutoff filter
//!   in [`Beam::fill`], computed in `f64` over candidate totals (Python uses
//!   `cdef double` there).
//! * Candidates live in a C++ `priority_queue<pair<float, size_t>>` max-heap:
//!   pop order is score descending, ties by **larger** move id first
//!   (`pair` lexicographic `operator<`). Slot `i` of the next generation is
//!   the `i`-th popped candidate, so `states[0]` — the state
//!   `set_annotations` uses — is the top candidate of the last advance.
//! * Finished states are re-enqueued every round with the TACL '13
//!   path-average bump `score + score / t` (f32), where `t` is the number of
//!   completed advances; when such an entry pops, the stored score is
//!   **replaced** by the bumped value. The winning beam score therefore
//!   includes these bumps.
//! * The two generation buffers (`parents` / `states`) are swapped each
//!   advance and recycled exactly as the C code does: a finished parent is
//!   moved to the output slot by a struct swap (the recycled buffer is
//!   stamped `is_done = false` because the finished state's `t` field is
//!   always 0); a live parent is transitioned into the output slot with a
//!   full [`State`] clone + move, leaving the slot's stale `is_done` flag
//!   untouched (repaired by [`Beam::check_done`] only if false). This
//!   faithful recycling matters: a finished state that drops out of the beam
//!   leaves a stale `is_done = true` behind it, exactly as in thinc.
//! * There is **no state deduplication**: spaCy passes `hash_func = NULL`,
//!   so every candidate is kept.
//! * Per-move costs / `loss` bookkeeping (used only by `MaxViolation` at
//!   training time) is omitted: with `golds=None` all costs are zero, so
//!   `loss` stays 0.0 and never influences prediction.

use crate::state::State;
use crate::transition::TransitionSystem;
use crate::{Error, Result};
use ndarray::Array2;
use std::mem;

/// One beam-slot wrapper (`_State` in thinc `search.pxd`): the parse state
/// (`content`), its accumulated score, and the `is_done` flag with the C
/// buffer-recycling semantics. The dead `i` / `t` fields of `_State` are
/// omitted (assigned but never read; the `t` field is always 0, which is
/// what makes the recycled-buffer `is_done` stamp in [`Beam::advance`]
/// resolve to `false`).
#[derive(Debug, Clone)]
struct BeamSlot {
    state: State,
    score: f32,
    is_done: bool,
}

/// A queue entry (`Entry = pair[weight_t, size_t]` in search.pxd): candidate
/// total score + move id (`slot * nr_class + clas`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Entry {
    score: f32,
    id: usize,
}

impl Eq for Entry {}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// C++ `operator<` on `pair<float, size_t>`: lexicographic, with IEEE
/// comparisons (NaN therefore breaks strict weak ordering exactly as it
/// would in the C++ heap; model scores are finite in practice).
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        if self.score < other.score {
            return Ordering::Less;
        }
        if other.score < self.score {
            return Ordering::Greater;
        }
        self.id.cmp(&other.id)
    }
}

/// Port of thinc `Beam` (prediction path only: no costs, no gold).
#[derive(Debug, Clone)]
pub struct Beam {
    nr_class: usize,
    width: usize,
    size: usize,
    /// Number of completed advances (thinc `Beam.t`); drives the
    /// finished-state path-average bump.
    t: usize,
    min_density: f64,
    is_done: bool,
    /// Next-generation buffers (`self._parents` in thinc): the current
    /// states during `advance`, recycled destinations between advances.
    parents: Vec<BeamSlot>,
    /// Current beam states (`self._states` in thinc).
    states: Vec<BeamSlot>,
    histories: Vec<Vec<usize>>,
    parent_histories: Vec<Vec<usize>>,
    /// Pending per-slot move scores (`self.scores`), consumed by `advance`.
    scores: Vec<Vec<f32>>,
    /// Pending per-slot validity masks (`self.is_valid`).
    is_valid: Vec<Vec<i32>>,
}

impl Beam {
    /// `Beam(nr_class, width, min_density=density)`. The Cython version
    /// asserts non-zero class count and width; these are errors here.
    pub fn new(nr_class: usize, width: usize, min_density: f64) -> Result<Beam> {
        if nr_class == 0 {
            return Err(Error::BadBeam("Beam nr_class must be non-zero".into()));
        }
        if width == 0 {
            return Err(Error::BadBeam("Beam width must be non-zero".into()));
        }
        // Placeholder slots; `initialize` overwrites every slot of both
        // buffers before the beam is used (as `BeamBatch.__init__` does).
        let mk = || BeamSlot {
            state: State::new(0, crate::state::TokenPresets::default(), 0),
            score: 0.0,
            is_done: false,
        };
        Ok(Beam {
            nr_class,
            width,
            size: 1,
            t: 0,
            min_density,
            is_done: false,
            parents: (0..width).map(|_| mk()).collect(),
            states: (0..width).map(|_| mk()).collect(),
            histories: vec![Vec::new(); width],
            parent_histories: vec![Vec::new(); width],
            scores: vec![vec![0.0; nr_class]; width],
            is_valid: vec![vec![0; nr_class]; width],
        })
    }

    /// `beam.initialize(init_beam_state, ..., n, extra_args)`: every slot of
    /// both buffers receives a fresh state (spaCy's `_init_state` constructs
    /// a new `StateC` over the doc's tokens). `make` must produce the fresh
    /// initial state (length / presets / batch offset).
    ///
    /// Delta vs Python: `BeamBatch.__init__` afterwards sets `st.offset` on
    /// the `_states` slots only (the `_parents` slots keep offset 0 until the
    /// first advance clones the parents over them). Here both buffers get
    /// correct offsets up front — unobservable, because parents are never
    /// read before being overwritten by the first advance's clone.
    pub fn initialize(&mut self, make: &dyn Fn() -> State) {
        for slot in 0..self.width {
            let st = make();
            self.states[slot] = BeamSlot {
                state: st,
                score: 0.0,
                is_done: false,
            };
            self.parents[slot] = make_state_slot(make);
        }
        self.size = 1;
        self.t = 0;
        self.is_done = false;
    }

    /// `beam.check_done(check_final_state, NULL)`: flag states whose
    /// transition-system state is final (skipping already-flagged ones —
    /// the buffer-recycling repair point), then set the beam-level flag.
    pub fn check_done(&mut self) {
        for slot in 0..self.size {
            if !self.states[slot].is_done {
                self.states[slot].is_done = self.states[slot].state.is_final();
            }
        }
        self.is_done = (0..self.size).all(|i| self.states[i].is_done);
    }

    /// `BeamBatch._set_scores` for one beam: copy score rows + validity
    /// masks for the non-final slots, zero the rows of final slots. Returns
    /// the number of score rows consumed (`nr_state`); `row0` is the index
    /// of this beam's first unconsumed row in `scores`.
    ///
    /// Errors when a non-done beam has no non-final state (Python asserts
    /// `nr_state` there).
    fn set_scores(&mut self, system: &dyn TransitionSystem, scores: &Array2<f32>, row0: usize) -> Result<usize> {
        let nr_class = scores.ncols();
        if nr_class != self.nr_class {
            return Err(Error::ShapeMismatch {
                expected: vec![0, self.nr_class],
                got: vec![scores.nrows(), nr_class],
            });
        }
        let mut nr_state = 0usize;
        for slot in 0..self.size {
            if !self.states[slot].state.is_final() {
                let row = row0 + nr_state;
                if row >= scores.nrows() {
                    return Err(Error::ShapeMismatch {
                        expected: vec![row0 + self.count_unfinished(), nr_class],
                        got: vec![scores.nrows(), nr_class],
                    });
                }
                self.scores[slot].copy_from_slice(&scores.row(row).to_vec());
                self.is_valid[slot] = system.set_valid(&self.states[slot].state);
                nr_state += 1;
            } else {
                self.scores[slot].fill(0.0);
            }
        }
        if nr_state == 0 {
            return Err(Error::BadBeam(
                "beam not done but has no unfinished state to score".into(),
            ));
        }
        Ok(nr_state)
    }

    fn count_unfinished(&self) -> usize {
        (0..self.size)
            .filter(|&i| !self.states[i].state.is_final())
            .count()
    }

    /// `Beam._fill`: collect candidate entries, then either push them all
    /// (`min_density == 0`) or apply the density cutoff: softmax over
    /// candidate total scores in `f64`, keep entries with
    /// `prob >= (1/Z) * min_density`.
    fn fill(&self, queue: &mut std::collections::BinaryHeap<Entry>) {
        let mut entries: Vec<Entry> = Vec::new();
        for i in 0..self.size {
            let s = &self.states[i];
            let move_id = i * self.nr_class;
            if s.is_done {
                // Update score by path average, following TACL '13 paper.
                let first = if !self.histories[i].is_empty() {
                    s.score + s.score / self.t as f32
                } else {
                    s.score
                };
                entries.push(Entry {
                    score: first,
                    id: move_id,
                });
            } else {
                for j in 0..self.nr_class {
                    if self.is_valid[i][j] != 0 {
                        entries.push(Entry {
                            score: s.score + self.scores[i][j],
                            id: move_id + j,
                        });
                    }
                }
            }
        }
        if self.min_density == 0.0 {
            for e in entries {
                queue.push(e);
            }
        } else if !entries.is_empty() {
            // Softmax into probabilities (f64, as the Cython `cdef double`),
            // so we can prune.
            let mut max_ = entries[0].score as f64;
            for e in &entries {
                if (e.score as f64) > max_ {
                    max_ = e.score as f64;
                }
            }
            let mut z = 0.0f64;
            for e in &entries {
                z += (e.score as f64 - max_).exp();
            }
            let cutoff = (1.0 / z) * self.min_density;
            for e in entries {
                let prob = (e.score as f64 - max_).exp() / z;
                if prob >= cutoff {
                    queue.push(e);
                }
            }
        }
    }

    /// `Beam.advance(transition_state, NULL, moves.c)` — the transition is
    /// `dest.clone(src); moves[clas].do(dest, label)`, i.e. a full [`State`]
    /// clone followed by the system's move application (no hashing/dedup:
    /// spaCy passes `hash_func = NULL`).
    fn advance(&mut self, system: &dyn TransitionSystem) -> Result<()> {
        let mut queue = std::collections::BinaryHeap::new();
        self.fill(&mut queue);
        // For a beam of width k we only ever need 2k state objects: swap the
        // generation buffers, then extend parents with extensions.
        mem::swap(&mut self.parents, &mut self.states);
        mem::swap(&mut self.histories, &mut self.parent_histories);
        let mut i = 0usize;
        while i < self.width && !queue.is_empty() {
            let Entry { score, id } = queue.pop().unwrap();
            let p_i = id / self.nr_class;
            let clas = id % self.nr_class;
            if self.parents[p_i].is_done {
                // Terminal parent: move it to the output slot (struct swap in
                // the C code); the recycled buffer lands back in `parents`,
                // stamped is_done=false (the finished state's `t` field is
                // always 0). Its history carries over unchanged.
                let recycled = mem::replace(&mut self.states[i], self.parents[p_i].clone());
                self.parents[p_i] = recycled;
                self.parents[p_i].is_done = false;
                self.states[i].score = score;
                self.histories[i] = self.parent_histories[p_i].clone();
                i += 1;
            } else {
                // transition_state: dest.clone(src); moves[clas].do(dest)
                let parent_state = &self.parents[p_i].state;
                let dest = &mut self.states[i];
                dest.state.clone_from(parent_state);
                system.apply_clas(clas, &mut dest.state);
                dest.score = score;
                let mut hist = self.parent_histories[p_i].clone();
                hist.push(clas);
                self.histories[i] = hist;
                i += 1;
            }
        }
        self.size = i;
        if self.size < 1 {
            return Err(Error::BadBeam(
                "beam advance produced an empty beam (no candidates; \
                 non-final state with no valid move?)"
                    .into(),
            ));
        }
        // Zero the score/validity tables for the next round.
        for slot in 0..self.width {
            self.scores[slot].fill(0.0);
            self.is_valid[slot].fill(0);
        }
        self.t += 1;
        Ok(())
    }

    // -- accessors ---------------------------------------------------------

    /// `len(beam)`: number of live slots (`beam.size`).
    pub fn size(&self) -> usize {
        self.size
    }

    /// `beam.is_done`.
    pub fn is_done(&self) -> bool {
        self.is_done
    }

    /// `beam.at(i)`: the state in slot `i` (only `0..size` are live).
    pub fn state(&self, i: usize) -> &State {
        &self.states[i].state
    }

    /// `beam.scores[i]` (the property): accumulated score of slot `i`.
    pub fn slot_score(&self, i: usize) -> f32 {
        self.states[i].score
    }

    /// `beam.histories[i]`: the move classes taken to reach slot `i`.
    pub fn history(&self, i: usize) -> &[usize] {
        &self.histories[i]
    }

    /// Whether slot `i` is flagged done (`_states[i].is_done`).
    pub fn slot_is_done(&self, i: usize) -> bool {
        self.states[i].is_done
    }

    /// `beam.score`: the top slot's accumulated score — the winning beam
    /// score reported after the final advance.
    pub fn score(&self) -> f32 {
        self.states[0].score
    }

    /// `beam.at(0)`: the best state (top candidate of the last advance).
    pub fn best_state(&self) -> &State {
        self.state(0)
    }
}

fn make_state_slot(make: &dyn Fn() -> State) -> BeamSlot {
    BeamSlot {
        state: make(),
        score: 0.0,
        is_done: false,
    }
}

/// Port of `_beam_utils.BeamBatch` + `Parser.beam_parse` for one batch of
/// initial states (one per doc, in doc order): build a [`Beam`] per state,
/// then loop `while not batch.is_done: score unfinished states; advance`.
///
/// The `score` callback receives the unfinished states flattened in beam
/// order (beam 0's unfinished slots first, in slot order, ...) and must
/// return one score row per state — exactly the row order
/// `get_unfinished_states` / `_set_scores` produce and consume.
pub fn beam_parse_states<F>(
    system: &dyn TransitionSystem,
    init_states: Vec<State>,
    score: F,
    width: usize,
    density: f64,
) -> Result<Vec<Beam>>
where
    F: FnMut(&[&State]) -> Result<Array2<f32>>,
{
    beam_loop_with_observer(system, init_states, score, width, density, |_, _| Ok(()))
}

/// [`beam_parse_states`] with a per-round observer, called after each
/// advance + `check_done` with `(beams, round_index)` — the seam the
/// differential tests use to compare the beam structure against Python
/// dumps (`BeamBatch.advance` + `check_done` round boundaries).
pub fn beam_loop_with_observer<F, O>(
    system: &dyn TransitionSystem,
    init_states: Vec<State>,
    mut score: F,
    width: usize,
    density: f64,
    mut observe: O,
) -> Result<Vec<Beam>>
where
    F: FnMut(&[&State]) -> Result<Array2<f32>>,
    O: FnMut(&[Beam], usize) -> Result<()>,
{
    let nr_class = system.n_moves();
    let mut beams: Vec<Beam> = Vec::with_capacity(init_states.len());
    for init in &init_states {
        let mut beam = Beam::new(nr_class, width, density)?;
        let length = init.length;
        let presets = init.presets.clone();
        let offset = init.offset;
        let make = || State::new(length, presets.clone(), offset);
        beam.initialize(&make);
        beam.check_done();
        beams.push(beam);
    }
    let mut round = 0usize;
    while beams.iter().any(|b| !b.is_done()) {
        // get_unfinished_states: flat, in (beam, slot) order, skipping final
        // states. Slots flagged done (see the buffer-recycling notes) are
        // still scored if their state is not final — Python does the same.
        let mut refs: Vec<&State> = Vec::new();
        for beam in &beams {
            for slot in 0..beam.size() {
                if !beam.state(slot).is_final() {
                    refs.push(beam.state(slot));
                }
            }
        }
        if refs.is_empty() {
            break;
        }
        let scores = score(&refs)?;
        let mut row0 = 0usize;
        for beam in beams.iter_mut() {
            if !beam.is_done() {
                let n = beam.set_scores(system, &scores, row0)?;
                beam.advance(system)?;
                beam.check_done();
                row0 += n;
            }
        }
        observe(&beams, round)?;
        round += 1;
    }
    Ok(beams)
}
