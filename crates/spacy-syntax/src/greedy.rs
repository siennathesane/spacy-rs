//! Greedy batch transition loop: port of `Parser._parseC` /
//! `Parser.c_transition_batch` (transition_parser.pyx) and
//! `arg_max_if_valid` (ml/parser_model.pyx), spaCy v3.8.21.

use crate::Result;
use crate::state::State;
use crate::transition::TransitionSystem;
use ndarray::Array2;

/// Port of `arg_max_if_valid`: argmax over moves that pass `is_valid`,
/// scanning in class order so ties resolve to the lowest index. Returns -1
/// when no move is valid (the caller then force-finalizes the state).
pub fn arg_max_if_valid(scores: &[f32], is_valid: &[i32]) -> isize {
    let n = scores.len().min(is_valid.len());
    let mut best = -1isize;
    for i in 0..n {
        if is_valid[i] >= 1 && (best == -1 || scores[i] > scores[best as usize]) {
            best = i as isize;
        }
    }
    best
}

/// Port of the greedy step loop (`_parseC`):
/// score all live states -> per state compute valid moves, argmax, apply ->
/// drop final states -> repeat until all states are final.
///
/// The states keep their batch structure (one `State` per doc, offsets into a
/// shared feature table), which is what a beam decoder will need later. The
/// scoring callback receives the live states and must return an
/// (n_live_states, n_classes) score matrix.
pub fn greedy_loop<S, F>(system: &S, mut states: Vec<State>, mut score: F) -> Result<Vec<State>>
where
    S: TransitionSystem,
    F: FnMut(&[&State]) -> Result<Array2<f32>>,
{
    loop {
        let live: Vec<usize> = (0..states.len())
            .filter(|&i| !states[i].is_final())
            .collect();
        if live.is_empty() {
            break;
        }
        let refs: Vec<&State> = live.iter().map(|&i| &states[i]).collect();
        let scores = score(&refs)?;
        for (row, &si) in live.iter().enumerate() {
            let is_valid = system.set_valid(&states[si]);
            let scores_row: Vec<f32> = scores.row(row).to_vec();
            let guess = arg_max_if_valid(&scores_row, &is_valid);
            if guess == -1 {
                // This shouldn't happen, but we don't want to infinite loop.
                states[si].force_final();
            } else {
                system.apply_clas(guess as usize, &mut states[si]);
            }
        }
    }
    Ok(states)
}

/// Apply externally-chosen class indices to each state (port of
/// `transition_states` with given moves) — used by replay-style tests.
pub fn apply_sequence<S: TransitionSystem>(
    system: &S,
    states: &mut [State],
    classes: &[usize],
) -> Result<()> {
    for (st, &clas) in states.iter_mut().zip(classes.iter()) {
        system.apply_clas(clas, st);
    }
    Ok(())
}
