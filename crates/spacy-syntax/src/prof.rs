//! SPACY_PARSER_PROFILE=1: atomic nanosecond accumulators for the greedy
//! transition loop phases. Summaries print when `greedy_loop` finishes a
//! document. Zero overhead when the env var is unset (loads are branch-only).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub static ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static STATES_SEEN: AtomicU64 = AtomicU64::new(0);
pub static T_SCORE: AtomicU64 = AtomicU64::new(0);
pub static T_VALID: AtomicU64 = AtomicU64::new(0);
pub static T_APPLY: AtomicU64 = AtomicU64::new(0);
pub static T_CONTEXT: AtomicU64 = AtomicU64::new(0);
pub static T_CACHED: AtomicU64 = AtomicU64::new(0);
static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn init() {
    ENABLED.store(std::env::var("SPACY_PARSER_PROFILE").is_ok(), Ordering::Relaxed);
}

#[inline]
pub fn add(cell: &AtomicU64, started: std::time::Instant) {
    if enabled() {
        cell.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[inline]
pub fn bump(cell: &AtomicU64, n: u64) {
    if enabled() {
        cell.fetch_add(n, Ordering::Relaxed);
    }
}

#[must_use]
pub struct Guard<'a> {
    cell: &'a AtomicU64,
    start: std::time::Instant,
}

impl<'a> Guard<'a> {
    pub fn new(cell: &'a AtomicU64) -> Option<Self> {
        if enabled() {
            Some(Guard { cell, start: std::time::Instant::now() })
        } else {
            None
        }
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.cell
            .fetch_add(self.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

pub fn print_summary(docs: usize) {
    if !enabled() {
        return;
    }
    let ns = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e9;
    eprintln!(
        "[parser-profile] docs={docs} rounds={} states_seen={} \
         score={:.3}s (context={:.3}s cached={:.3}s) valid={:.3}s apply={:.3}s",
        ROUNDS.load(Ordering::Relaxed),
        STATES_SEEN.load(Ordering::Relaxed),
        ns(&T_SCORE),
        ns(&T_CONTEXT),
        ns(&T_CACHED),
        ns(&T_VALID),
        ns(&T_APPLY),
    );
}
