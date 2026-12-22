//! preshed `MapStruct` replica (open addressing, linear probing) with the
//! exact cell layout of `.venv/.../preshed/maps.pyx` (preshed 3.0.10), so the
//! PhraseMatcher trie reproduces Python's `map_iter` order — match order at
//! multi-label terminal nodes depends on it.
//!
//! Ported mechanics (maps.pyx):
//! - `EMPTY_KEY = 0` and `DELETED_KEY = 1` are special keys stored outside
//!   the cell array (`is_empty_key_set` / `is_del_key_set` slots);
//! - `map_set`: probe from `key & (length - 1)`; insertion into a deleted
//!   cell while the key also exists later moves the key and marks the old
//!   cell deleted (`moved_from`); resize when `(filled + 1) * 5 >= length * 3`
//!   to `length * 2`, or a same-size rehash when live keys < 30%;
//! - `map_clear`: mark deleted, then `_clear_deleted_run` empties deleted
//!   cells directly before an empty one (backwards), decrementing `filled`;
//! - `map_iter`: walks cells 0..length in slot order (skipping
//!   empty/deleted), then yields the empty-key and deleted-key specials.

#[derive(Debug, Clone)]
pub struct PreshMap<V> {
    cells: Vec<Cell<V>>,
    filled: usize,
    empty_value: Option<V>,
    del_value: Option<V>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Cell<V> {
    key: u64,
    value: Option<V>,
}

const EMPTY_KEY: u64 = 0;
const DELETED_KEY: u64 = 1;

impl<V: Clone> PreshMap<V> {
    /// `map_init(mem, map, 8)` — every map in the PhraseMatcher starts at 8.
    pub fn new() -> Self {
        PreshMap {
            cells: Vec::new(),
            filled: 0,
            empty_value: None,
            del_value: None,
        }
    }

    /// `map_init` with an explicit initial length (power of two).
    pub fn with_length(length: usize) -> Self {
        let mut m = Self::new();
        if length > 0 {
            m.cells = vec![Cell { key: EMPTY_KEY, value: None }; length];
        }
        m
    }

    fn length(&self) -> usize {
        // An empty table behaves like length 0 (no cells): all lookups miss.
        self.cells.len()
    }

    /// `map_set`. Values overwrite; `None` is allowed (PhraseMatcher stores
    /// NULL terminal values).
    pub fn set(&mut self, key: u64, value: Option<V>) {
        if key == EMPTY_KEY {
            self.empty_value = value;
            return;
        }
        if key == DELETED_KEY {
            self.del_value = value;
            return;
        }
        if self.cells.is_empty() {
            // mirror map_init default of 8 used by every PhraseMatcher node
            self.cells = vec![Cell { key: EMPTY_KEY, value: None }; 8];
        }
        let mut moved_from = self.length();
        let idx = self.find_cell_for_insertion(key, &mut moved_from);
        if self.cells[idx].key == EMPTY_KEY {
            self.filled += 1;
        }
        self.cells[idx].key = key;
        self.cells[idx].value = value;
        if moved_from != self.length() {
            self.clear_deleted_run(moved_from);
        }
        if (self.filled + 1) * 5 >= self.length() * 3 {
            self.resize();
        }
    }

    /// `map_get`: returns the value slot; `None` value distinguishes "found
    /// with NULL value" from "missing" via `contains`.
    pub fn get(&self, key: u64) -> Option<&V> {
        if key == EMPTY_KEY {
            return self.empty_value.as_ref();
        }
        if key == DELETED_KEY {
            return self.del_value.as_ref();
        }
        if self.cells.is_empty() {
            return None;
        }
        let idx = self.find_cell(key);
        match &self.cells[idx] {
            Cell { key: k, value } if *k == key => value.as_ref(),
            _ => None,
        }
    }

    pub fn contains(&self, key: u64) -> bool {
        if key == EMPTY_KEY {
            return self.empty_value.is_some();
        }
        if key == DELETED_KEY {
            return self.del_value.is_some();
        }
        if self.cells.is_empty() {
            return false;
        }
        let idx = self.find_cell(key);
        self.cells[idx].key == key
    }

    pub fn is_set(&self, key: u64) -> bool {
        self.contains(key)
    }

    /// `map_clear` — mark the key's cell deleted (or unset a special).
    pub fn clear(&mut self, key: u64) {
        if key == EMPTY_KEY {
            self.empty_value = None;
            return;
        }
        if key == DELETED_KEY {
            self.del_value = None;
            return;
        }
        if self.cells.is_empty() {
            return;
        }
        let idx = self.find_cell(key);
        if self.cells[idx].key != key {
            return;
        }
        self.cells[idx].key = DELETED_KEY;
        self.cells[idx].value = None;
        self.clear_deleted_run(idx);
    }

    /// `_clear_deleted_run`: a deleted cell directly before an empty one is
    /// on no probe path — turn it (and any deleted run before it) empty,
    /// decrementing `filled`.
    fn clear_deleted_run(&mut self, mut i: usize) {
        let mask = self.length() - 1;
        if self.cells[(i + 1) & mask].key != EMPTY_KEY {
            return;
        }
        while self.cells[i].key == DELETED_KEY {
            self.cells[i].key = EMPTY_KEY;
            self.cells[i].value = None;
            self.filled -= 1;
            i = (i + self.length() - 1) & mask; // (i - 1) & mask
        }
    }

    /// `_find_cell`: probe from `key & (length - 1)` until an empty cell or
    /// the key itself.
    fn find_cell(&self, key: u64) -> usize {
        let mask = self.length() - 1;
        let mut i = (key & mask as u64) as usize;
        while self.cells[i].key != EMPTY_KEY && self.cells[i].key != key {
            i = (i + 1) & mask;
        }
        i
    }

    /// `_find_cell_for_insertion`, tracking `moved_from` for the deleted-cell
    /// move case.
    fn find_cell_for_insertion(&self, key: u64, moved_from: &mut usize) -> usize {
        let mask = self.length() - 1;
        let mut deleted: Option<usize> = None;
        let mut i = (key & mask as u64) as usize;
        while self.cells[i].key != EMPTY_KEY && self.cells[i].key != key {
            if self.cells[i].key == DELETED_KEY {
                deleted = Some(i);
            }
            i = (i + 1) & mask;
        }
        if let Some(d) = deleted {
            if self.cells[i].key == key {
                // key exists later; the later cell becomes deleted, we return
                // the earlier deleted cell. Caller clears the deleted run at
                // moved_from once the key is in place.
                *moved_from = i;
            }
            return d;
        }
        i
    }

    /// `_resize`: double, or rehash at the same size when live keys fill
    /// under 30% (dropping deleted cells). Old cells are re-inserted in slot
    /// order — this is what makes iteration order deterministic.
    fn resize(&mut self) {
        let live = self
            .cells
            .iter()
            .filter(|c| c.key != EMPTY_KEY && c.key != DELETED_KEY)
            .count();
        let old_cells = std::mem::take(&mut self.cells);
        let old_size = old_cells.len();
        let new_size = if live * 10 < old_size * 3 { old_size } else { old_size * 2 };
        self.cells = vec![Cell { key: EMPTY_KEY, value: None }; new_size];
        self.filled = 0;
        for cell in old_cells.iter() {
            if cell.key != EMPTY_KEY && cell.key != DELETED_KEY {
                self.set(cell.key, cell.value.clone());
            }
        }
    }

    /// `map_iter` order: cells in slot order (live keys only), then the
    /// empty-key special, then the deleted-key special.
    pub fn iter(&self) -> impl Iterator<Item = (u64, Option<&V>)> + '_ {
        let cells = self.cells.iter().filter_map(|c| {
            if c.key != EMPTY_KEY && c.key != DELETED_KEY {
                Some((c.key, c.value.as_ref()))
            } else {
                None
            }
        });
        let empty = self.empty_value.as_ref().map(|v| (EMPTY_KEY, Some(v)));
        let del = self.del_value.as_ref().map(|v| (DELETED_KEY, Some(v)));
        cells.chain(empty).chain(del)
    }

    pub fn len(&self) -> usize {
        // mirrors PreshMap.__len__: filled + specials
        self.filled + usize::from(self.empty_value.is_some()) + usize::from(self.del_value.is_some())
    }

    /// `MapStruct.filled` (cells occupied incl. deleted; excludes specials).
    pub fn filled(&self) -> usize {
        self.filled
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replays the probe1.py ground truth: labels added in order alpha, zeta,
    /// mid at one terminal node must iterate as mid, alpha, zeta (cell order).
    #[test]
    fn terminal_iteration_order_matches_python() {
        let mut terminal: PreshMap<()> = PreshMap::new();
        let alpha = spacy_strings::get_string_id("alpha");
        let zeta = spacy_strings::get_string_id("zeta");
        let mid = spacy_strings::get_string_id("mid");
        terminal.set(alpha, None);
        terminal.set(zeta, None);
        terminal.set(mid, None);
        let order: Vec<u64> = terminal.iter().map(|(k, _)| k).collect();
        assert_eq!(order, [mid, alpha, zeta]);
    }

    #[test]
    fn reverse_insertion_order() {
        let mut terminal: PreshMap<()> = PreshMap::new();
        let alpha = spacy_strings::get_string_id("alpha");
        let zeta = spacy_strings::get_string_id("zeta");
        terminal.set(zeta, None);
        terminal.set(alpha, None);
        let order: Vec<u64> = terminal.iter().map(|(k, _)| k).collect();
        assert_eq!(order, [alpha, zeta]);
    }

    #[test]
    fn set_get_clear_resize() {
        let mut m: PreshMap<u32> = PreshMap::new();
        // 60+ inserts force resizes (8 → 16 → 32 → 64)
        for i in 0..200u64 {
            let k = i.wrapping_mul(0x9E3779B97F4A7C15);
            m.set(k, Some((i as u32) + 1));
        }
        for i in 0..200u64 {
            let k = i.wrapping_mul(0x9E3779B97F4A7C15);
            assert_eq!(m.get(k), Some(&((i as u32) + 1)));
            assert!(m.contains(k));
        }
        assert_eq!(m.len(), 200);
        m.clear(0x9E3779B97F4A7C15);
        assert!(!m.contains(0x9E3779B97F4A7C15));
        // special keys
        m.set(0, Some(7));
        m.set(1, Some(8));
        assert_eq!(m.get(0), Some(&7));
        assert_eq!(m.get(1), Some(&8));
        // specials iterate last
        let keys: Vec<u64> = m.iter().map(|(k, _)| k).collect();
        assert_eq!(*keys.last().unwrap(), 1);
        assert_eq!(keys[keys.len() - 2], 0);
    }
}
