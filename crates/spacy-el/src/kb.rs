//! Port of `spacy/kb/kb_in_memory.pyx` (InMemoryLookupKB): entities with a
//! dense vector + corpus freq, aliases with candidate entity indices +
//! prior probabilities, and the exact `to_disk`/`from_disk` binary format
//! (`Writer`/`Reader` classes; format spec in the crate docs).
//!
//! Internal layout mirrors the Cython state so the file format round-trips
//! byte-exactly, including its quirks:
//! - `entries`/`aliases` carry a slot-0 dummy (created in `__init__` via
//!   `_create_empty_vectors`: dummy entity hash = hash of "" = 0, freq 0,
//!   vector_index 0; dummy alias = entry_indices [0], probs [0.0]). The
//!   PreshMap indexes cannot store 0, hence the 1-based indexing.
//! - `from_disk` (`read_contents`) REPLACES `entries`/`aliases` with fresh
//!   vectors of `nr + 1` default slots (slot 0 = zeroed struct / empty alias
//!   — NOT the `__init__` dummy) and allocates `nr_entities + 1` vector rows
//!   where the extra row stays EMPTY (`float_matrix(nr + 1)` is
//!   default-constructed `vector<float>` rows). `write_contents` iterates
//!   every row, so the empty row contributes zero bytes — this is why a
//!   from_disk -> to_disk round-trip is byte-identical to the original file
//!   (verified against Python; see tests).
//! - `get_alias_candidates` filters `entry_index != 0` (dummy-alias guard).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::Vocab;
use spacy_strings::HashT;

use crate::{Error, Result};

/// One KB entity record (`KBEntryC`).
#[derive(Debug, Clone, PartialEq)]
struct KbEntry {
    entity_hash: HashT,
    freq: f32,
    vector_index: i32,
    feats_row: i32, // features table unimplemented in spaCy too; -1 on add
}

impl Default for KbEntry {
    fn default() -> Self {
        // the zeroed KBEntryC the Cython vectors are default-filled with
        KbEntry {
            entity_hash: 0,
            freq: 0.0,
            vector_index: 0,
            feats_row: 0,
        }
    }
}

/// One KB alias record (`AliasC`): candidate entry indices + prior probs.
#[derive(Debug, Clone, PartialEq)]
struct KbAlias {
    alias_hash: HashT,
    entry_indices: Vec<i64>,
    probs: Vec<f32>,
}

impl Default for KbAlias {
    fn default() -> Self {
        // the default AliasC (EMPTY candidate lists — NOT the __init__ dummy)
        KbAlias {
            alias_hash: 0,
            entry_indices: Vec::new(),
            probs: Vec::new(),
        }
    }
}

/// Port of `InMemoryLookupKB` (inference parts).
pub struct KnowledgeBase {
    pub vocab: Arc<Vocab>,
    pub entity_vector_length: usize,
    /// 1-based: slot 0 is a dummy (`_entries`).
    entries: Vec<KbEntry>,
    /// entity hash -> 1-based index into `entries` (`_entry_index`).
    entry_index: HashMap<HashT, usize>,
    /// 1-based: slot 0 is a dummy (`_aliases_table`).
    aliases: Vec<KbAlias>,
    /// alias hash -> 1-based index into `aliases` (`_alias_index`).
    alias_index: HashMap<HashT, usize>,
    /// Dense vectors, one row per entity in insertion order
    /// (`_vectors_table`).
    vectors_table: Vec<Vec<f32>>,
}

impl KnowledgeBase {
    /// `InMemoryLookupKB.__init__`: push the dummy entry + dummy alias
    /// (`_create_empty_vectors(dummy_hash=hash(""))` — the hash of the empty
    /// string is 0), leave the vectors table empty.
    pub fn new(vocab: Arc<Vocab>, entity_vector_length: usize) -> KnowledgeBase {
        KnowledgeBase {
            vocab,
            entity_vector_length,
            entries: vec![KbEntry {
                entity_hash: 0, // vocab.strings[""]
                freq: 0.0,
                vector_index: 0,
                feats_row: 0,
            }],
            entry_index: HashMap::new(),
            aliases: vec![KbAlias {
                alias_hash: 0,
                entry_indices: vec![0],
                probs: vec![0.0],
            }],
            alias_index: HashMap::new(),
            vectors_table: Vec::new(),
        }
    }

    /// `is_empty` / `__len__`: true when no entities are stored.
    pub fn is_empty(&self) -> bool {
        self.get_size_entities() == 0
    }

    /// `get_size_entities`: number of real entities (dummy excluded — the
    /// Cython len() is over `_entry_index`).
    pub fn get_size_entities(&self) -> usize {
        self.entry_index.len()
    }

    /// `get_size_aliases` (over `_alias_index`, dummy excluded).
    pub fn get_size_aliases(&self) -> usize {
        self.alias_index.len()
    }

    /// `get_entity_strings` (sorted; the Cython iterates the PreshMap, i.e.
    /// hash-table order — compare as sets, same caveat as the module docs).
    pub fn get_entity_strings(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .entry_index
            .keys()
            .filter_map(|&h| self.vocab.strings.get(h).map(|s| s.to_string()))
            .collect();
        out.sort();
        out
    }

    /// `get_alias_strings` (sorted; see `get_entity_strings`).
    pub fn get_alias_strings(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .alias_index
            .keys()
            .filter_map(|&h| self.vocab.strings.get(h).map(|s| s.to_string()))
            .collect();
        out.sort();
        out
    }

    /// `add_entity` (kb_in_memory.pyx:73): store (hash, freq, vector);
    /// duplicate ids are silently skipped (Python warns W018 and returns);
    /// wrong vector length is E141.
    pub fn add_entity(&mut self, entity: &str, freq: f32, entity_vector: &[f32]) -> Result<()> {
        let entity_hash = self.vocab.strings.add(entity);
        if self.entry_index.contains_key(&entity_hash) {
            return Ok(()); // W018 path: skip
        }
        if entity_vector.len() != self.entity_vector_length {
            return Err(Error::BadKb(format!(
                "E141: found a vector length of {}, required {} (entity '{entity}')",
                entity_vector.len(),
                self.entity_vector_length
            )));
        }
        let vector_index = self.vectors_table.len() as i32; // c_add_vector
        self.vectors_table.push(entity_vector.to_vec());
        let new_index = self.entries.len(); // c_add_entity (append)
        self.entries.push(KbEntry {
            entity_hash,
            freq,
            vector_index,
            feats_row: -1,
        });
        self.entry_index.insert(entity_hash, new_index);
        Ok(())
    }

    /// `add_alias` (kb_in_memory.pyx:154): map an alias to candidate entities
    /// + prior probs. Errors mirror Python: empty alias E890, entities/probs
    /// length mismatch E132, prob sum > 1.00001 E133, unknown entity E134;
    /// duplicate aliases are silently skipped (W017).
    pub fn add_alias(
        &mut self,
        alias: &str,
        entities: &[&str],
        probabilities: &[f32],
    ) -> Result<()> {
        if alias.is_empty() {
            return Err(Error::BadKb("E890: alias is empty".into()));
        }
        if entities.len() != probabilities.len() {
            return Err(Error::BadKb(format!(
                "E132: alias '{alias}': {} entities != {} probabilities",
                entities.len(),
                probabilities.len()
            )));
        }
        let prob_sum: f32 = probabilities.iter().sum();
        if prob_sum > 1.00001 {
            return Err(Error::BadKb(format!(
                "E133: alias '{alias}': sum of prior probs is {prob_sum} (max 1)"
            )));
        }
        let alias_hash = self.vocab.strings.add(alias);
        if self.alias_index.contains_key(&alias_hash) {
            return Ok(()); // W017 path: skip
        }
        let mut entry_indices = Vec::with_capacity(entities.len());
        for entity in entities {
            let entity_hash = self.vocab.strings.add(entity);
            let entry_index = *self.entry_index.get(&entity_hash).ok_or_else(|| {
                Error::BadKb(format!(
                    "E134: entity '{entity}' not found in knowledge base"
                ))
            })?;
            entry_indices.push(entry_index as i64);
        }
        let new_index = self.aliases.len(); // c_add_aliases (append)
        self.aliases.push(KbAlias {
            alias_hash,
            entry_indices,
            probs: probabilities.to_vec(),
        });
        self.alias_index.insert(alias_hash, new_index);
        Ok(())
    }

    /// `contains_entity`.
    pub fn contains_entity(&self, entity: &str) -> bool {
        let entity_hash = self.vocab.strings.add(entity);
        self.entry_index.contains_key(&entity_hash)
    }

    /// `contains_alias`.
    pub fn contains_alias(&self, alias: &str) -> bool {
        let alias_hash = self.vocab.strings.add(alias);
        self.alias_index.contains_key(&alias_hash)
    }

    /// `get_alias_candidates`: candidates for an alias in STORED order
    /// (entry_indices/probs zip), dummy entries filtered. Unknown alias →
    /// empty list.
    pub fn get_alias_candidates(&self, alias: &str) -> Vec<crate::Candidate> {
        let alias_hash = self.vocab.strings.add(alias);
        let Some(&alias_index) = self.alias_index.get(&alias_hash) else {
            return Vec::new();
        };
        let alias_entry = &self.aliases[alias_index];
        alias_entry
            .entry_indices
            .iter()
            .copied()
            .zip(alias_entry.probs.iter().copied())
            .filter(|&(entry_index, _)| entry_index != 0)
            .map(|(entry_index, prior_prob)| {
                let entry = &self.entries[entry_index as usize];
                crate::Candidate {
                    entity_hash: entry.entity_hash,
                    entity_string: self
                        .vocab
                        .strings
                        .get(entry.entity_hash)
                        .unwrap_or_default()
                        .to_string(),
                    entity_freq: entry.freq,
                    entity_vector: self.vectors_table[entry.vector_index as usize].clone(),
                    alias_hash,
                    alias_string: alias.to_string(),
                    prior_prob,
                }
            })
            .collect()
    }

    /// `get_vector`: the entity's dense vector; unknown entities get a
    /// zero vector of `entity_vector_length`.
    pub fn get_vector(&self, entity: &str) -> Vec<f32> {
        let entity_hash = self.vocab.strings.add(entity);
        let Some(&entry_index) = self.entry_index.get(&entity_hash) else {
            return vec![0.0; self.entity_vector_length];
        };
        let vector_index = self.entries[entry_index].vector_index;
        self.vectors_table[vector_index as usize].clone()
    }

    /// `get_prior_prob`: prior probability of (entity, alias), 0.0 when the
    /// pair (or either side) is unknown.
    pub fn get_prior_prob(&self, entity: &str, alias: &str) -> f32 {
        let alias_hash = self.vocab.strings.add(alias);
        let entity_hash = self.vocab.strings.add(entity);
        let (Some(&alias_index), Some(_entry_index)) = (
            self.alias_index.get(&alias_hash),
            self.entry_index.get(&entity_hash),
        ) else {
            return 0.0;
        };
        let alias_entry = &self.aliases[alias_index];
        for (&ei, &prob) in alias_entry.entry_indices.iter().zip(&alias_entry.probs) {
            if self.entries[ei as usize].entity_hash == entity_hash {
                return prob;
            }
        }
        0.0
    }

    // ------------------------------------------------------------------
    // Disk IO: write_contents / read_contents (the exact binary format)
    // ------------------------------------------------------------------

    /// `to_disk`: create `path/` and write `contents` (binary, format in the
    /// crate docs) + `strings.json` (the vocab string store).
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::create_dir_all(path)?;
        std::fs::write(path.join("contents"), self.write_contents())?;
        std::fs::write(
            path.join("strings.json"),
            self.vocab.strings.to_strings_json(),
        )?;
        Ok(())
    }

    /// `write_contents` (kb_in_memory.pyx:446): header, ALL vector-table
    /// rows (an empty extra row writes zero bytes — the from_disk round-trip
    /// stays byte-identical), entry records 1..=nr, alias length, alias
    /// records 1..=nr_aliases (slot-0 dummies never written).
    pub fn write_contents(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        // header: (int64 nr_entries, int64 entity_vector_length)
        out.extend_from_slice(&(self.get_size_entities() as i64).to_le_bytes());
        out.extend_from_slice(&(self.entity_vector_length as i64).to_le_bytes());
        // entity vectors in table order (row by row)
        for row in &self.vectors_table {
            for element in row {
                out.extend_from_slice(&element.to_le_bytes());
            }
        }
        // entry records in index order starting at 1 (feats_row is NOT
        // written — features table unimplemented)
        for index in 1..self.entries.len() {
            let entry = &self.entries[index];
            out.extend_from_slice(&entry.entity_hash.to_le_bytes()); // hash_t = u64
            out.extend_from_slice(&entry.freq.to_le_bytes()); // f32
            out.extend_from_slice(&entry.vector_index.to_le_bytes()); // i32
        }
        // alias length
        out.extend_from_slice(&(self.get_size_aliases() as i64).to_le_bytes());
        // alias records in index order starting at 1
        for index in 1..self.aliases.len() {
            let alias = &self.aliases[index];
            out.extend_from_slice(&alias.alias_hash.to_le_bytes()); // hash_t = u64
            out.extend_from_slice(&(alias.entry_indices.len() as i64).to_le_bytes());
            for (&entry_index, &prob) in alias.entry_indices.iter().zip(&alias.probs) {
                out.extend_from_slice(&entry_index.to_le_bytes()); // i64
                out.extend_from_slice(&prob.to_le_bytes()); // f32
            }
        }
        out
    }

    /// `from_disk(path)`: read `contents` + `strings.json` into the (shared)
    /// vocab string store, then rebuild the tables.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let data = std::fs::read(path.join("contents"))?;
        let strings = std::fs::read(path.join("strings.json"))?;
        let store = spacy_strings::StringStore::from_strings_json(&strings)?;
        for (_, s) in store.iter() {
            self.vocab.strings.add(s);
        }
        self.read_contents(&data)
    }

    /// `read_contents` (kb_in_memory.pyx:492): header + tables replaced with
    /// nr+1 default slots, vectors table gets nr+1 rows with the extra row
    /// left EMPTY.
    pub fn read_contents(&mut self, data: &[u8]) -> Result<()> {
        let mut pos = 0usize;

        macro_rules! read_i64 {
            () => {{
                let slice = data
                    .get(pos..pos + 8)
                    .ok_or_else(|| Error::BadKb("E145: truncated KB contents".into()))?;
                pos += 8;
                i64::from_le_bytes(slice.try_into().unwrap())
            }};
        }
        macro_rules! read_f32 {
            () => {{
                let slice = data
                    .get(pos..pos + 4)
                    .ok_or_else(|| Error::BadKb("E145: truncated KB contents".into()))?;
                pos += 4;
                f32::from_le_bytes(slice.try_into().unwrap())
            }};
        }
        macro_rules! read_i32 {
            () => {{
                let slice = data
                    .get(pos..pos + 4)
                    .ok_or_else(|| Error::BadKb("E145: truncated KB contents".into()))?;
                pos += 4;
                i32::from_le_bytes(slice.try_into().unwrap())
            }};
        }

        // STEP 0: header + initialize tables
        let nr_entities_i = read_i64!();
        if nr_entities_i < 0 {
            return Err(Error::BadKb(format!(
                "negative entity count in KB header: {nr_entities_i}"
            )));
        }
        let evl_i = read_i64!();
        if evl_i < 0 {
            return Err(Error::BadKb(format!(
                "negative vector length in KB header: {evl_i}"
            )));
        }
        let nr_entities = nr_entities_i as usize;
        self.entity_vector_length = evl_i as usize;
        self.entries = vec![KbEntry::default(); nr_entities + 1]; // _initialize_entities
        self.entry_index = HashMap::with_capacity(nr_entities + 1);
        // _initialize_vectors: nr_entities + 1 rows; the extra row stays EMPTY
        self.vectors_table = vec![Vec::new(); nr_entities + 1];

        // STEP 1: entity vectors (rows 0..nr-1)
        for i in 0..nr_entities {
            let mut row = vec![0.0f32; self.entity_vector_length];
            for element in row.iter_mut() {
                *element = read_f32!();
            }
            self.vectors_table[i] = row;
        }

        // STEP 2: entities (records 1..=nr_entities)
        for i in 1..=nr_entities {
            let entity_hash = read_i64!() as u64; // hash_t, 8 raw bytes
            let freq = read_f32!();
            let vector_index = read_i32!();
            let entry = KbEntry {
                entity_hash,
                freq,
                vector_index,
                feats_row: -1,
            };
            self.entries[i] = entry;
            self.entry_index.insert(entity_hash, i);
        }
        if self.entry_index.len() != nr_entities {
            return Err(Error::BadKb("entity count mismatch after read".into()));
        }

        // STEP 3: aliases (records 1..=nr_aliases)
        let nr_aliases_i = read_i64!();
        if nr_aliases_i < 0 {
            return Err(Error::BadKb(format!(
                "negative alias count in KB header: {nr_aliases_i}"
            )));
        }
        let nr_aliases = nr_aliases_i as usize;
        self.aliases = vec![KbAlias::default(); nr_aliases + 1]; // _initialize_aliases
        self.alias_index = HashMap::with_capacity(nr_aliases + 1);
        for i in 1..=nr_aliases {
            let alias_hash = read_i64!() as u64;
            let candidate_length = read_i64!();
            if candidate_length < 0 {
                return Err(Error::BadKb(format!(
                    "negative candidate length for alias slot {i}"
                )));
            }
            let mut entry_indices = Vec::with_capacity(candidate_length as usize);
            let mut probs = Vec::with_capacity(candidate_length as usize);
            for _ in 0..candidate_length {
                entry_indices.push(read_i64!());
                probs.push(read_f32!());
            }
            self.aliases[i] = KbAlias {
                alias_hash,
                entry_indices,
                probs,
            };
            self.alias_index.insert(alias_hash, i);
        }
        if self.alias_index.len() != nr_aliases {
            return Err(Error::BadKb("alias count mismatch after read".into()));
        }
        Ok(())
    }
}
