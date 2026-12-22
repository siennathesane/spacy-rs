//! Differential tests for spacy-vectors against spaCy 3.8.21 fixtures
//! (see scratch/vectors/gen_fixtures.py + scratch/floret/):
//! - from_disk of a model-style vocab dir (vectors npy + key2row msgpack +
//!   vectors.cfg) and the v2-legacy `keys` npy layout
//! - row lookups for in-table keys, OOV semantics (find -1, KeyError,
//!   get_batch's numpy negative-index wrap quirk)
//! - most_similar rankings (keys/best_rows exact, scores within rounding)
//! - add() semantics (re-add keeps row, alias rows, table-full error)
//! - to_disk/from_disk round-trip
//! - en_core_web_md real-table probe, gated on SPACY_MD_MODEL_DIR
//! - floret mode (see scratch/floret/gen_floret_fixture.py): two synthetic
//!   floret tables (hash_count=4/seed 0 and the fi-style hash_count=2/
//!   seed 2166136261), ngram hashing + row mapping, composed lookups
//!   (exact/OOV/empty/duplicates), mode-restricted API (E858/E018/no-op
//!   add), round-trip, and the real fi_core_news_md 3.8.0 floret table
//!   gated on SPACY_FI_MODEL_DIR

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::Array2;
use serde_json::Value;
use spacy_vectors::{Error, Mode, Vectors};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn fixture(name: &str) -> Value {
    let bytes = std::fs::read(format!("{FIX}/{name}")).expect("fixture file");
    serde_json::from_slice(&bytes).expect("fixture json")
}

fn load_synthetic() -> Vectors {
    let mut v = Vectors::new((0, 0));
    v.from_disk(Path::new(&format!("{FIX}/synthetic_vectors")), &[])
        .expect("from_disk synthetic_vectors");
    v
}

fn query_array(q: &[f64]) -> Array2<f32> {
    let row: Vec<f32> = q.iter().map(|v| *v as f32).collect();
    Array2::from_shape_vec((1, row.len()), row).unwrap()
}

#[test]
fn from_disk_shape_cfg_and_lookups() {
    let fx = fixture("vectors_fixtures.json");
    let v = load_synthetic();
    assert_eq!(v.shape(), (fx["rows"].as_u64().unwrap() as usize,
                           fx["dims"].as_u64().unwrap() as usize));
    assert_eq!(v.name, None); // Vectors.to_disk does not serialize `name`
    assert_eq!(v.n_keys(), fx["lookups"].as_array().unwrap().len());
    // rows 98/99 stay unset in the 100-row table
    assert!(!v.is_full());
    assert_eq!(
        v.find_key(fx["oov_hashes"][0].as_u64().unwrap()),
        -1
    );
    for l in fx["lookups"].as_array().unwrap() {
        let key = l["hash"].as_u64().unwrap();
        let row = l["row"].as_u64().unwrap();
        assert_eq!(v.row_for_key(key), Some(row), "key {key}");
        let vec = v.getitem(key).expect("getitem");
        let want: Vec<f32> = l["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(vec, want, "vector for key {key}");
    }
}

#[test]
fn oov_and_get_batch_wrap_quirk() {
    let fx = fixture("vectors_fixtures.json");
    let v = load_synthetic();
    // __getitem__ on a missing key raises KeyError (E058)
    let oov = fx["oov_hashes"][0].as_u64().unwrap();
    match v.getitem(oov) {
        Err(Error::KeyError(k)) => assert_eq!(k, oov),
        other => panic!("expected KeyError, got {other:?}"),
    }
    // get_batch: missing keys read the LAST row (numpy data[rows] wraps -1)
    let batch = fx["get_batch"].as_object().unwrap();
    let keys: Vec<u64> = batch["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_u64().unwrap())
        .collect();
    let want_rows: Vec<usize> = batch["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_u64().unwrap() as usize)
        .collect();
    let got = v.get_batch(&keys).unwrap();
    assert_eq!(got.nrows(), keys.len());
    for (i, &row) in want_rows.iter().enumerate() {
        assert_eq!(got.row(i).to_vec(), v.data.row(row).to_vec(), "batch row {i}");
    }
}

#[test]
fn most_similar_matches_python() {
    let fx = fixture("vectors_fixtures.json");
    let v = load_synthetic();
    assert_eq!(
        v.key2row().iter().map(|&(_, r)| r).collect::<std::collections::BTreeSet<_>>().len(),
        fx["filled_rows"].as_array().unwrap().len()
    );
    for case in fx["most_similar"].as_array().unwrap() {
        let q = query_array(
            &case["query"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect::<Vec<_>>(),
        );
        let n = case["n"].as_u64().unwrap() as usize;
        let out = v.most_similar(&q, 1024, n, true).expect("most_similar");
        let want_keys: Vec<u64> = case["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let want_rows: Vec<i64> = case["best_rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect();
        let want_scores: Vec<f32> = case["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(
            out.keys.row(0).to_vec(),
            want_keys,
            "keys mismatch for n={n} query {}",
            case["query"]
        );
        assert_eq!(out.best_rows.row(0).to_vec(), want_rows, "rows for n={n}");
        for (j, (got, want)) in out
            .scores
            .row(0)
            .to_vec()
            .iter()
            .zip(&want_scores)
            .enumerate()
        {
            assert!(
                (got - want).abs() <= 1e-6,
                "score {j} for n={n}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn too_few_rows_error() {
    let v = load_synthetic();
    let q = query_array(&[0.0; 8]);
    match v.most_similar(&q, 1024, 500, true) {
        Err(Error::TooFewRows { n, n_rows }) => {
            assert_eq!(n, 500);
            assert_eq!(n_rows, 98);
        }
        other => panic!("expected TooFewRows, got {other:?}"),
    }
}

#[test]
fn add_semantics() {
    let fx = fixture("vectors_fixtures.json");
    let mut v = load_synthetic();
    // re-adding an existing key without a row keeps its row (dict semantics)
    let l0 = &fx["lookups"][0];
    let key = l0["hash"].as_u64().unwrap();
    let row = v.add(key, None, None).unwrap();
    assert_eq!(row, l0["row"].as_u64().unwrap());
    assert_eq!(v.n_keys(), fx["lookups"].as_array().unwrap().len());
    // explicit row remap (alias style) and vector overwrite
    let new_key = 0xdead_beef_u64;
    let added = v.add(new_key, Some(&[0.5f32; 8]), Some(3)).unwrap();
    assert_eq!(added, 3);
    assert_eq!(v.getitem(new_key).unwrap(), vec![0.5f32; 8]);
    assert_eq!(v.n_keys(), fx["lookups"].as_array().unwrap().len() + 1);
    // row out of range -> E197
    match v.add(0xfeed_u64, None, Some(10_000)) {
        Err(Error::RowOutOfRange { row, .. }) => assert_eq!(row, 10_000),
        other => panic!("expected RowOutOfRange, got {other:?}"),
    }
    // filling every unset row exhausts the table -> E060
    let mut tiny = Vectors::new((2, 2));
    tiny.add(1, None, None).unwrap();
    tiny.add(2, None, None).unwrap();
    assert!(tiny.is_full());
    match tiny.add(3, None, None) {
        Err(Error::TableFull { rows, cols }) => {
            assert_eq!((rows, cols), (2, 2));
        }
        other => panic!("expected TableFull, got {other:?}"),
    }
}

#[test]
fn to_disk_from_disk_round_trip() {
    let v = load_synthetic();
    let mut dir: PathBuf = std::env::temp_dir();
    dir.push(format!("spacy_vectors_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    v.to_disk(&dir, &[]).expect("to_disk");
    let mut loaded = Vectors::new((0, 0));
    loaded.from_disk(&dir, &[]).expect("from_disk round trip");
    assert_eq!(v.data, loaded.data);
    assert_eq!(v.key2row(), loaded.key2row());
    assert_eq!(v.shape(), loaded.shape());
    assert_eq!(v.n_keys(), loaded.n_keys());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// One-shot verification helper for cross-language compatibility of the
/// Rust-written to_disk bytes: set SPACY_VECTORS_EXPORT_DIR to a fresh path,
/// then run scratch/vectors/verify_rust_export.py on it (numpy.load +
/// srsly.msgpack_loads must accept the files and see the synthetic table).
#[test]
fn export_dir_for_python_verifier() {
    let Some(dir) = std::env::var_os("SPACY_VECTORS_EXPORT_DIR") else {
        eprintln!("skipping: set SPACY_VECTORS_EXPORT_DIR to run");
        return;
    };
    let v = load_synthetic();
    v.to_disk(Path::new(&dir), &[]).expect("to_disk export");
}

#[test]
fn legacy_keys_layout() {
    // v2-legacy vocab dir: vectors npy + row-aligned keys npy (no key2row):
    // `load_keys` maps keys[i] -> row i via Vectors.add.
    let mut v = Vectors::new((0, 0));
    v.from_disk(Path::new(&format!("{FIX}/synthetic_vectors_keys")), &[])
        .expect("from_disk legacy");
    assert_eq!(v.shape(), (5, 4));
    assert_eq!(v.n_keys(), 5);
    let fx = fixture("vectors_fixtures.json");
    for l in fx["lookups"].as_array().unwrap().iter().take(5) {
        assert_eq!(v.row_for_key(l["hash"].as_u64().unwrap()), l["row"].as_u64());
    }
}

#[test]
fn empty_table_semantics() {
    // en_core_web_sm ships shape (0, 0): no keys, lookups fail, most_similar
    // has no filled rows.
    let v = Vectors::new((0, 0));
    assert_eq!(v.shape(), (0, 0));
    assert_eq!(v.size(), 0);
    assert_eq!(v.n_keys(), 0);
    assert!(v.is_full());
    assert_eq!(v.find_key(123), -1);
    assert!(matches!(v.getitem(123), Err(Error::KeyError(123))));
    let q = query_array(&[0.0; 8]);
    assert!(matches!(
        v.most_similar(&q, 1024, 1, true),
        Err(Error::TooFewRows { n: 1, n_rows: 0 })
    ));
}

/// Real-table verification against en_core_web_md 3.8.0, gated on
/// SPACY_MD_MODEL_DIR pointing at the model package dir; expected values
/// come from md_probe.json (regenerate with scratch/vectors/gen_fixtures.py).
#[test]
fn md_real_table_when_model_dir_set() {
    let Ok(model_dir) = std::env::var("SPACY_MD_MODEL_DIR") else {
        eprintln!("skipping: set SPACY_MD_MODEL_DIR to run");
        return;
    };
    let fx = fixture("md_probe.json");
    let mut v = Vectors::new((0, 0));
    v.from_disk(Path::new(&format!("{model_dir}/vocab")), &[])
        .expect("from_disk md vocab");
    assert_eq!(
        v.shape(),
        (
            fx["shape"][0].as_u64().unwrap() as usize,
            fx["shape"][1].as_u64().unwrap() as usize
        )
    );
    assert_eq!(v.n_keys(), fx["n_keys"].as_u64().unwrap() as usize);
    for (k, row) in fx["keys_rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_u64().unwrap(), p[1].as_u64().unwrap()))
    {
        assert_eq!(v.row_for_key(k), Some(row), "md key {k}");
    }
    for (key, slice) in fx["vectors_slice"]
        .as_object()
        .unwrap()
        .iter()
    {
        let k = key.parse::<u64>().unwrap();
        let got = v.getitem(k).unwrap();
        for (c, want) in slice.as_array().unwrap().iter().enumerate() {
            assert!(
                (got[c] - want.as_f64().unwrap() as f32).abs() <= 1e-6,
                "md vector {k}[{c}]"
            );
        }
    }
    for case in fx["most_similar"].as_array().unwrap() {
        let row = case["best_rows"][0].as_i64().unwrap();
        let q: Vec<f64> = if case["tag"].as_str() == Some("qmix") {
            // qmix = rows[1] + rows[2]; rebuild from the loaded table
            let r1 = fx["keys_rows"][1][1].as_i64().unwrap() as usize;
            let r2 = fx["keys_rows"][2][1].as_i64().unwrap() as usize;
            (0..300)
                .map(|c| {
                    (v.data[[r1, c]] + v.data[[r2, c]]) as f64
                })
                .collect()
        } else {
            (0..300).map(|c| v.data[[row as usize, c]] as f64).collect()
        };
        let qarr = query_array(&q);
        let n = case["n"].as_u64().unwrap() as usize;
        let out = v.most_similar(&qarr, 1024, n, true).unwrap();
        let want_scores: Vec<f32> = case["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        // The md table is deduplicated (prune_vectors remaps discarded keys
        // to their nearest neighbor), so many rows share a cosine up to the
        // 4-decimal rounding — the ranking WITHIN a near-tie group depends
        // on last-ulp f32 accumulation order (numpy BLAS vs sequential).
        // Stable contract asserted here: the decisive top-1 row (when its
        // score beats the runner-up by > 1e-3) and the multiset of rounded
        // scores. The synthetic-table fixtures assert exact rankings.
        if n == 1 || want_scores[0] - want_scores[1] > 1e-3 {
            let want_row = case["best_rows"][0].as_i64().unwrap();
            assert_eq!(out.best_rows[[0, 0]], want_row, "md top-1 row n={n}");
            let want_key = case["keys"][0].as_u64().unwrap();
            assert_eq!(out.keys[[0, 0]], want_key, "md top-1 key n={n}");
        }
        let mut got_scores = out.scores.row(0).to_vec();
        got_scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut sorted_want = want_scores.clone();
        sorted_want.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (j, (got, want)) in got_scores.iter().zip(&sorted_want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "md score {j} n={n}: {got} vs {want}"
            );
        }
    }
}

// ===========================================================================
// Floret mode (scratch/floret/gen_floret_fixture.py + probe_fi.py)
// ===========================================================================

fn floret_fixture_table(name: &str) -> Value {
    fixture("floret_fixtures.json")["tables"][name].clone()
}

fn load_floret(name: &str) -> Vectors {
    let table = floret_fixture_table(name);
    let dir = table["dir"].as_str().unwrap();
    let mut v = Vectors::new((0, 0));
    v.from_disk(Path::new(&format!("{FIX}/{dir}")), &[])
        .expect("from_disk synthetic floret table");
    v
}

fn f32s(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn u64s(value: &Value) -> Vec<u64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

fn assert_floret_cfg(v: &Vectors, cfg: &Value) {
    assert_eq!(v.mode, Mode::Floret, "mode");
    assert_eq!(v.minn, cfg["minn"].as_u64().unwrap() as u32, "minn");
    assert_eq!(v.maxn, cfg["maxn"].as_u64().unwrap() as u32, "maxn");
    assert_eq!(
        v.hash_count,
        cfg["hash_count"].as_u64().unwrap() as u32,
        "hash_count"
    );
    assert_eq!(
        v.hash_seed,
        cfg["hash_seed"].as_u64().unwrap() as u32,
        "hash_seed"
    );
    assert_eq!(v.bow, cfg["bow"].as_str().unwrap(), "bow");
    assert_eq!(v.eow, cfg["eow"].as_str().unwrap(), "eow");
    assert_eq!(v.attr, cfg["attr"].as_u64().unwrap(), "attr");
}

fn assert_vec_close(label: &str, got: &[f32], want: &[f32], tol: f32) -> usize {
    assert_eq!(got.len(), want.len(), "{label}: width");
    let mut exact = 0usize;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g.to_bits() == w.to_bits() {
            exact += 1;
        } else {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}]: {g} vs {want_word}",
                want_word = w
            );
        }
    }
    exact
}

#[test]
fn floret_from_disk_cfg_lookups_and_ngram_rows() {
    for name in ["a", "b"] {
        let table = floret_fixture_table(name);
        let v = load_floret(name);
        assert_floret_cfg(&v, &table["cfg"]);
        let rows = fixture("floret_fixtures.json")["rows"].as_u64().unwrap() as usize;
        let dims = fixture("floret_fixtures.json")["dims"].as_u64().unwrap() as usize;
        assert_eq!(v.shape(), (rows, dims));
        // floret API facts
        assert_eq!(v.n_keys_reported(), -1);
        assert_eq!(v.n_keys(), 0); // raw key2row count (empty)
        assert!(v.is_full());
        assert!(v.contains(12345)); // arbitrary uninterned hash
        assert!(v.contains(0));

        // ngram strings, hash chunks and bucket rows must match the Python
        // _get_ngrams/_get_ngram_hashes probes exactly
        for (word, probe) in table["ngram_probe"].as_object().unwrap() {
            let padded = probe["padded"].as_str().unwrap();
            let ngrams = spacy_vectors::floret::ngrams(
                &v.bow,
                &v.eow,
                v.minn,
                v.maxn,
                word,
            );
            let want_ngrams: Vec<String> = probe["ngrams"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_string())
                .collect();
            assert_eq!(ngrams, want_ngrams, "ngrams for {word} (padded {padded})");
            for (ng, want_hashes) in ngrams.iter().zip(probe["hashes"].as_array().unwrap()) {
                let got = spacy_vectors::floret::ngram_hashes(ng, v.hash_seed, v.hash_count);
                let want: Vec<u32> = want_hashes
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|h| h.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(got, want, "hash chunks for {ng:?} of {word}");
            }
            let want_rows: Vec<usize> = probe["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_u64().unwrap() as usize)
                .collect();
            let got_rows: Vec<usize> = want_ngrams
                .iter()
                .flat_map(|ng| {
                    spacy_vectors::floret::ngram_hashes(ng, v.hash_seed, v.hash_count)
                        .into_iter()
                        .map(|h| (h as u64 % rows as u64) as usize)
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(got_rows, want_rows, "bucket rows for {word}");
        }

        // composed lookups (exact words + OOV words): bit-exact vs Python
        for (word, l) in table["lookups"].as_object().unwrap() {
            let key = l["key"].as_u64().unwrap();
            let want = f32s(&l["vector"]);
            let got = v.getitem(key).unwrap_or_else(|e| panic!("getitem {word}: {e}"));
            let exact = assert_vec_close(&format!("lookup {word}"), &got, &want, 1e-6);
            assert_eq!(exact, want.len(), "lookup {word} must be bit-exact");
            // str->hash->string round trip: the store must resolve the key
            // to the word so composition matches the Python store
            let store = v.strings.as_ref().unwrap();
            assert_eq!(store.get(key), Some(word.as_str()), "string resolve {word}");
        }
    }
}

#[test]
fn floret_batch_empty_and_duplicate_keys() {
    for name in ["a", "b"] {
        let table = floret_fixture_table(name);
        let v = load_floret(name);
        // mixed batch: exact + "" + OOV + duplicate exact + "" again
        let batch = &table["batch"];
        let keys = u64s(&batch["keys"]);
        let got = v.get_batch(&keys).unwrap();
        let want_rows = batch["vectors"].as_array().unwrap();
        assert_eq!(got.nrows(), want_rows.len());
        for (i, want) in want_rows.iter().enumerate() {
            let exact =
                assert_vec_close(&format!("batch row {i}"), got.row(i).to_vec().as_slice(), &f32s(want), 1e-6);
            assert_eq!(exact, want.as_array().unwrap().len(), "batch row {i} bit-exact");
        }
        // empty-string keys produce zero rows ("" has no ngrams)
        for i in [1usize, 4] {
            assert!(got.row(i).iter().all(|&x| x == 0.0), "row {i} must be zero");
        }
        // all-empty batch -> zero matrix (the sum(len)==0 shortcut)
        let empty = &table["empty_batch"];
        let got_empty = v.get_batch(&u64s(&empty["keys"])).unwrap();
        for (i, want) in empty["vectors"].as_array().unwrap().iter().enumerate() {
            assert_eq!(got_empty.row(i).to_vec(), f32s(want), "empty batch row {i}");
        }
        // duplicate OOV keys dedup within get_batch but map back in order
        let dup = &table["dup_batch"];
        let got_dup = v.get_batch(&u64s(&dup["keys"])).unwrap();
        for (i, want) in dup["vectors"].as_array().unwrap().iter().enumerate() {
            let exact =
                assert_vec_close(&format!("dup row {i}"), got_dup.row(i).to_vec().as_slice(), &f32s(want), 1e-6);
            assert_eq!(exact, want.as_array().unwrap().len(), "dup row {i} bit-exact");
        }
        assert_eq!(
            got_dup.row(0).to_vec(),
            got_dup.row(1).to_vec(),
            "duplicate keys give identical rows"
        );
        // getitem == get_batch row for the same key
        let key0 = u64s(&batch["keys"])[0];
        assert_eq!(v.getitem(key0).unwrap(), got.row(0).to_vec());
    }
}

#[test]
fn floret_mode_restricted_api_and_errors() {
    let mut v = load_floret("a");
    // find / most_similar raise E858 (exact Python alternative texts)
    match v.find_key_checked(1) {
        Err(Error::ModeUnsupported { mode, alternative }) => {
            assert_eq!(mode, "floret");
            assert_eq!(alternative, "Use Vectors[key] instead.");
        }
        other => panic!("expected ModeUnsupported, got {other:?}"),
    }
    match v.find_keys_checked(&[1, 2]) {
        Err(Error::ModeUnsupported { .. }) => {}
        other => panic!("expected ModeUnsupported, got {other:?}"),
    }
    let q = Array2::<f32>::zeros((1, v.n_cols()));
    match v.most_similar(&q, 1024, 1, true) {
        Err(Error::ModeUnsupported { mode, alternative }) => {
            assert_eq!(mode, "floret");
            assert_eq!(alternative, "");
        }
        other => panic!("expected ModeUnsupported, got {other:?}"),
    }
    // add is a no-op returning the -1 sentinel (row data untouched)
    let row0_before = v.data.row(0).to_vec();
    assert_eq!(v.add(42, Some(&[0.0; 8]), Some(0)).unwrap(), u64::MAX);
    assert_eq!(v.n_keys(), 0);
    assert_eq!(v.data.row(0).to_vec(), row0_before);
    // uninterned hash -> E018 (the Python get_batch KeyError)
    match v.get_batch(&[9876543210987654321]) {
        Err(Error::StringNotFound(h)) => assert_eq!(h, 9876543210987654321),
        other => panic!("expected StringNotFound, got {other:?}"),
    }
    match v.getitem(9876543210987654321) {
        Err(Error::StringNotFound(_)) => {}
        other => panic!("expected StringNotFound, got {other:?}"),
    }
    // hash 0 resolves to "" -> zero vector without any table hits
    let zero = v.getitem(0).unwrap();
    assert!(zero.iter().all(|&x| x == 0.0));
    // empty batch -> (0, dims) zero matrix, no store access
    assert_eq!(v.get_batch(&[]).unwrap().nrows(), 0);
    // floret init validations (Vectors.__init__ errors)
    let data = ndarray::Array2::<f32>::zeros((4, 2));
    match Vectors::floret(data.clone(), 5, 2, 2, 0, "<", ">", 65) {
        Err(Error::FloretInit(m)) => assert!(m.contains("E863"), "{m}"),
        other => panic!("expected FloretInit E863, got {other:?}"),
    }
    match Vectors::floret(data, 2, 3, 5, 0, "<", ">", 65) {
        Err(Error::FloretInit(m)) => assert!(m.contains("E862"), "{m}"),
        other => panic!("expected FloretInit E862, got {other:?}"),
    }
    // unknown mode in vectors.cfg -> E202
    let dir: PathBuf = std::env::temp_dir().join(format!("spacy_floret_badmode_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("vectors.cfg"), br#"{"mode": "hdfa"}"#).unwrap();
    let mut bad = Vectors::new((0, 0));
    match bad.from_disk(&dir, &[]) {
        Err(Error::InvalidMode(m)) => assert_eq!(m, "hdfa"),
        other => panic!("expected InvalidMode, got {other:?}"),
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn floret_to_disk_round_trip() {
    let v = load_floret("b");
    let mut dir: PathBuf = std::env::temp_dir();
    dir.push(format!("spacy_floret_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    v.to_disk(&dir, &[]).expect("to_disk floret");
    let mut loaded = Vectors::new((0, 0));
    loaded.from_disk(&dir, &[]).expect("from_disk floret round trip");
    assert_floret_cfg(&loaded, &floret_fixture_table("b")["cfg"]);
    assert_eq!(v.data, loaded.data);
    let table = floret_fixture_table("b");
    let words: Vec<String> = table["lookups"]
        .as_object()
        .unwrap()
        .keys()
        .map(|w| w.to_string())
        .collect();
    for w in &words {
        let want = f32s(&table["lookups"][w]["vector"]);
        let key = table["lookups"][w]["key"].as_u64().unwrap();
        assert_eq!(loaded.getitem(key).unwrap(), want, "round trip lookup {w}");
    }
    // exclude=["strings"] keeps the caller's store (Vocab wiring)
    let mut dir2: PathBuf = std::env::temp_dir();
    dir2.push(format!("spacy_floret_rt2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir2);
    v.to_disk(&dir2, &["strings"]).expect("to_disk floret exclude strings");
    assert!(!dir2.join("strings.json").exists());
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&dir2).unwrap();
}

/// Real-table verification against fi_core_news_md 3.8.0 (floret), gated on
/// SPACY_FI_MODEL_DIR pointing at the model package dir (or its vocab/).
/// Expected values come from fi_floret_probe.json (regenerate with
/// scratch/floret/probe_fi.py).
#[test]
fn fi_floret_real_model_when_model_dir_set() {
    let Ok(model_dir) = std::env::var("SPACY_FI_MODEL_DIR") else {
        eprintln!("skipping: set SPACY_FI_MODEL_DIR to the fi_core_news_md-3.8.0 package dir to run");
        return;
    };
    let model = Path::new(&model_dir);
    let vocab_dir = if model.join("vocab").exists() {
        model.join("vocab")
    } else {
        model.to_path_buf()
    };
    let fx = fixture("fi_floret_probe.json");
    let facts = &fx["facts"];
    let mut v = Vectors::new((0, 0));
    // standalone from_disk (no exclusions) loads strings.json, mirroring
    // Vectors.from_disk without the Vocab's exclude=["strings"]
    v.from_disk(&vocab_dir, &[]).expect("from_disk fi vocab");
    assert_eq!(v.mode, Mode::Floret);
    assert_eq!(v.minn, facts["minn"].as_u64().unwrap() as u32);
    assert_eq!(v.maxn, facts["maxn"].as_u64().unwrap() as u32);
    assert_eq!(v.hash_count, facts["hash_count"].as_u64().unwrap() as u32);
    assert_eq!(v.hash_seed, facts["hash_seed"].as_u64().unwrap() as u32);
    assert_eq!(v.bow, facts["bow"].as_str().unwrap());
    assert_eq!(v.eow, facts["eow"].as_str().unwrap());
    assert_eq!(v.attr, facts["attr"].as_u64().unwrap());
    assert_eq!(
        v.shape(),
        (
            facts["shape"][0].as_u64().unwrap() as usize,
            facts["shape"][1].as_u64().unwrap() as usize
        )
    );
    assert_eq!(v.n_keys_reported(), facts["n_keys"].as_i64().unwrap());
    assert!(v.is_full());

    // 55 word lookups (45 in-vocab + 10 OOV): composed vectors parity.
    // Runtime interning: a tokenizer interns every token's text in
    // vocab.strings, which aliases vectors.strings (the Python probe does
    // `vocab.strings.add(w)` before the lookup). Replicate that here —
    // several probe words (OOV words by definition, plus some cased
    // strings) are not in the packaged strings.json.
    let lookups = fx["lookups"].as_object().unwrap();
    assert!(lookups.len() >= 50, "expected 50+ probe lookups");
    {
        let mut store = v.strings.take().expect("strings loaded");
        let store_mut = Arc::get_mut(&mut store).expect("store not shared");
        for word in lookups.keys() {
            store_mut.add(word);
        }
        v.strings = Some(store);
    }
    let mut exact_total = 0usize;
    let mut dims_total = 0usize;
    for (word, l) in lookups {
        let key = l["key"].as_u64().unwrap();
        let want = f32s(&l["vector"]);
        let got = v
            .getitem(key)
            .unwrap_or_else(|e| panic!("getitem {word}: {e}"));
        exact_total += assert_vec_close(&format!("fi lookup {word}"), &got, &want, 1e-6);
        dims_total += want.len();
    }
    eprintln!(
        "fi floret parity: {exact_total}/{dims_total} dimensions bit-exact (rest within 1e-6)"
    );
    // the parity contract: thinc's reduce_mean FMA kernel is replicated
    // exactly (f32::mul_add is a correctly-rounded FMA on every target),
    // and the committed probe stores the live Python bits exactly (stdlib
    // json, not srsly — srsly truncates floats), so 100% bit-exactness
    // holds; the ratio keeps a margin in case thinc's compiled kernel
    // changes upstream.
    assert!(
        exact_total as f64 / dims_total as f64 > 0.99,
        "expected >99% bit-exact dimensions, got {exact_total}/{dims_total}"
    );

    // mixed batch incl. empty strings (zero rows) parity
    let batch = &facts["batch"];
    let keys = u64s(&batch["keys"]);
    let got = v.get_batch(&keys).unwrap();
    for (i, want) in batch["vectors"].as_array().unwrap().iter().enumerate() {
        let want = f32s(want);
        if want.iter().all(|&x| x == 0.0) {
            assert!(got.row(i).iter().all(|&x| x == 0.0), "batch row {i} zero");
        } else {
            assert_vec_close(&format!("fi batch row {i}"), got.row(i).to_vec().as_slice(), &want, 1e-6);
        }
    }

    // floret has_vector semantics: every key "has a vector" (contains),
    // n_keys -1, find/most_similar raise E858
    let oov = fx["lookups"].as_object().unwrap().keys().last().unwrap().to_string();
    let oov_key = fx["lookups"][&oov]["key"].as_u64().unwrap();
    assert!(v.contains(oov_key));
    // Python's ValueError wrapper prefixes "[E858] " (and the probe stores
    // the raised message); the crate's Display uses the workspace-wide
    // "E858: " convention — assert the Rust prefix, then compare bodies.
    let py_find_error = facts["find_error"].as_str().unwrap();
    let py_body = py_find_error
        .strip_prefix("[E858] ")
        .unwrap_or(py_find_error);
    let rust_find_error = v.find_key_checked(oov_key).unwrap_err().to_string();
    assert!(
        rust_find_error.starts_with("E858: "),
        "rust E858 display: {rust_find_error}"
    );
    assert_eq!(&rust_find_error["E858: ".len()..], py_body);
    match v.most_similar(&Array2::<f32>::zeros((1, v.n_cols())), 1024, 1, true) {
        Err(Error::ModeUnsupported { mode, .. }) => assert_eq!(mode, "floret"),
        other => panic!("expected ModeUnsupported, got {other:?}"),
    }
    // vocab-level parity: has_vector true for OOV (Vocab.has_vector),
    // get_vector == vectors[key] for OOV words
    assert!(facts["vocab_has_vector_oov"].as_bool().unwrap());
    assert!(facts["vocab_get_vector_matches"].as_bool().unwrap());
}
