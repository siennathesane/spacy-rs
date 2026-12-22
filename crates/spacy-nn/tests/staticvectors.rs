//! Differential tests for the include_static_vectors path of
//! MultiHashEmbed (spaCy 3.8.21 fixtures, scratch/vectors/gen_fixtures.py):
//! - the serialized `MultiHashEmbed(width, attrs, rows,
//!   include_static_vectors=True)` graph decodes from the thinc blob
//!   (graph shape: concatenate(embed-chain, static_vectors) -> maxout ->
//!   ragged2list) and, hydrated with the vectors table, reproduces the
//!   Python forward pass per doc
//! - the standalone StaticVectors layer (ids -> key2row rows -> V @ W^T,
//!   OOV rows zeroed) matches Python, including the _handle_empty
//!   all-empty-batch quirk (empty lengths array)

use std::sync::Arc;

use serde_json::Value;
use spacy_nn::{Input, Ints2, Layer};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/data");

fn meta() -> Value {
    let bytes = std::fs::read(format!("{DATA}/staticvectors_meta.json")).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// Read a named array from an npz archive (concrete element types).
fn npz_f32(name: &str) -> ndarray::ArrayD<f32> {
    let f = std::fs::File::open(format!("{DATA}/staticvectors_io.npz")).unwrap();
    let mut npz = ndarray_npy::NpzReader::new(f).unwrap();
    npz.by_name(name).unwrap()
}

fn npz_u64(name: &str) -> ndarray::ArrayD<u64> {
    let f = std::fs::File::open(format!("{DATA}/staticvectors_io.npz")).unwrap();
    let mut npz = ndarray_npy::NpzReader::new(f).unwrap();
    npz.by_name(name).unwrap()
}

fn npz_u64_empty(name: &str) -> ndarray::ArrayD<u64> {
    let f = std::fs::File::open(format!("{DATA}/staticvectors_empty.npz")).unwrap();
    let mut npz = ndarray_npy::NpzReader::new(f).unwrap();
    npz.by_name(name).unwrap()
}

fn npz_f32_empty(name: &str) -> ndarray::ArrayD<f32> {
    let f = std::fs::File::open(format!("{DATA}/staticvectors_empty.npz")).unwrap();
    let mut npz = ndarray_npy::NpzReader::new(f).unwrap();
    npz.by_name(name).unwrap()
}

/// Build the vectors table from the npz table + meta key2row.
fn table_from_fixtures(m: &Value) -> spacy_vectors::Vectors {
    let data = npz_f32("vectors_data")
        .into_dimensionality::<ndarray::Ix2>()
        .unwrap();
    let mut v = spacy_vectors::Vectors::from_data(data, None, Some("synthetic")).unwrap();
    let mut key2row: Vec<(u64, u64)> = m["key2row"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, row)| (k.parse::<u64>().unwrap(), row.as_u64().unwrap()))
        .collect();
    key2row.sort(); // deterministic insertion order (order is irrelevant for
                    // the lookups exercised here)
    for (key, row) in key2row {
        v.add(key, None, Some(row)).unwrap();
    }
    v
}

/// Per-doc (n_tokens, 5) feature matrices: NORM/PREFIX/SUFFIX/SHAPE/ORTH.
fn feats_docs() -> Vec<Ints2> {
    let mut docs = Vec::new();
    for i in 0..5 {
        let arr = npz_u64(&format!("feats_{i}"))
            .into_dimensionality::<ndarray::Ix2>()
            .unwrap();
        let (n, cols) = (arr.nrows(), arr.ncols());
        docs.push(Ints2 {
            data: arr.into_raw_vec(),
            n_cols: cols,
        });
        assert_eq!(cols, 5, "feats cols");
        let _ = n;
    }
    docs
}

#[test]
fn staticvectors_layer_matches_python() {
    let m = meta();
    let table = Arc::new(table_from_fixtures(&m));
    // sv_W: (nO=16, nM=8); sv_ids: concatenated ORTH ids; sv_out: (N, 16)
    let w = npz_f32("sv_W")
        .into_dimensionality::<ndarray::Ix2>()
        .unwrap();
    let ids = npz_u64("sv_ids")
        .into_dimensionality::<ndarray::Ix1>()
        .unwrap()
        .into_raw_vec();
    let want = npz_f32("sv_out")
        .into_dimensionality::<ndarray::Ix2>()
        .unwrap();
    let layer = Layer::StaticVectors {
        w: w.clone(),
        nO: w.nrows(),
        nM: w.ncols(),
        vectors: Some(table.clone()),
        orth_column: Some(0),
    };
    // Per-doc ORTH matrices (the List[Doc] seam shape); sv_lengths gives the
    // doc split of the flattened sv_ids.
    let sv_lengths: Vec<usize> = m["sv_lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let per_doc = split_ids(&ids, &sv_lengths);
    let out = layer.forward(&Input::ListInts2(per_doc.clone())).unwrap();
    match out {
        Input::Ragged { data, lengths } => {
            assert_eq!(data, want, "static vectors projection");
            let want_lengths: Vec<usize> = m["sv_lengths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(lengths, want_lengths);
        }
        other => panic!("expected Ragged, got {other:?}"),
    }
    // OOV ids (not in key2row) produce zero rows
    let mut oov_ids = ids.clone();
    oov_ids[0] = 0x1234_5678_9abc_def0;
    let out = layer
        .forward(&Input::ListInts2(split_ids(&oov_ids, &sv_lengths)))
        .unwrap();
    match out {
        Input::Ragged { data, .. } => {
            assert!(data.row(0).iter().all(|&v| v == 0.0), "OOV row zeroed");
            assert_eq!(data.row(1), want.row(1));
        }
        other => panic!("expected Ragged, got {other:?}"),
    }
}

/// Split the concatenated id vector into per-doc single-column matrices.
fn split_ids(ids: &[u64], lengths: &[usize]) -> Vec<Ints2> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    for &len in lengths {
        out.push(Ints2 {
            data: ids[pos..pos + len].to_vec(),
            n_cols: 1,
        });
        pos += len;
    }
    assert_eq!(pos, ids.len());
    out
}

#[test]
fn staticvectors_empty_batch_handle_empty() {
    // spaCy _handle_empty: Ragged((0, nO), lengths=[]) — an EMPTY lengths
    // array even for two empty docs.
    let m = meta();
    let empty_meta_bytes = std::fs::read(format!("{DATA}/staticvectors_empty.json")).unwrap();
    let empty_meta: Value = serde_json::from_slice(&empty_meta_bytes).unwrap();
    let table = Arc::new(table_from_fixtures(&m));
    let w = npz_f32("sv_W")
        .into_dimensionality::<ndarray::Ix2>()
        .unwrap();
    let layer = Layer::StaticVectors {
        w,
        nO: empty_meta["nO"].as_u64().unwrap() as usize,
        nM: m["n_dims"].as_u64().unwrap() as usize,
        vectors: Some(table),
        orth_column: Some(0),
    };
    let ids = npz_u64_empty("sv_ids")
        .into_dimensionality::<ndarray::Ix1>()
        .unwrap()
        .into_raw_vec();
    let want = npz_f32_empty("sv_out")
        .into_dimensionality::<ndarray::Ix2>()
        .unwrap();
    let out = layer.forward(&Input::Ints1(ids)).unwrap();
    match out {
        Input::Ragged { data, lengths } => {
            // (0, nO) data with an EMPTY lengths array (the _handle_empty
            // quirk); the npz side stores the degenerate (0, 0) numpy shape,
            // so only the row count is compared.
            assert_eq!(data.nrows(), want.nrows());
            assert!(data.nrows() == 0);
            assert!(lengths.is_empty(), "empty lengths array quirk");
        }
        other => panic!("expected Ragged, got {other:?}"),
    }
}

#[test]
fn multihashembed_include_static_vectors_graph_forward() {
    let m = meta();
    let table = Arc::new(table_from_fixtures(&m));
    let bytes = std::fs::read(format!("{FIX}/staticvectors_mhe.bin")).unwrap();
    let mut graph = Layer::from_thinc_bytes(&bytes).expect("decode MHE blob");
    assert!(graph.has_static_vectors());
    // ORTH ids ride as the LAST feature column (appended by the caller, the
    // spacy-pipeline seam equivalent of Doc.to_array(ORTH)).
    let n_cols = m["feats_cols"].as_array().unwrap().len();
    graph.set_static_vectors(table, n_cols - 1);

    let docs = feats_docs();
    let want_lengths: Vec<usize> = m["lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(docs.iter().map(|d| d.n_rows()).sum::<usize>(), want_lengths.iter().sum::<usize>());
    let out = graph.forward(&Input::ListInts2(docs)).unwrap();
    let outs = match out {
        Input::List2(xs) => xs,
        other => panic!("expected List2 (ragged2list), got {other:?}"),
    };
    assert_eq!(outs.len(), want_lengths.len());
    for (i, y) in outs.iter().enumerate() {
        assert_eq!(y.nrows(), want_lengths[i], "doc {i} rows");
        assert_eq!(y.ncols(), m["width"].as_u64().unwrap() as usize);
        let want = npz_f32(&format!("out_{i}"))
            .into_dimensionality::<ndarray::Ix2>()
            .unwrap();
        let mut max_diff = 0f32;
        for (a, b) in y.iter().zip(want.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        // The graph mixes f32 hash-embed tables, the static projection,
        // maxout and layernorm — sequential-vs-BLAS accumulation differences
        // stay within 2e-5 on the seeded synthetic weights.
        assert!(max_diff <= 2e-5, "doc {i} forward max abs diff {max_diff}");
    }
}

#[test]
fn multihashembed_graph_shape_check() {
    // The decoded graph must mirror spaCy's composition:
    // chain(concatenate(embed-chain, static_vectors), with_array(maxout...),
    // ragged2list).
    let bytes = std::fs::read(format!("{FIX}/staticvectors_mhe.bin")).unwrap();
    let graph = Layer::from_thinc_bytes(&bytes).unwrap();
    match &graph {
        Layer::Chain(xs) => {
            assert_eq!(xs.len(), 3, "chain(concat, maxout, ragged2list)");
            assert!(matches!(xs[0], Layer::Concat(_)));
            assert!(matches!(xs[1], Layer::WithArray { .. }));
            assert!(matches!(xs[2], Layer::Ragged2List));
            match &xs[0] {
                Layer::Concat(children) => {
                    assert_eq!(children.len(), 2);
                    assert!(matches!(children[0], Layer::Chain(_)));
                    assert!(
                        matches!(children[1], Layer::StaticVectors { .. }),
                        "second concat child is static_vectors"
                    );
                }
                other => panic!("expected Concat, got {other:?}"),
            }
        }
        other => panic!("expected Chain root, got {other:?}"),
    }
    // The static_vectors node carries the W param (nO, nM) from the blob,
    // with the vectors table left for runtime hydration.
    let Layer::Chain(xs) = &graph else {
        unreachable!()
    };
    let Layer::Concat(children) = &xs[0] else {
        unreachable!()
    };
    let Layer::StaticVectors { w, nO, nM, vectors, orth_column } = &children[1] else {
        unreachable!()
    };
    let m = meta();
    assert_eq!(*nO, m["width"].as_u64().unwrap() as usize);
    assert_eq!(*nM, m["n_dims"].as_u64().unwrap() as usize);
    assert_eq!(w.nrows(), *nO);
    assert_eq!(w.ncols(), *nM);
    assert!(vectors.is_none(), "table is runtime state, not in the blob");
    assert!(orth_column.is_none());
}
