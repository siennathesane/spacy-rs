//! Decoding of thinc `Model.to_bytes` blobs (srsly msgpack) and reconstruction
//! of the layer graph from BFS node order + names.
//!
//! Wire format (thinc v10 `Model.to_dict`, walked in BFS order):
//!
//! ```text
//! {
//!   "nodes":  [ {"index": int, "name": str,
//!                "dims": {str: int|null}, "refs": {str: int|null}} ],
//!   "attrs":  [ {attr_name: msgpack_bytes(value)} ],   # double-encoded
//!   "params": [ {param_name: numpy_map | null} ],
//!   "shims":  [ [bytes] ]                              # empty on CPU
//! }
//! ```
//!
//! where `numpy_map` is srsly's numpy encoding — a plain msgpack map with
//! byte-string keys (NOT an ext type):
//!
//! ```text
//! { b"nd": true, b"type": "<f4", b"kind": "", b"shape": [nO, nI],
//!   b"data": <bin: raw C-contiguous little-endian payload> }
//! ```
//!
//! spaCy loads these blobs by building the graph from config and filling
//! dims/params by BFS position. We rebuild the graph directly: thinc composes
//! `Model.name` deterministically (`chain`: ">>".join, `concatenate`:
//! "|".join, `with_array`: "with_array(inner)", `residual`:
//! "residual(inner)") and walks nodes breadth-first, so each node's children
//! occupy a contiguous BFS slice and each child's blob name is exactly its
//! composed subtree name. Matching node names against their child slices
//! (with backtracking, trying both separators) reconstructs the tree
//! unambiguously for spaCy-generated graphs, including nested
//! chain(chain(...), ...) cases that the name string alone cannot express.

use crate::msgpack::{self, Value};
use crate::precompute::PrecomputableAffine;
use crate::{Error, Layer, Result};
use ndarray::Array2;

/// A raw numpy array as stored on the wire.
#[derive(Debug, Clone)]
pub struct NpyValue {
    /// numpy typestring, e.g. "<f4" (thinc dumps little-endian).
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// One serialized graph node.
#[derive(Debug, Clone)]
pub struct NodeBlob {
    pub name: String,
    pub dims: Vec<(String, Option<i64>)>,
    pub refs: Vec<(String, Option<usize>)>,
    pub attrs: Vec<(String, Value)>,
    pub params: Vec<(String, NpyValue)>,
}

#[derive(Debug, Clone)]
pub struct BlobModel {
    pub nodes: Vec<NodeBlob>,
}

fn dtype_itemsize(dtype: &str) -> Result<usize> {
    // numpy typestrings: byte-order char + type char + size, e.g. "<f4"
    let type_char = dtype.chars().find(|c| c.is_ascii_alphabetic());
    let size_str: String = dtype.chars().filter(|c| c.is_ascii_digit()).collect();
    let size: usize =
        size_str
            .parse()
            .map_err(|_| Error::Npy(format!("unparseable numpy dtype {dtype:?}")))?;
    let valid = matches!(type_char, Some('f' | 'i' | 'u' | 'b'));
    if !valid || size == 0 {
        return Err(Error::Npy(format!("unsupported numpy dtype {dtype:?}")));
    }
    Ok(size)
}

fn read_le_f64(data: &[u8], itemsize: usize, big_endian_type: bool) -> Result<f64> {
    if data.len() < itemsize {
        return Err(Error::Npy("truncated array payload".into()));
    }
    let src = &data[..itemsize];
    match (itemsize, big_endian_type) {
        (4, false) => Ok(f32::from_le_bytes([src[0], src[1], src[2], src[3]]) as f64),
        (4, true) => Ok(f32::from_be_bytes([src[0], src[1], src[2], src[3]]) as f64),
        (8, false) => Ok(f64::from_le_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ])),
        (8, true) => Ok(f64::from_be_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ])),
        (1, _) => Ok(src[0] as i8 as f64),
        (2, false) => Ok(i16::from_le_bytes([src[0], src[1]]) as f64),
        (2, true) => Ok(i16::from_be_bytes([src[0], src[1]]) as f64),
        _ => Err(Error::Npy("unsupported itemsize".into())),
    }
}

impl NpyValue {
    fn is_big_endian(&self) -> bool {
        self.dtype.starts_with('>')
    }

    fn itemsize(&self) -> Result<usize> {
        dtype_itemsize(&self.dtype)
    }

    fn check_len(&self) -> Result<usize> {
        let itemsize = self.itemsize()?;
        let n: usize = self.shape.iter().product();
        if self.data.len() != n * itemsize {
            return Err(Error::Npy(format!(
                "array payload size {} does not match shape {n:?} x dtype {}",
                self.data.len(),
                self.dtype
            )));
        }
        Ok(itemsize)
    }

    /// Flatten all elements to f32 (row-major / C order, little-endian).
    /// Wider float/int element types are narrowed via f64.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let itemsize = self.check_len()?;
        let mut out = Vec::with_capacity(self.data.len() / itemsize);
        let be = self.is_big_endian();
        for i in 0..self.data.len() / itemsize {
            let chunk = &self.data[i * itemsize..(i + 1) * itemsize];
            let v = match itemsize {
                4 if !be => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                4 => f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                _ => read_le_f64(chunk, itemsize, be)? as f32,
            };
            out.push(v);
        }
        Ok(out)
    }

    /// Interpret the payload as an (rows, cols) row-major f32 matrix.
    pub fn to_array2(&self) -> Result<Array2<f32>> {
        if self.shape.len() != 2 {
            return Err(Error::Npy(format!(
                "expected 2-d array, got shape {:?}",
                self.shape
            )));
        }
        let data = self.to_f32_vec()?;
        Array2::from_shape_vec((self.shape[0], self.shape[1]), data)
            .map_err(|e| Error::Npy(format!("shape mismatch: {e}")))
    }

    /// Reshape a >=1-d payload to (rows, cols) with rows*cols == size,
    /// C-order. Used for maxout W: serialized (nO, nP, nI) is read as
    /// (nO, nP*nI), and for precomputable_affine W: (nF, nO, nP, nI) as
    /// (nF*nO*nP, nI).
    pub fn to_array2_reshaped(&self, rows: usize, cols: usize) -> Result<Array2<f32>> {
        if self.shape.is_empty() {
            return Err(Error::Npy("cannot reshape scalar".into()));
        }
        let data = self.to_f32_vec()?;
        if rows * cols != data.len() {
            return Err(Error::Npy(format!(
                "reshape {rows}x{cols} does not match {} elements",
                data.len()
            )));
        }
        Array2::from_shape_vec((rows, cols), data)
            .map_err(|e| Error::Npy(format!("shape mismatch: {e}")))
    }
}

/// Extract srsly's numpy map encoding from a msgpack value. Returns None for
/// null params.
fn numpy_value(v: &Value) -> Option<NpyValue> {
    let dtype_of = |t: &Value| -> Option<String> {
        t.as_str().map(str::to_owned).or_else(|| {
            t.as_bytes()
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(str::to_owned)
        })
    };
    let nd = v.map_get_bytes(b"nd")?;
    if nd.as_bool() != Some(true) {
        // Scalar numpy ({b"nd": false}) — represent as shape [1].
        let dtype = dtype_of(v.map_get_bytes(b"type")?)?;
        let data = v.map_get_bytes(b"data")?.as_bytes()?.to_vec();
        return Some(NpyValue {
            dtype,
            shape: vec![1],
            data,
        });
    }
    let dtype = dtype_of(v.map_get_bytes(b"type")?)?;
    let shape: Vec<usize> = v
        .map_get_bytes(b"shape")?
        .as_array()?
        .iter()
        .map(|d| d.as_i64().unwrap_or(0).max(0) as usize)
        .collect();
    let data = v.map_get_bytes(b"data")?.as_bytes()?.to_vec();
    Some(NpyValue {
        dtype,
        shape,
        data,
    })
}

/// Decode the whole thinc model blob.
pub fn decode_model_bytes(bytes: &[u8]) -> Result<BlobModel> {
    let (value, consumed) = msgpack::decode(bytes)?;
    if consumed != bytes.len() {
        return Err(Error::BadModel(format!(
            "trailing bytes after msgpack value ({}/{})",
            consumed,
            bytes.len()
        )));
    }
    let entries = value
        .as_map()
        .ok_or_else(|| Error::BadModel("top-level blob is not a map".into()))?;

    let get_list = |key: &str| -> Result<&[Value]> {
        entries
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .and_then(|(_, v)| v.as_array())
            .ok_or_else(|| Error::BadModel(format!("blob missing key {key:?}")))
    };

    let nodes_in = get_list("nodes")?;
    let attrs_in = get_list("attrs")?;
    let params_in = get_list("params")?;
    let shims_in = get_list("shims")?;

    let mut nodes = Vec::with_capacity(nodes_in.len());
    for node in nodes_in {
        let map = node
            .as_map()
            .ok_or_else(|| Error::BadModel("node entry is not a map".into()))?;
        let name = map
            .iter()
            .find(|(k, _)| k.as_str() == Some("name"))
            .and_then(|(_, v)| v.as_str())
            .ok_or_else(|| Error::BadModel("node missing name".into()))?
            .to_owned();
        let mut dims = Vec::new();
        let mut refs = Vec::new();
        for (k, v) in map {
            match k.as_str() {
                Some("dims") => {
                    if let Some(entries) = v.as_map() {
                        for (dk, dv) in entries {
                            dims.push((dk.as_str().unwrap_or_default().to_owned(), dv.as_i64()));
                        }
                    }
                }
                Some("refs") => {
                    if let Some(entries) = v.as_map() {
                        for (rk, rv) in entries {
                            refs.push((
                                rk.as_str().unwrap_or_default().to_owned(),
                                rv.as_i64().map(|i| i as usize),
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        nodes.push(NodeBlob {
            name,
            dims,
            refs,
            attrs: Vec::new(),
            params: Vec::new(),
        });
    }
    if attrs_in.len() != nodes.len() || params_in.len() != nodes.len() {
        return Err(Error::BadModel("attrs/params length mismatch".into()));
    }

    for (i, attr_map) in attrs_in.iter().enumerate() {
        let map = attr_map
            .as_map()
            .ok_or_else(|| Error::BadModel("attr entry is not a map".into()))?;
        for (k, v) in map {
            let key = k.as_str().ok_or_else(|| {
                Error::BadModel(format!("attr key at node {i} is not a string"))
            })?;
            // Attr values are srsly.msgpack_dumps(value) -> bytes, i.e.
            // double-encoded. Raw bytes pass through as Bin.
            let decoded = match v.as_bytes() {
                Some(raw) => match msgpack::decode(raw) {
                    Ok((inner, _)) => inner,
                    Err(_) => Value::Bin(raw.to_vec()),
                },
                None => v.clone(),
            };
            nodes[i].attrs.push((key.to_owned(), decoded));
        }
    }

    for (i, param_map) in params_in.iter().enumerate() {
        let map = param_map
            .as_map()
            .ok_or_else(|| Error::BadModel("param entry is not a map".into()))?;
        for (k, v) in map {
            let key = k.as_str().ok_or_else(|| {
                Error::BadModel(format!("param key at node {i} is not a string"))
            })?;
            let arr = numpy_value(v)
                .ok_or_else(|| Error::BadModel(format!("param {key:?} at node {i} is null")))?;
            nodes[i].params.push((key.to_owned(), arr));
        }
    }

    // shims: must be empty lists for CPU-only models (we do not load shims).
    for (i, shim) in shims_in.iter().enumerate() {
        let items = shim.as_array().unwrap_or(&[]);
        if !items.is_empty() {
            return Err(Error::Unsupported(format!(
                "node {i} carries {} shim(s); GPU shims are not supported",
                items.len()
            )));
        }
    }

    Ok(BlobModel { nodes })
}

impl NodeBlob {
    pub fn attr_i64(&self, key: &str) -> Option<i64> {
        self.attrs.iter().find(|(k, _)| k == key)?.1.as_i64()
    }

    pub fn attr_f64(&self, key: &str) -> Option<f64> {
        self.attrs.iter().find(|(k, _)| k == key)?.1.as_f64()
    }

    pub fn attr_bool(&self, key: &str) -> Option<bool> {
        self.attrs.iter().find(|(k, _)| k == key)?.1.as_bool()
    }

    pub fn attr_str_list(&self, key: &str) -> Option<Vec<String>> {
        let v = &self.attrs.iter().find(|(k, _)| k == key)?.1;
        let items = v.as_array()?;
        Some(
            items
                .iter()
                .map(|s| s.as_str().unwrap_or_default().to_owned())
                .collect(),
        )
    }

    pub fn dim(&self, key: &str) -> Option<usize> {
        self.dims
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| *v)
            .map(|v| v.max(0) as usize)
    }

    pub fn param(&self, key: &str) -> Option<&NpyValue> {
        self.params.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    #[allow(dead_code)]
    pub fn has_param(&self, key: &str) -> bool {
        self.params.iter().any(|(k, _)| k == key)
    }
}

// ---------------------------------------------------------------------------
// Graph reconstruction from BFS node order + composed names
// ---------------------------------------------------------------------------
//
// thinc composes `Model.name` deterministically (`chain`: ">>".join,
// `concatenate`: "|".join, `with_array`: "with_array(inner)", `residual`:
// "residual(inner)") and serializes nodes breadth-first: node 0 is the root,
// and when node `pos` is popped from the BFS queue its children are appended
// at the tail, taking the next contiguous block of positions. A node's
// children therefore occupy consecutive slots whose start depends on every
// earlier node's child count — siblings interleave subtrees.
//
// Reconstruction: walk the (virtual) BFS queue, deciding each popped node's
// child count `k` with backtracking:
//   - leaf-form names (no top-level separators): k = 0,
//   - "with_array(inner)" / "residual(inner)": k = 1, and the child's blob
//     name must equal `inner`,
//   - spaCy TransitionModel root "parser_model": k = 3,
//   - composite names: k >= 2 such that joining the children blob names with
//     ">>" or "|" equals the node name.
// The first assignment whose final `next` lands exactly on len(nodes) wins;
// failures backtrack. Graphs referencing the same Model object twice (thinc
// dedupes those in walk()) cannot be rebuilt — this errors out, never
// mis-builds.


/// If `name` is `prefix(inner)` where the prefix's '(' is matched by the
/// final ')', return `inner`.
fn unwrap_name<'a>(name: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = name.strip_prefix(prefix)?.strip_suffix(')')?;
    // Depth 1 accounts for the prefix '('; the stripped suffix ')' closes it.
    // If `rest` itself closes the paren early, the match is wrong.
    let mut depth = 1i32;
    for c in rest.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return None;
        }
    }
    if depth == 1 {
        Some(rest)
    } else {
        None
    }
}

/// True if the name has no top-level chain/concat separators.
fn is_leaf_form(name: &str) -> bool {
    let mut depth = 0usize;
    let chars: Vec<char> = name.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '|' if depth == 0 => return false,
            '>' if depth == 0 => {
                let prev = if i > 0 { chars[i - 1] } else { ' ' };
                let next = chars.get(i + 1).copied().unwrap_or(' ');
                if prev == '>' || next == '>' {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Build the layers for `queue` (BFS positions, in pop order) whose children
/// slots begin at `next`. Returns one layer per queue entry plus the final
/// slot pointer.
fn build_queue(
    blob: &BlobModel,
    queue: &[usize],
    next: usize,
) -> Result<(Vec<Layer>, usize)> {
    if queue.is_empty() {
        return Ok((Vec::new(), next));
    }
    let pos = queue[0];
    let info = &blob.nodes[pos];
    let name = info.name.as_str();
    let rest = &queue[1..];

    // thinc `tuplify` ("tuple(" + ", ".join(child names) + ")"): run every
    // child on the same input and join the outputs into a tuple (spaCy's
    // EntityLinker.v2 graph roots its chain with
    // `tuple(chain(tok2vec, list2ragged), span_maker)`).
    if let Some(inner) = unwrap_name(name, "tuple(") {
        let max_k = blob.nodes.len().saturating_sub(next).min(16);
        for k in 2..=max_k {
            if next + k > blob.nodes.len() {
                break;
            }
            if join_blob_names(&blob.nodes[next..next + k], ", ") != inner {
                continue;
            }
            let child_slots: Vec<usize> = (next..next + k).collect();
            let mut deeper_queue = rest.to_vec();
            deeper_queue.extend_from_slice(&child_slots);
            let (mut layers, next2) = match build_queue(blob, &deeper_queue, next + k) {
                Ok(r) => r,
                Err(_) => continue,
            };
            if layers.len() < k {
                continue;
            }
            let children = layers.split_off(layers.len() - k);
            layers.insert(0, Layer::Tuple(children));
            return Ok((layers, next2));
        }
    }

    // Single-child wrappers: the child occupies slot `next` and is popped
    // after `rest` (BFS tail), so its layer comes back as the deeper call's
    // last entry.
    for (prefix, wrap) in [("with_array(", 0usize), ("residual(", 1usize), ("with_getitem(", 2usize)] {
        if let Some(inner) = unwrap_name(name, prefix) {
            if next >= blob.nodes.len() || blob.nodes[next].name != inner {
                return Err(Error::BadModel(format!(
                    "wrapper {name:?} child mismatch at slot {next}"
                )));
            }
            let mut deeper_queue = rest.to_vec();
            deeper_queue.push(next);
            let (mut layers, next2) = build_queue(blob, &deeper_queue, next + 1)?;
            let child = layers.pop().ok_or_else(|| {
                Error::BadModel("wrapper child build failed".into())
            })?;
            let layer = match wrap {
                0 => {
                    let pad = info.attr_i64("pad").unwrap_or(0).max(0) as usize;
                    Layer::WithArray {
                        inner: Box::new(child),
                        pad,
                    }
                }
                1 => Layer::Residual(Box::new(child)),
                _ => Layer::WithGetItem {
                    // attrs {"idx": int} (thinc with_getitem.v1); spancat
                    // roots use 0 (the docs side of the (docs, spans) tuple)
                    idx: info.attr_i64("idx").unwrap_or(0).max(0) as usize,
                    inner: Box::new(child),
                },
            };
            layers.insert(0, layer);
            return Ok((layers, next2));
        }
    }

    // spacy-curated-transformers `LastTransformerLayerListener.v1`
    // (en_core_web_trf et al.): custom-named SINGLE-CHILD wrappers — the
    // listener's subtree (with_ragged_last_layer -> reduce_mean) occupies
    // the following slots, so each of these must consume its child slot to
    // keep the siblings' slot pointers aligned. Inference semantics for
    // both: passthrough for the shared upstream tensor fed by the pipeline
    // seam (the pooling subtree is a no-op consumer at inference).
    if name == "last_transformer_layer_listener" || name == "with_ragged_last_layer" {
        let mut deeper_queue = rest.to_vec();
        deeper_queue.push(next);
        let (mut layers, next2) = build_queue(blob, &deeper_queue, next + 1)?;
        layers.pop();
        layers.insert(0, Layer::Nop);
        return Ok((layers, next2));
    }

    // spaCy TransitionModel root: [tok2vec chain, precomputable_affine, upper?]
    if name == "parser_model" {
        let child_slots: Vec<usize> = (next..next + 3).collect();
        let mut deeper_queue = rest.to_vec();
        deeper_queue.extend_from_slice(&child_slots);
        let (mut layers, next2) = build_queue(blob, &deeper_queue, next + 3)?;
        let mut children = layers.split_off(layers.len().saturating_sub(3));
        if children.len() != 3 {
            return Err(Error::BadModel("parser_model child build failed".into()));
        }
        let lower = match children.remove(1) {
            Layer::ParserModel { lower, .. } => *lower,
            _ => {
                return Err(Error::BadModel(
                    "parser lower node must be precomputable_affine".into(),
                ))
            }
        };
        let upper = children.pop();
        let tok2vec = children.pop();
        layers.insert(
            0,
            Layer::ParserModel {
                tok2vec: Box::new(tok2vec.expect("tok2vec child")),
                lower: Box::new(lower),
                upper: upper.map(Box::new),
            },
        );
        return Ok((layers, next2));
    }

    // Leaf-form names have no children.
    if is_leaf_form(name) {
        let (mut layers, next2) = build_queue(blob, rest, next)?;
        layers.insert(0, build_leaf(info)?);
        return Ok((layers, next2));
    }

    // Composites: choose k and separator so the children blob names join to
    // the node name, then recurse (deeper failures backtrack to other k/sep).
    let max_k = blob.nodes.len().saturating_sub(next).min(64);
    for k in 2..=max_k {
        if next + k > blob.nodes.len() {
            break;
        }
        for sep in [">>", "|"] {
            if join_blob_names(&blob.nodes[next..next + k], sep) != name {
                continue;
            }
            let child_slots: Vec<usize> = (next..next + k).collect();
            // Children are appended to the queue tail: rest then children.
            // The deeper call returns their layers as the tail entries.
            let mut deeper_queue = rest.to_vec();
            deeper_queue.extend_from_slice(&child_slots);
            let (mut layers, next2) = match build_queue(blob, &deeper_queue, next + k) {
                Ok(r) => r,
                Err(_) => continue,
            };
            if layers.len() < k {
                continue;
            }
            let mut children = layers.split_off(layers.len() - k);
            let layer = if sep == ">>" {
                fixup_ints_getitem(&mut children);
                Layer::Chain(children)
            } else {
                Layer::Concat(children)
            };
            layers.insert(0, layer);
            return Ok((layers, next2));
        }
    }

    Err(Error::BadModel(format!(
        "cannot reconstruct node {pos} ({name:?}) at slot {next}"
    )))
}

/// Rebuild the whole layer graph from a decoded blob.
pub(crate) fn build_graph(blob: &BlobModel) -> Result<Layer> {
    if blob.nodes.is_empty() {
        return Err(Error::BadModel("blob has no nodes".into()));
    }
    let (layers, next) = build_queue(blob, &[0], 1)?;
    if next != blob.nodes.len() {
        return Err(Error::BadModel(format!(
            "graph reconstruction consumed {next} of {} nodes",
            blob.nodes.len()
        )));
    }
    layers
        .into_iter()
        .next()
        .ok_or_else(|| Error::BadModel("empty graph".into()))
}

fn join_blob_names(nodes: &[NodeBlob], sep: &str) -> String {
    nodes
        .iter()
        .map(|n| n.name.as_str())
        .collect::<Vec<_>>()
        .join(sep)
}

/// thinc serializes HashEmbed(column=...) as
/// chain(ints_getitem((slice, column)), hashembed), but the getitem index
/// attr is not msgpack-serializable so it lands in the blob empty. Recover
/// the column from the sibling hashembed node after building a chain.
fn fixup_ints_getitem(layers: &mut [Layer]) {
    if layers.len() == 2 {
        let col = match (&layers[0], &layers[1]) {
            (
                Layer::IntsGetItem { column: None },
                Layer::HashEmbed {
                    column: Some(c), ..
                },
            ) => Some(*c),
            _ => None,
        };
        if let Some(c) = col {
            if let Layer::IntsGetItem { column } = &mut layers[0] {
                *column = Some(c);
            }
        }
    }
}


/// Build a leaf layer from its blob node (attrs + params).
fn build_leaf(info: &NodeBlob) -> Result<Layer> {
    let params = |key: &str| -> Result<&NpyValue> {
        info.param(key)
            .ok_or_else(|| Error::BadModel(format!("node {:?} missing param {key:?}", info.name)))
    };
    match info.name.as_str() {
        "extract_features" => Ok(Layer::ExtractFeatures {
            columns: info.attr_str_list("columns").unwrap_or_default(),
        }),
        // spaCy span_maker (ml/models/entity_linker.py): produces the
        // per-entity (start, end) token table from doc.ents + doc.sents with
        // the attrs["n_sents"] window. It reads Doc objects, so its forward
        // cannot run over raw feature ids — the pipeline seam precomputes
        // the table and normalizes the loaded graph to the spancat
        // (docs, spans) tuple shape (see spacy-pipeline entity_linker).
        "span_maker" => Ok(Layer::SpanMaker {
            n_sents: info.attr_i64("n_sents").unwrap_or(0).max(0) as usize,
        }),
        "list2ragged" => Ok(Layer::List2Ragged),
        "ragged2list" => Ok(Layer::Ragged2List),
        "list2array" => Ok(Layer::List2Array),
        "noop" => Ok(Layer::Nop),
        "tok2vec-listener" => Ok(Layer::Nop),
        "dropout" => Ok(Layer::Dropout {
            rate: info.attr_f64("dropout_rate").unwrap_or(0.0) as f32,
        }),
        "ints-getitem" | "floats-getitem" | "array-getitem" => {
            // The numpy-style index attr is not serializable, so thinc drops
            // it; the column is recovered from the sibling HashEmbed via
            // `fixup_ints_getitem`.
            Ok(Layer::IntsGetItem { column: None })
        }
        "expand_window" => Ok(Layer::ExpandWindow {
            window_size: info.attr_i64("window_size").unwrap_or(1).max(0) as usize,
        }),
        "hashembed" => {
            let table = params("E")?.to_array2()?;
            let seed = info
                .attr_i64("seed")
                .ok_or_else(|| Error::BadModel("hashembed node missing seed attr".into()))?;
            let rows = info.dim("nV").unwrap_or(table.nrows());
            let width = info.dim("nO").unwrap_or(table.ncols());
            Ok(Layer::HashEmbed {
                rows,
                width,
                seed: seed as u32,
                table,
                column: info.attr_i64("column").map(|c| c.max(0) as usize),
            })
        }
        "maxout" => {
            let w_raw = params("W")?;
            let b_raw = params("b")?;
            let n_o = info
                .dim("nO")
                .ok_or_else(|| Error::BadModel("maxout node missing nO dim".into()))?;
            let n_i = info
                .dim("nI")
                .ok_or_else(|| Error::BadModel("maxout node missing nI dim".into()))?;
            let pieces = info.dim("nP").unwrap_or(1).max(1);
            // W is stored (nO, nP, nI); keep the C-order (nO, nP*nI) layout.
            let w = w_raw.to_array2_reshaped(n_o, pieces * n_i)?;
            let b = b_raw.to_f32_vec()?;
            if b.len() != n_o * pieces {
                return Err(Error::BadModel(format!(
                    "maxout bias length {} != nO*nP {}",
                    b.len(),
                    n_o * pieces
                )));
            }
            Ok(Layer::Maxout {
                w,
                b,
                nO: n_o,
                nI: n_i,
                pieces,
                window: 1,
            })
        }
        "layernorm" => Ok(Layer::LayerNorm {
            gaussian_w: params("G")?.to_f32_vec()?,
            gaussian_b: params("b")?.to_f32_vec()?,
        }),
        "linear" => {
            let w = params("W")?.to_array2()?;
            let b = params("b")?.to_f32_vec()?;
            Ok(Layer::Linear { w, b })
        }
        "static_vectors" => {
            // spaCy `spacy/ml/staticvectors.py::StaticVectors`: params W
            // (nO, nM), dims {nO, nM}, attrs {key_attr, dropout_rate}. The
            // vectors table is runtime state (docs[0].vocab.vectors), so it
            // is hydrated after load via `Layer::set_static_vectors`.
            let w = params("W")?.to_array2()?;
            Ok(Layer::StaticVectors {
                nO: info.dim("nO").unwrap_or(w.nrows()),
                nM: info.dim("nM").unwrap_or(w.ncols()),
                w,
                vectors: None,
                orth_column: None,
            })
        }
        "softmax" => Ok(Layer::Softmax {
            w: params("W")?.to_array2()?,
            b: params("b")?.to_f32_vec()?,
            normalize: info.attr_bool("softmax_normalize").unwrap_or(true),
            temperature: info.attr_f64("softmax_temperature").unwrap_or(1.0) as f32,
        }),
        // thinc Logistic.v1 / sigmoid_activation (no params)
        "logistic" | "sigmoid_activation" => Ok(Layer::Logistic),
        // thinc pooling layers (no params)
        "reduce_first" => Ok(Layer::ReduceFirst),
        "reduce_last" => Ok(Layer::ReduceLast),
        "reduce_mean" => Ok(Layer::ReduceMean),
        "reduce_max" => Ok(Layer::ReduceMax),
        // spaCy spacy/ml/extract_spans.py (no params)
        "extract_spans" => Ok(Layer::ExtractSpans),
        // spaCy span_finder flattener() — Model("Flattener", ...)
        "Flattener" => Ok(Layer::Flattener),
        "precomputable_affine" => {
            let w_raw = params("W")?;
            let n_i = info
                .dim("nI")
                .ok_or_else(|| Error::BadModel("precomputable_affine missing nI dim".into()))?;
            let n_f = info.dim("nF").unwrap_or(1).max(1);
            let n_o = info.dim("nO").unwrap_or(1).max(1);
            let n_p = info.dim("nP").unwrap_or(1).max(1);
            let w = w_raw.to_array2_reshaped(n_f * n_o * n_p, n_i)?;
            let b = params("b")?.to_f32_vec()?;
            let pad = params("pad")?.to_f32_vec()?;
            if b.len() != n_o * n_p || pad.len() != n_f * n_o * n_p {
                return Err(Error::BadModel(
                    "precomputable_affine b/pad shape mismatch".into(),
                ));
            }
            // Only reachable as a parser_model child; the parser_model branch
            // unwraps the PrecomputableAffine out of this placeholder root.
            Ok(Layer::ParserModel {
                tok2vec: Box::new(Layer::Nop),
                lower: Box::new(PrecomputableAffine {
                    w,
                    b,
                    pad,
                    n_f,
                    n_o,
                    n_p,
                    n_i,
                }),
                upper: None,
            })
        }
        other => Err(Error::Unsupported(format!(
            "unsupported leaf layer in blob: {other:?} (attrs: {:?})",
            info.attrs.iter().map(|(k, _)| k).collect::<Vec<_>>()
        ))),
    }
}
