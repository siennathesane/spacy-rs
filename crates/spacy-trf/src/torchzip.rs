//! Minimal reader for `torch.save` (PyTorchShim `state`) payloads: a ZIP
//! container whose `data.pkl` pickle references raw storage files
//! (`data/<key>`). Supports exactly the subset of the pickle VM that
//! `torch.save(state_dict)` emits (protocol 2+): a dict of
//! `str -> _rebuild_tensor_v2(persistent storage, offset, size, stride, ...)`.
//!
//! Reference: Python `Lib/pickletools.py` opcode table;
//! `torch/serialization.py` `persistent_id` ->
//! `('storage', storage_type, key, location, numel)`.

use std::collections::HashMap;
use std::io::Read;
use std::cell::RefCell;
use std::rc::Rc;

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // variants kept for completeness; only F32 occurs in the blob
pub enum StorageDType {
    F32,
    F64,
    F16,
    I64,
    I32,
    Bool,
    U8,
}

/// A tensor reconstructed from the pickle: a shape/stride view into a raw
/// little-endian storage file inside the zip.
#[derive(Debug, Clone)]
struct TensorRef {
    dtype: StorageDType,
    key: String,
    storage_offset: usize,
    size: Vec<usize>,
    stride: Vec<usize>,
}

/// A dense f32 tensor with its state-dict key.
#[derive(Debug, Clone)]
pub struct TorchTensor {
    pub name: String,
    pub shape: Vec<usize>,
    /// Row-major f32 payload, `shape.len()`-dimensional.
    pub data: Vec<f32>,
}

/// Load every f32 tensor of a `torch.save`-serialized state dict, in pickle
/// (insertion) order. Other dtypes are reported as `Error::Unsupported`
/// (the curated RoBERTa blob is f32-only).
pub fn load_state_dict(zip_bytes: &[u8]) -> Result<Vec<TorchTensor>> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(zip_bytes))
        .map_err(|e| Error::TorchZip(e.to_string()))?;

    let mut pkl_name = None;
    for i in 0..archive.len() {
        // zip 9: name() is fallible (encoding validation); a bad name in a
        // torch archive is a corrupt-archive condition.
        let name = archive
            .by_index(i)
            .map_err(|e| Error::TorchZip(e.to_string()))?
            .name()
            .map_err(|e| Error::TorchZip(format!("entry {i} name: {e}")))?
            .to_string();
        if name.ends_with("data.pkl") {
            pkl_name = Some(name);
            break;
        }
    }
    let pkl_name = pkl_name.ok_or_else(|| Error::TorchZip("no data.pkl in torch zip".into()))?;
    let mut pkl = Vec::new();
    archive
        .by_name(&pkl_name)
        .map_err(|e| Error::TorchZip(e.to_string()))?
        .read_to_end(&mut pkl)?;

    let refs = PickleVm::new(&pkl).run_state_dict()?;
    let mut out = Vec::with_capacity(refs.len());
    for (name, tref) in &refs {
        let data = read_tensor(&mut archive, tref)?;
        out.push(TorchTensor {
            name: name.clone(),
            shape: tref.size.clone(),
            data,
        });
    }
    Ok(out)
}

fn find_storage_file<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    key: &str,
) -> Result<Vec<u8>> {
    let suffix = format!("data/{key}");
    for i in 0..archive.len() {
        let mut f = archive.by_index(i).map_err(|e| Error::TorchZip(e.to_string()))?;
        if f.name().map_err(|e| Error::TorchZip(format!("entry {i} name: {e}")))?.ends_with(&suffix) {
            let mut buf = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut buf)?;
            return Ok(buf);
        }
    }
    Err(Error::TorchZip(format!(
        "storage file data/{key} not found in zip"
    )))
}

fn read_tensor<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    t: &TensorRef,
) -> Result<Vec<f32>> {
    if t.dtype != StorageDType::F32 {
        return Err(Error::Unsupported(format!(
            "torch storage dtype {:?} is not supported (only float32)",
            t.dtype
        )));
    }
    let raw = find_storage_file(archive, &t.key)?;
    let n_elements: usize = if t.size.is_empty() {
        1
    } else {
        t.size.iter().product()
    };
    let mut out = vec![0f32; n_elements];
    let ndim = t.size.len();
    let mut idx = vec![0usize; ndim];
    for (linear, cell) in out.iter_mut().enumerate() {
        let mut off = t.storage_offset;
        for d in 0..ndim {
            off += idx[d] * t.stride[d];
        }
        let b = off * 4;
        if b + 4 > raw.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![raw.len()],
                got: vec![b + 4],
            });
        }
        *cell = f32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
        if linear + 1 >= n_elements {
            break;
        }
        // odometer increment over `size` (last dim fastest)
        let mut carry = true;
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < t.size[d] {
                carry = false;
                break;
            }
            idx[d] = 0;
        }
        if carry {
            return Err(Error::BadModel(
                "tensor size/stride do not cover the element count".into(),
            ));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// pickle VM
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
#[allow(dead_code)] // Bool/Tuple variants model the full pickle surface
enum Val {
    None,
    Int(i64),
    Str(String),
    Bytes(Vec<u8>),
    Bool(bool),
    Tuple(Vec<Rc<Val>>),
    List(Rc<RefCell<Vec<Rc<Val>>>>),
    Dict(Rc<RefCell<Vec<(Rc<Val>, Rc<Val>)>>>),
    Global(String, String),
    /// Result of BINPERSID + `_rebuild_tensor_v2`: a strided view of one
    /// storage file.
    Storage(TensorRef),
}

fn kind_of(v: &Val) -> &'static str {
    match v {
        Val::None => "None",
        Val::Int(_) => "int",
        Val::Str(_) => "str",
        Val::Bytes(_) => "bytes",
        Val::Bool(_) => "bool",
        Val::Tuple(_) => "tuple",
        Val::List(_) => "list",
        Val::Dict(_) => "dict",
        Val::Global(_, _) => "global",
        Val::Storage(_) => "storage",
    }
}

fn dtype_of_storage_global(name: &str) -> Result<StorageDType> {
    match name {
        "FloatStorage" => Ok(StorageDType::F32),
        "DoubleStorage" => Ok(StorageDType::F64),
        "HalfStorage" => Ok(StorageDType::F16),
        "LongStorage" => Ok(StorageDType::I64),
        "IntStorage" => Ok(StorageDType::I32),
        "BoolStorage" => Ok(StorageDType::Bool),
        "ByteStorage" => Ok(StorageDType::U8),
        other => Err(Error::Unsupported(format!("torch storage type {other}"))),
    }
}

fn val_string(v: &Val, what: &str) -> Result<String> {
    match v {
        Val::Str(s) => Ok(s.clone()),
        Val::Bytes(b) => Ok(String::from_utf8_lossy(b).into_owned()),
        other => Err(Error::Pickle(format!("{what} {:?}", kind_of(other)))),
    }
}

struct PickleVm<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Rc<Val>>,
    /// MARK positions nest (dict of tuples of tuples ...), so keep a stack.
    marks: Vec<usize>,
    memo: HashMap<u64, Rc<Val>>,
}

impl<'a> PickleVm<'a> {
    fn new(data: &'a [u8]) -> Self {
        PickleVm {
            data,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
        }
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| Error::Pickle("truncated pickle".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(Error::Pickle("truncated pickle".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u16le(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn u32le(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64le(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }

    fn i32le(&mut self) -> Result<i32> {
        Ok(self.u32le()? as i32)
    }

    fn mark_index(&mut self) -> Result<usize> {
        self.marks
            .pop()
            .ok_or_else(|| Error::Pickle("container op without a MARK".into()))
    }

    /// Run the VM; the final STOP value must be the state dict itself.
    fn run_state_dict(&mut self) -> Result<Vec<(String, TensorRef)>> {
        let root = self.run()?;
        let entries = match &*root {
            Val::Dict(pairs) => pairs.borrow().clone(),
            other => {
                return Err(Error::Pickle(format!(
                    "state dict root is {}",
                    kind_of(other)
                )))
            }
        };
        let mut out = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            let name = val_string(&k, "state dict key")?;
            let tref = match &*v {
                Val::Storage(t) => t.clone(),
                other => {
                    return Err(Error::Pickle(format!(
                        "value for {name} is {} (expected rebuilt tensor)",
                        kind_of(other)
                    )))
                }
            };
            out.push((name, tref));
        }
        Ok(out)
    }

    fn run(&mut self) -> Result<Rc<Val>> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?; // PROTO
                }
                0x95 => {
                    self.u64le()?; // FRAME
                }
                0x28 => {
                    // MARK
                    self.marks.push(self.stack.len());
                }
                0x74 => {
                    // TUPLE
                    let m = self.mark_index()?;
                    let items: Vec<Rc<Val>> = self.stack.drain(m..).collect();
                    self.stack.push(Rc::new(Val::Tuple(items)));
                }
                0x85 => {
                    // TUPLE1
                    let a = self.pop()?;
                    self.stack.push(Rc::new(Val::Tuple(vec![a])));
                }
                0x86 => {
                    // TUPLE2
                    let (b, a) = self.pop2()?;
                    self.stack.push(Rc::new(Val::Tuple(vec![a, b])));
                }
                0x87 => {
                    // TUPLE3
                    let (c, b, a) = self.pop3()?;
                    self.stack.push(Rc::new(Val::Tuple(vec![a, b, c])));
                }
                0x29 => self.stack.push(Rc::new(Val::Tuple(Vec::new()))), // EMPTY_TUPLE
                0x7d => {
                    // EMPTY_DICT: containers are memoized before SETITEMS
                    // fills them, so they need interior mutability.
                    self.stack
                        .push(Rc::new(Val::Dict(Rc::new(RefCell::new(Vec::new())))))
                }
                0x5d => {
                    // EMPTY_LIST
                    self.stack
                        .push(Rc::new(Val::List(Rc::new(RefCell::new(Vec::new())))))
                }
                0x4e => self.stack.push(Rc::new(Val::None)),             // NONE
                0x88 => self.stack.push(Rc::new(Val::Bool(true))),       // NEWTRUE
                0x89 => self.stack.push(Rc::new(Val::Bool(false))),      // NEWFALSE
                0x4b => {
                    let v = self.u8()?;
                    self.stack.push(Rc::new(Val::Int(v as i64)));
                }
                0x4d => {
                    let v = self.u16le()?;
                    self.stack.push(Rc::new(Val::Int(v as i64)));
                }
                0x4a => {
                    let v = self.i32le()?;
                    self.stack.push(Rc::new(Val::Int(v as i64)));
                }
                0x8a => {
                    // LONG1
                    let n = self.u8()? as usize;
                    let s = self.take(n)?;
                    self.stack.push(Rc::new(Val::Int(le_signed_i64(s))));
                }
                0x8b => {
                    // LONG4
                    let n = self.u32le()? as usize;
                    let s = self.take(n)?;
                    self.stack.push(Rc::new(Val::Int(le_signed_i64(s))));
                }
                0x68 => {
                    // BINGET 'h'
                    let id = self.u8()? as u64;
                    let v = self
                        .memo
                        .get(&id)
                        .cloned()
                        .ok_or_else(|| Error::Pickle(format!("empty memo slot {id}")))?;
                    self.stack.push(v);
                }
                0x6a => {
                    // LONG_BINGET 'j'
                    let id = self.u32le()? as u64;
                    let v = self
                        .memo
                        .get(&id)
                        .cloned()
                        .ok_or_else(|| Error::Pickle(format!("empty memo slot {id}")))?;
                    self.stack.push(v);
                }
                0x70 => {
                    // PUT 'p' (proto 0/1)
                    self.line()?;
                }
                0x71 => {
                    // BINPUT
                    let id = self.u8()? as u64;
                    let v = self.last()?.clone();
                    self.memo.insert(id, v);
                }
                0x72 => {
                    // LONG_BINPUT
                    let id = self.u32le()? as u64;
                    let v = self.last()?.clone();
                    self.memo.insert(id, v);
                }
                0x94 => {
                    // MEMOIZE
                    let id = self.memo.len() as u64 + 1;
                    let v = self.last()?.clone();
                    self.memo.insert(id, v);
                }
                0x63 => {
                    // GLOBAL: module\n name\n
                    let module = self.line()?;
                    let name = self.line()?;
                    self.stack.push(Rc::new(Val::Global(module, name)));
                }
                0x93 => {
                    // STACK_GLOBAL
                    let name = self.pop()?;
                    let module = self.pop()?;
                    let name = val_string(&name, "STACK_GLOBAL name")?;
                    let module = val_string(&module, "STACK_GLOBAL module")?;
                    self.stack.push(Rc::new(Val::Global(module, name)));
                }
                0x51 => {
                    // BINPERSID
                    let pid = self.pop()?;
                    let v = self.persistent_load(&pid)?;
                    self.stack.push(v);
                }
                0x58 => {
                    // BINUNICODE
                    let n = self.u32le()? as usize;
                    let s = self.take(n)?;
                    self.stack
                        .push(Rc::new(Val::Str(String::from_utf8_lossy(s).into_owned())));
                }
                0x8c => {
                    // SHORT_BINUNICODE
                    let n = self.u8()? as usize;
                    let s = self.take(n)?;
                    self.stack
                        .push(Rc::new(Val::Str(String::from_utf8_lossy(s).into_owned())));
                }
                0x8d => {
                    // BINUNICODE8
                    let n = self.u64le()? as usize;
                    let s = self.take(n)?;
                    self.stack
                        .push(Rc::new(Val::Str(String::from_utf8_lossy(s).into_owned())));
                }
                0x55 => {
                    // SHORT_BINSTRING (py2 str)
                    let n = self.u8()? as usize;
                    let s = self.take(n)?;
                    self.stack
                        .push(Rc::new(Val::Str(String::from_utf8_lossy(s).into_owned())));
                }
                0x42 => {
                    // SHORT_BINBYTES
                    let n = self.u8()? as usize;
                    let s = self.take(n)?.to_vec();
                    self.stack.push(Rc::new(Val::Bytes(s)));
                }
                0x43 => {
                    // BINBYTES
                    let n = self.u32le()? as usize;
                    let s = self.take(n)?.to_vec();
                    self.stack.push(Rc::new(Val::Bytes(s)));
                }
                0x52 => {
                    // REDUCE
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let v = self.reduce(&func, &args)?;
                    self.stack.push(v);
                }
                0x62 => {
                    // BUILD: stack is (obj, state); the state applies to the
                    // object and the object stays on the stack.
                    let _state = self.pop()?;
                    let obj = self.pop()?;
                    self.stack.push(obj);
                }
                0x75 => {
                    // SETITEMS
                    let m = self.mark_index()?;
                    let items: Vec<Rc<Val>> = self.stack.drain(m..).collect();
                    let obj = self.stack.last().ok_or_else(|| Error::Pickle("empty stack".into()))?;
                    match &**obj {
                        Val::Dict(_) | Val::List(_) => {}
                        other => {
                            return Err(Error::Pickle(format!(
                                "SETITEMS on {}",
                                kind_of(other)
                            )))
                        }
                    }
                    let obj = self.stack.last().unwrap();
                    match &**obj {
                        Val::Dict(pairs) => {
                            for c in items.chunks(2) {
                                if let [k, v] = c {
                                    pairs.borrow_mut().push((k.clone(), v.clone()));
                                }
                            }
                        }
                        Val::List(items_list) => items_list.borrow_mut().extend(items),
                        _ => unreachable!(),
                    }
                }
                0x73 => {
                    // SETITEM
                    let (v, k) = self.pop2()?;
                    let obj = self.stack.last().ok_or_else(|| Error::Pickle("empty stack".into()))?;
                    if !matches!(&**obj, Val::Dict(_)) {
                        return Err(Error::Pickle("SETITEM on non-dict".into()));
                    }
                    let obj = self.stack.last().unwrap();
                    if let Val::Dict(pairs) = &**obj {
                        pairs.borrow_mut().push((k, v));
                    }
                }
                0x61 => {
                    // APPEND
                    let v = self.pop()?;
                    let obj = self.stack.last().ok_or_else(|| Error::Pickle("empty stack".into()))?;
                    if !matches!(&**obj, Val::List(_)) {
                        return Err(Error::Pickle("APPEND on non-list".into()));
                    }
                    let obj = self.stack.last().unwrap();
                    if let Val::List(items) = &**obj {
                        items.borrow_mut().push(v);
                    }
                }
                0x65 => {
                    // APPENDS
                    let m = self.mark_index()?;
                    let items: Vec<Rc<Val>> = self.stack.drain(m..).collect();
                    let obj = self.stack.last().ok_or_else(|| Error::Pickle("empty stack".into()))?;
                    if !matches!(&**obj, Val::List(_)) {
                        return Err(Error::Pickle("APPENDS on non-list".into()));
                    }
                    let obj = self.stack.last().unwrap();
                    if let Val::List(items_list) = &**obj {
                        items_list.borrow_mut().extend(items);
                    }
                }
                // LIST / DICT (proto 0)
                0x6c => self
                    .stack
                    .push(Rc::new(Val::List(Rc::new(RefCell::new(Vec::new()))))),
                0x64 => self
                    .stack
                    .push(Rc::new(Val::Dict(Rc::new(RefCell::new(Vec::new()))))),
                0x54 => {
                    // UTF8STRING (rare)
                    let n = self.u32le()? as usize;
                    let s = self.take(n)?;
                    self.stack
                        .push(Rc::new(Val::Str(String::from_utf8_lossy(s).into_owned())));
                }
                0x2e => {
                    // STOP
                    return self
                        .stack
                        .pop()
                        .ok_or_else(|| Error::Pickle("empty stack at STOP".into()));
                }
                other => {
                    return Err(Error::Pickle(format!(
                        "unsupported pickle opcode 0x{other:02x} at offset {}",
                        self.pos - 1
                    )));
                }
            }
        }
    }

    fn pop(&mut self) -> Result<Rc<Val>> {
        self.stack
            .pop()
            .ok_or_else(|| Error::Pickle("empty pickle stack".into()))
    }

    fn pop2(&mut self) -> Result<(Rc<Val>, Rc<Val>)> {
        let b = self.pop()?;
        let a = self.pop()?;
        Ok((b, a))
    }

    fn pop3(&mut self) -> Result<(Rc<Val>, Rc<Val>, Rc<Val>)> {
        let c = self.pop()?;
        let (b, a) = self.pop2()?;
        Ok((c, b, a))
    }

    fn last(&self) -> Result<&Rc<Val>> {
        self.stack
            .last()
            .ok_or_else(|| Error::Pickle("empty pickle stack".into()))
    }

    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err(Error::Pickle("unterminated pickle line".into()));
        }
        let s = String::from_utf8_lossy(&self.data[start..self.pos]).into_owned();
        self.pos += 1; // consume \n
        Ok(s)
    }

    /// `persistent_load(pid)`: pid is `('storage', storage_type, key, location, numel)`.
    fn persistent_load(&mut self, pid: &Rc<Val>) -> Result<Rc<Val>> {
        let items = match &**pid {
            Val::Tuple(items) if !items.is_empty() => items,
            other => {
                return Err(Error::Pickle(format!(
                    "persistent id is {}",
                    kind_of(other)
                )))
            }
        };
        let tag = val_string(&items[0], "pid tag")?;
        if tag != "storage" {
            return Err(Error::Unsupported(format!(
                "persistent id tag {tag} is not 'storage'"
            )));
        }
        let dtype = match items.get(1).map(|v| &**v) {
            Some(Val::Global(_, name)) => dtype_of_storage_global(name)?,
            Some(v) => dtype_of_storage_global(&val_string(v, "pid storage type")?)?,
            None => return Err(Error::Pickle("pid missing storage type".into())),
        };
        let key = items
            .get(2)
            .map(|v| val_string(v, "pid key"))
            .transpose()?
            .unwrap_or_default();
        Ok(Rc::new(Val::Storage(TensorRef {
            dtype,
            key,
            storage_offset: 0,
            size: vec![],
            stride: vec![],
        })))
    }

    /// REDUCE over the callables torch emits for state dicts.
    fn reduce(&mut self, func: &Rc<Val>, args: &Rc<Val>) -> Result<Rc<Val>> {
        let (module, name) = match &**func {
            Val::Global(m, n) => (m.clone(), n.clone()),
            other => {
                return Err(Error::Pickle(format!(
                    "REDUCE callable is {}",
                    kind_of(other)
                )))
            }
        };
        let items = match &**args {
            Val::Tuple(items) => items,
            other => {
                return Err(Error::Pickle(format!(
                    "REDUCE args are {}",
                    kind_of(other)
                )))
            }
        };
        if module == "collections" && name == "OrderedDict" {
            return Ok(Rc::new(Val::Dict(Rc::new(RefCell::new(Vec::new())))));
        }
        if module == "torch._utils"
            && matches!(name.as_str(), "_rebuild_tensor_v2" | "_rebuild_tensor_v3" | "_rebuild_tensor")
        {
            // (storage, storage_offset, size, stride, requires_grad, backwards_hooks[, dtype, meta])
            let storage = match items.first().map(|v| &**v) {
                Some(Val::Storage(t)) => t.clone(),
                Some(other) => {
                    return Err(Error::Pickle(format!(
                        "_rebuild_tensor arg0 is {}",
                        kind_of(other)
                    )))
                }
                None => return Err(Error::Pickle("_rebuild_tensor without args".into())),
            };
            let dims_at = |i: usize| -> Result<Vec<usize>> {
                match items.get(i).map(|v| &**v) {
                    Some(Val::List(xs)) => int_list(&xs.borrow()),
                    Some(Val::Tuple(xs)) => int_list(xs),
                    Some(other) => Err(Error::Pickle(format!("dims are {}", kind_of(other)))),
                    None => Ok(Vec::new()),
                }
            };
            let storage_offset = match items.get(1).map(|v| &**v) {
                Some(Val::Int(n)) => *n as usize,
                _ => 0,
            };
            let size = dims_at(2)?;
            let stride = dims_at(3)?;
            return Ok(Rc::new(Val::Storage(TensorRef {
                storage_offset,
                size,
                stride,
                ..storage
            })));
        }
        Err(Error::Unsupported(format!(
            "pickle REDUCE of {module}.{name}"
        )))
    }
}

fn int_list(xs: &[Rc<Val>]) -> Result<Vec<usize>> {
    xs.iter()
        .map(|x| match &**x {
            Val::Int(n) => Ok(*n as usize),
            other => Err(Error::Pickle(format!("dimension {:?}", kind_of(other)))),
        })
        .collect()
}

/// Little-endian two's-complement bytes -> i64 (pickle LONG semantics).
/// Values wider than 8 bytes do not occur in torch state dicts (keys/sizes).
fn le_signed_i64(bytes: &[u8]) -> i64 {
    let mut v: u64 = 0;
    for (i, b) in bytes.iter().enumerate().take(8) {
        v |= (*b as u64) << (8 * i);
    }
    if bytes.len() < 8 && bytes.last().is_some_and(|b| b & 0x80 != 0) {
        // sign-extend from the top used byte
        let shift = 64 - bytes.len() * 8;
        v = ((v << shift) as i64 >> shift) as u64;
    }
    v as i64
}
