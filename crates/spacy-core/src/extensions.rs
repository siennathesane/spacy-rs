//! Port of the `._` extension attribute infrastructure:
//! `spacy/tokens/underscore.py` (`Underscore`, `get_ext_args`) and the
//! `set_extension` / `get_extension` / `has_extension` / `remove_extension`
//! classmethods of Doc/Token/Span in doc.pyx / token.pyx / span.pyx.
//!
//! Python model (kept one-to-one):
//! - Registration is CLASS-level global state: `Underscore.doc_extensions`,
//!   `span_extensions`, `token_extensions` dicts keyed by name, holding
//!   `(default, method, getter, setter)` tuples. Here: a process-global,
//!   mutex-protected, insertion-ordered registry keyed by `ExtType` + name
//!   (insertion order preserved, like the Python dicts).
//! - Values are stored PER INSTANCE in `doc.user_data`, keyed
//!   `("._.", name, start, end)`: doc-level (None, None), token-level
//!   (i, None), span-level (start, end) — `UserKey` here, in an
//!   insertion-ordered map (`Vec`).
//! - Read semantics (`Underscore.__getattr__`): getter if set, else
//!   method-partial (Rust: call `call_*_extension` explicitly), else the
//!   stored user_data value, else — for mutable defaults (Python: dict/list/
//!   set; here: `ExtValue::List`) — a fresh COPY of the default which is
//!   written back to user_data (#2581), else the default.
//! - Write semantics (`Underscore.__setattr__`): setter if set, else store
//!   under the user_data key. Existing keys keep their insertion position
//!   (Python dict update).
//! - `set_extension` raises E090 when the name exists and `force` is false;
//!   `remove_extension` raises (here returns an error) when it does not.
//!
//! Not ported (with reasons): `Underscore.__dir__` autocomplete (Python
//! REPL nicety), pickling of extension state via `get_state`/`load_state`
//! (replaced by `Registries::get_state`/`load_state` for test isolation),
//! and `is_writable_attr` (unused at inference).

use std::any::Any;
use std::sync::{Arc, LazyLock, Mutex};

use crate::doc::{Doc, Span, Token};
use crate::span_group::SpanData;
use crate::{Error, Result};

/// Which of the three class-level registries an extension belongs to
/// (`Doc` / `Token` / `Span`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtType {
    Doc,
    Token,
    Span,
}

/// A user_data key: the port of the Python `("._.", name, start, end)`
/// tuple (`Underscore._get_key`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserKey {
    /// Always `"._."` for extension values (`Underscore._DATA_TYPE`-style
    /// prefix); kept as a field so serialized keys round-trip verbatim.
    pub data_type: String,
    pub name: String,
    /// Token index (token-level) / span start (span-level); None = doc-level.
    pub start: Option<usize>,
    /// Span end (exclusive); None for doc- and token-level.
    pub end: Option<usize>,
}

impl UserKey {
    pub fn doc_key(name: impl Into<String>) -> UserKey {
        UserKey { data_type: "._.".to_string(), name: name.into(), start: None, end: None }
    }

    pub fn token_key(name: impl Into<String>, i: usize) -> UserKey {
        UserKey { data_type: "._.".to_string(), name: name.into(), start: Some(i), end: None }
    }

    pub fn span_key(name: impl Into<String>, start: usize, end: usize) -> UserKey {
        UserKey {
            data_type: "._.".to_string(),
            name: name.into(),
            start: Some(start),
            end: Some(end),
        }
    }
}

/// An extension attribute value. Python stores arbitrary objects; the typed
/// variants cover the values that round-trip through msgpack (used by
/// `Doc.to_bytes` user_data and `DocBin(store_user_data=True)`); anything
/// else goes in `Any`.
#[derive(Clone)]
pub enum ExtValue {
    /// Python `None`.
    None,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// A Python list of values (msgpack array; mutable default type).
    List(Vec<ExtValue>),
    /// Python bytes (msgpack bin).
    Bytes(Vec<u8>),
    /// A span of this doc, stored as a `SpanData` record (Python would keep
    /// the live `Span` object).
    Span(SpanData),
    /// A token of this doc, stored by index.
    Token(usize),
    /// Another Doc, kept by shared ownership (Python keeps a reference).
    Doc(Arc<Doc>),
    /// Any other payload (`Box<dyn Any + Send + Sync>` in Python terms: an
    /// arbitrary Python object).
    Any(Arc<dyn Any + Send + Sync>),
}

impl std::fmt::Debug for ExtValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExtValue::None => write!(f, "None"),
            ExtValue::Int(v) => write!(f, "Int({v})"),
            ExtValue::Float(v) => write!(f, "Float({v})"),
            ExtValue::Bool(v) => write!(f, "Bool({v})"),
            ExtValue::Str(v) => write!(f, "Str({v:?})"),
            ExtValue::List(v) => write!(f, "List({v:?})"),
            ExtValue::Bytes(v) => write!(f, "Bytes(len={})", v.len()),
            ExtValue::Span(v) => write!(f, "Span({v:?})"),
            ExtValue::Token(v) => write!(f, "Token({v})"),
            ExtValue::Doc(_) => write!(f, "Doc(..)"),
            ExtValue::Any(_) => write!(f, "Any(..)"),
        }
    }
}

impl PartialEq for ExtValue {
    fn eq(&self, other: &Self) -> bool {
        use ExtValue::*;
        match (self, other) {
            (None, None) => true,
            (Int(a), Int(b)) => a == b,
            (Float(a), Float(b)) => a == b,
            (Bool(a), Bool(b)) => a == b,
            (Str(a), Str(b)) => a == b,
            (List(a), List(b)) => a == b,
            (Bytes(a), Bytes(b)) => a == b,
            (Span(a), Span(b)) => a == b,
            (Token(a), Token(b)) => a == b,
            (Doc(a), Doc(b)) => Arc::ptr_eq(a, b),
            (Any(a), Any(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

// Closure types. Python receivers become borrowed views: a Token receiver is
// (doc, token index), a Span receiver is (doc, start, end).

pub type DocGetter = Arc<dyn Fn(&Doc) -> Result<ExtValue> + Send + Sync>;
pub type DocSetter = Arc<dyn Fn(&mut Doc, ExtValue) -> Result<()> + Send + Sync>;
pub type DocMethod = Arc<dyn Fn(&Doc, &[ExtValue]) -> Result<ExtValue> + Send + Sync>;
pub type TokenGetter = Arc<dyn Fn(&Doc, usize) -> Result<ExtValue> + Send + Sync>;
pub type TokenSetter = Arc<dyn Fn(&mut Doc, usize, ExtValue) -> Result<()> + Send + Sync>;
pub type TokenMethod = Arc<dyn Fn(&Doc, usize, &[ExtValue]) -> Result<ExtValue> + Send + Sync>;
pub type SpanGetter = Arc<dyn Fn(&Doc, usize, usize) -> Result<ExtValue> + Send + Sync>;
pub type SpanSetter = Arc<dyn Fn(&mut Doc, usize, usize, ExtValue) -> Result<()> + Send + Sync>;
pub type SpanMethod = Arc<dyn Fn(&Doc, usize, usize, &[ExtValue]) -> Result<ExtValue> + Send + Sync>;

/// One registered extension: the port of the `(default, method, getter,
/// setter)` tuple. Exactly one "kind" is set (`get_ext_args` E083 rule).
#[derive(Clone)]
pub enum Extension {
    /// `default=` — a plain attribute with a default value (which may be
    /// `ExtValue::None`, the port of `set_extension(name)` with no kwargs).
    Value(ExtValue),
    /// `getter=` (plus optional `setter=`).
    Property { getter: DocGetter, setter: Option<DocSetter> },
    /// `method=`.
    Method(DocMethod),
    /// Token-receiver variants (registered via `Token::set_extension`).
    TokenProperty { getter: TokenGetter, setter: Option<TokenSetter> },
    TokenMethod(TokenMethod),
    /// Span-receiver variants (registered via `Span::set_extension`).
    SpanProperty { getter: SpanGetter, setter: Option<SpanSetter> },
    SpanMethod(SpanMethod),
}

impl Extension {
    /// `Extension::property(getter)` — getter-only property.
    pub fn property(getter: DocGetter) -> Extension {
        Extension::Property { getter, setter: None }
    }

    /// The registry this extension must be registered under (get_ext_args
    /// validates the match between call site and receiver type implicitly in
    /// Python; here the enum variant carries it).
    pub fn ext_type(&self) -> ExtType {
        match self {
            Extension::Value(_) | Extension::Property { .. } | Extension::Method(_) => ExtType::Doc,
            Extension::TokenProperty { .. } | Extension::TokenMethod(_) => ExtType::Token,
            Extension::SpanProperty { .. } | Extension::SpanMethod(_) => ExtType::Span,
        }
    }
}

impl std::fmt::Debug for Extension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Extension::Value(v) => write!(f, "Extension::Value({v:?})"),
            Extension::Property { setter, .. } => write!(
                f,
                "Extension::Property(getter, setter={})",
                setter.is_some()
            ),
            Extension::Method(_) => write!(f, "Extension::Method(..)"),
            Extension::TokenProperty { setter, .. } => write!(
                f,
                "Extension::TokenProperty(getter, setter={})",
                setter.is_some()
            ),
            Extension::TokenMethod(_) => write!(f, "Extension::TokenMethod(..)"),
            Extension::SpanProperty { setter, .. } => write!(
                f,
                "Extension::SpanProperty(getter, setter={})",
                setter.is_some()
            ),
            Extension::SpanMethod(_) => write!(f, "Extension::SpanMethod(..)"),
        }
    }
}

// ---------------------------------------------------------------------------
// Global registry (Underscore.doc_extensions / span_extensions /
// token_extensions class attributes)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Registries {
    doc: Vec<(String, Extension)>,
    token: Vec<(String, Extension)>,
    span: Vec<(String, Extension)>,
}

impl Registries {
    fn list(&self, ty: ExtType) -> &Vec<(String, Extension)> {
        match ty {
            ExtType::Doc => &self.doc,
            ExtType::Token => &self.token,
            ExtType::Span => &self.span,
        }
    }

    fn list_mut(&mut self, ty: ExtType) -> &mut Vec<(String, Extension)> {
        match ty {
            ExtType::Doc => &mut self.doc,
            ExtType::Token => &mut self.token,
            ExtType::Span => &mut self.span,
        }
    }
}

/// The process-global class-level registry. Python's is plain class state
/// (single-threaded); a mutex keeps Rust semantics sound.
static REGISTRIES: LazyLock<Mutex<Registries>> = LazyLock::new(|| Mutex::new(Registries::default()));

fn with_registries<T>(f: impl FnOnce(&mut Registries) -> T) -> T {
    let mut guard = REGISTRIES.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut guard)
}

fn obj_name(ty: ExtType) -> &'static str {
    match ty {
        ExtType::Doc => "Doc",
        ExtType::Token => "Token",
        ExtType::Span => "Span",
    }
}

/// Port of `Doc.set_extension` / `Token.set_extension` / `Span.set_extension`
/// (`force=False`): registers on the global registry, E090 when the name
/// already exists. Use `set_extension_force` for `force=True`.
pub fn set_extension(ty: ExtType, name: &str, ext: Extension) -> Result<()> {
    set_extension_impl(ty, name, ext, false)
}

/// `set_extension(..., force=True)`.
pub fn set_extension_force(ty: ExtType, name: &str, ext: Extension) -> Result<()> {
    set_extension_impl(ty, name, ext, true)
}

fn set_extension_impl(ty: ExtType, name: &str, ext: Extension, force: bool) -> Result<()> {
    // Plain `default` values are receiver-independent (Python accepts
    // `default=` on Doc, Token and Span alike); the closure-carrying
    // variants must match the registry they are registered under.
    if !matches!(ext, Extension::Value(_)) && ext.ext_type() != ty {
        return Err(Error::Other(format!(
            "E083: extension variant is for {:?} but registered on {}",
            ext.ext_type(),
            obj_name(ty)
        )));
    }
    with_registries(|regs| {
        let list = regs.list_mut(ty);
        if !force && list.iter().any(|(n, _)| n == name) {
            return Err(Error::Other(format!(
                "E090: Extension '{name}' already exists on {}. To overwrite the existing extension, set `force=True` on `{}.set_extension`.",
                obj_name(ty),
                obj_name(ty)
            )));
        }
        match list.iter_mut().find(|(n, _)| n == name) {
            Some((_, slot)) => *slot = ext,
            None => list.push((name.to_string(), ext)),
        }
        Ok(())
    })
}

/// Port of `has_extension` (classmethod).
pub fn has_extension(ty: ExtType, name: &str) -> bool {
    with_registries(|regs| regs.list(ty).iter().any(|(n, _)| n == name))
}

/// Port of `get_extension` (classmethod): returns a clone of the registered
/// `Extension`, or None.
pub fn get_extension(ty: ExtType, name: &str) -> Option<Extension> {
    with_registries(|regs| {
        regs.list(ty)
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| e.clone())
    })
}

/// Port of `remove_extension` (classmethod): errors when not registered
/// (Python raises ValueError with the E047-style message).
pub fn remove_extension(ty: ExtType, name: &str) -> Result<()> {
    with_registries(|regs| {
        let list = regs.list_mut(ty);
        match list.iter().position(|(n, _)| n == name) {
            Some(i) => {
                list.remove(i);
                Ok(())
            }
            None => Err(Error::Other(format!(
                "E047: Can't assign a value to unregistered extension attribute '{name}'. Did you forget to call the `set_extension` method?"
            ))),
        }
    })
}

/// Extension names in registration order (`Underscore.doc_extensions.keys()`).
pub fn extension_names(ty: ExtType) -> Vec<String> {
    with_registries(|regs| regs.list(ty).iter().map(|(n, _)| n.clone()).collect())
}

/// `Underscore.get_state` / `load_state` (used by spacy's serialization of
/// extension registries): returns (token, span, doc) name lists. Snapshot
/// helper for tests; full registry transfer is not needed at inference.
pub fn registered_names() -> (Vec<String>, Vec<String>, Vec<String>) {
    with_registries(|regs| {
        (
            regs.token.iter().map(|(n, _)| n.clone()).collect(),
            regs.span.iter().map(|(n, _)| n.clone()).collect(),
            regs.doc.iter().map(|(n, _)| n.clone()).collect(),
        )
    })
}

// ---------------------------------------------------------------------------
// Underscore read/write semantics
// ---------------------------------------------------------------------------

fn unregistered_read(name: &str) -> Error {
    Error::Other(format!(
        "E046: Can't retrieve unregistered extension attribute '{name}'. Did you forget to call the `set_extension` method?"
    ))
}

fn unregistered_write(name: &str) -> Error {
    Error::Other(format!(
        "E047: Can't assign a value to unregistered extension attribute '{name}'. Did you forget to call the `set_extension` method?"
    ))
}

/// Read a doc-level extension value (`doc._.{name}` / `doc._.get(name)`):
/// getter → user_data → mutable-default copy (written back, #2581) →
/// default. Takes `&mut Doc` because a mutable-default read stores the fresh
/// copy in user_data (Underscore.__getattr__ `self.__setattr__(name,
/// new_default)`). Method extensions must be invoked via
/// [`call_doc_extension`].
pub fn get_doc_extension(doc: &mut Doc, name: &str) -> Result<ExtValue> {
    let ext = get_extension(ExtType::Doc, name).ok_or_else(|| unregistered_read(name))?;
    match ext {
        Extension::Property { getter, .. } => getter(doc),
        Extension::Method(_) => Err(Error::Other(format!(
            "extension '{name}' is a method extension; call it via call_doc_extension"
        ))),
        Extension::Value(default) => {
            // __getattr__ fallback: user_data first
            if let Some((_, v)) = doc
                .user_data
                .iter()
                .find(|(k, _)| *k == UserKey::doc_key(name))
            {
                return Ok(v.clone());
            }
            if let ExtValue::List(items) = &default {
                // mutable default: fresh copy written back (#2581)
                let new_default = ExtValue::List(items.clone());
                set_doc_user_data(doc, name, new_default.clone());
                return Ok(new_default);
            }
            Ok(default)
        }
        // registered under a different receiver type
        _ => Err(Error::Other(format!(
            "E046: extension attribute '{name}' is not registered as a Doc extension"
        ))),
    }
}

/// Write a doc-level extension value (`doc._.{name} = v` / `doc._.set`):
/// setter if present, else user_data store (insertion order preserved for
/// existing keys).
pub fn set_doc_extension(doc: &mut Doc, name: &str, value: ExtValue) -> Result<()> {
    let ext = get_extension(ExtType::Doc, name).ok_or_else(|| unregistered_write(name))?;
    match ext {
        Extension::Property { setter: Some(setter), .. } => setter(doc, value),
        Extension::Property { setter: None, .. } | Extension::Value(_) => {
            set_doc_user_data(doc, name, value);
            Ok(())
        }
        Extension::Method(_) => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is a method extension and cannot be assigned"
        ))),
        _ => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is not registered as a Doc extension"
        ))),
    }
}

fn set_doc_user_data(doc: &mut Doc, name: &str, value: ExtValue) {
    let key = UserKey::doc_key(name);
    match doc.user_data.iter().position(|(k, _)| *k == key) {
        Some(i) => doc.user_data[i].1 = value,
        None => doc.user_data.push((key, value)),
    }
}

/// `doc._.has(name)` — registration check.
pub fn doc_extension_registered(name: &str) -> bool {
    has_extension(ExtType::Doc, name)
}

/// Call a doc-level method extension (`doc._.method()` via partial).
pub fn call_doc_extension(doc: &Doc, name: &str, args: &[ExtValue]) -> Result<ExtValue> {
    match get_extension(ExtType::Doc, name).ok_or_else(|| unregistered_read(name))? {
        Extension::Method(method) => method(doc, args),
        _ => Err(Error::Other(format!(
            "extension '{name}' is not a method extension"
        ))),
    }
}

/// Read a token-level extension (`token._.{name}`); receiver is (doc, i).
/// Takes `&mut Doc` for the mutable-default write-back (see
/// [`get_doc_extension`]).
pub fn get_token_extension(doc: &mut Doc, i: usize, name: &str) -> Result<ExtValue> {
    let ext = get_extension(ExtType::Token, name).ok_or_else(|| unregistered_read(name))?;
    match ext {
        Extension::TokenProperty { getter, .. } => getter(doc, i),
        Extension::TokenMethod(_) => Err(Error::Other(format!(
            "extension '{name}' is a method extension; call it via call_token_extension"
        ))),
        Extension::Value(default) => {
            let key = UserKey::token_key(name, i);
            if let Some((_, v)) = doc.user_data.iter().find(|(k, _)| *k == key) {
                return Ok(v.clone());
            }
            if let ExtValue::List(items) = &default {
                let new_default = ExtValue::List(items.clone());
                set_token_user_data(doc, i, name, new_default.clone());
                return Ok(new_default);
            }
            Ok(default)
        }
        _ => Err(Error::Other(format!(
            "E046: extension attribute '{name}' is not registered as a Token extension"
        ))),
    }
}

/// Write a token-level extension (`token._.{name} = v`).
pub fn set_token_extension(doc: &mut Doc, i: usize, name: &str, value: ExtValue) -> Result<()> {
    let ext = get_extension(ExtType::Token, name).ok_or_else(|| unregistered_write(name))?;
    match ext {
        Extension::TokenProperty { setter: Some(setter), .. } => setter(doc, i, value),
        Extension::TokenProperty { setter: None, .. } | Extension::Value(_) => {
            set_token_user_data(doc, i, name, value);
            Ok(())
        }
        Extension::TokenMethod(_) => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is a method extension and cannot be assigned"
        ))),
        _ => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is not registered as a Token extension"
        ))),
    }
}

fn set_token_user_data(doc: &mut Doc, i: usize, name: &str, value: ExtValue) {
    let key = UserKey::token_key(name, i);
    match doc.user_data.iter().position(|(k, _)| *k == key) {
        Some(pos) => doc.user_data[pos].1 = value,
        None => doc.user_data.push((key, value)),
    }
}

pub fn call_token_extension(doc: &Doc, i: usize, name: &str, args: &[ExtValue]) -> Result<ExtValue> {
    match get_extension(ExtType::Token, name).ok_or_else(|| unregistered_read(name))? {
        Extension::TokenMethod(method) => method(doc, i, args),
        _ => Err(Error::Other(format!(
            "extension '{name}' is not a method extension"
        ))),
    }
}

/// Read a span-level extension (`span._.{name}`); receiver is (doc, start,
/// end). Takes `&mut Doc` for the mutable-default write-back.
pub fn get_span_extension(doc: &mut Doc, start: usize, end: usize, name: &str) -> Result<ExtValue> {
    let ext = get_extension(ExtType::Span, name).ok_or_else(|| unregistered_read(name))?;
    match ext {
        Extension::SpanProperty { getter, .. } => getter(doc, start, end),
        Extension::SpanMethod(_) => Err(Error::Other(format!(
            "extension '{name}' is a method extension; call it via call_span_extension"
        ))),
        Extension::Value(default) => {
            let key = UserKey::span_key(name, start, end);
            if let Some((_, v)) = doc.user_data.iter().find(|(k, _)| *k == key) {
                return Ok(v.clone());
            }
            if let ExtValue::List(items) = &default {
                let new_default = ExtValue::List(items.clone());
                set_span_user_data(doc, start, end, name, new_default.clone());
                return Ok(new_default);
            }
            Ok(default)
        }
        _ => Err(Error::Other(format!(
            "E046: extension attribute '{name}' is not registered as a Span extension"
        ))),
    }
}

/// Write a span-level extension (`span._.{name} = v`).
pub fn set_span_extension(doc: &mut Doc, start: usize, end: usize, name: &str, value: ExtValue) -> Result<()> {
    let ext = get_extension(ExtType::Span, name).ok_or_else(|| unregistered_write(name))?;
    match ext {
        Extension::SpanProperty { setter: Some(setter), .. } => setter(doc, start, end, value),
        Extension::SpanProperty { setter: None, .. } | Extension::Value(_) => {
            set_span_user_data(doc, start, end, name, value);
            Ok(())
        }
        Extension::SpanMethod(_) => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is a method extension and cannot be assigned"
        ))),
        _ => Err(Error::Other(format!(
            "E047: extension attribute '{name}' is not registered as a Span extension"
        ))),
    }
}

fn set_span_user_data(doc: &mut Doc, start: usize, end: usize, name: &str, value: ExtValue) {
    let key = UserKey::span_key(name, start, end);
    match doc.user_data.iter().position(|(k, _)| *k == key) {
        Some(pos) => doc.user_data[pos].1 = value,
        None => doc.user_data.push((key, value)),
    }
}

pub fn call_span_extension(doc: &Doc, start: usize, end: usize, name: &str, args: &[ExtValue]) -> Result<ExtValue> {
    match get_extension(ExtType::Span, name).ok_or_else(|| unregistered_read(name))? {
        Extension::SpanMethod(method) => method(doc, start, end, args),
        _ => Err(Error::Other(format!(
            "extension '{name}' is not a method extension"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Ergonomic shims on the view types (read-only; writes and the full
// mutable-default semantics go through the &mut Doc functions above, since
// Rust cannot take &mut through a shared view).
// ---------------------------------------------------------------------------

/// Read-only peek used by the view shims: user_data value or the default
/// (a `List` default is returned without the #2581 write-back, which needs
/// `&mut Doc`).
fn peek_value(doc: &Doc, key: UserKey, default: &ExtValue) -> Option<ExtValue> {
    if let Some((_, v)) = doc.user_data.iter().find(|(k, _)| *k == key) {
        return Some(v.clone());
    }
    Some(default.clone())
}

impl<'a> Token<'a> {
    /// `token._.{name}` read path (read-only: no mutable-default write-back).
    pub fn get_extension(&self, name: &str) -> Result<ExtValue> {
        let ext = get_extension(ExtType::Token, name).ok_or_else(|| unregistered_read(name))?;
        match ext {
            Extension::TokenProperty { getter, .. } => getter(self.doc, self.i),
            Extension::TokenMethod(_) => Err(Error::Other(format!(
                "extension '{name}' is a method extension; call it via call_token_extension"
            ))),
            Extension::Value(default) => {
                peek_value(self.doc, UserKey::token_key(name, self.i), &default)
                    .ok_or_else(|| unregistered_read(name))
            }
            _ => Err(Error::Other(format!(
                "E046: extension attribute '{name}' is not registered as a Token extension"
            ))),
        }
    }

    /// `token._.has(name)`.
    pub fn has_extension(name: &str) -> bool {
        has_extension(ExtType::Token, name)
    }
}

impl<'a> Span<'a> {
    /// `span._.{name}` read path (read-only: no mutable-default write-back).
    pub fn get_extension(&self, name: &str) -> Result<ExtValue> {
        let ext = get_extension(ExtType::Span, name).ok_or_else(|| unregistered_read(name))?;
        match ext {
            Extension::SpanProperty { getter, .. } => getter(self.doc, self.start, self.end),
            Extension::SpanMethod(_) => Err(Error::Other(format!(
                "extension '{name}' is a method extension; call it via call_span_extension"
            ))),
            Extension::Value(default) => {
                peek_value(
                    self.doc,
                    UserKey::span_key(name, self.start, self.end),
                    &default,
                )
                .ok_or_else(|| unregistered_read(name))
            }
            _ => Err(Error::Other(format!(
                "E046: extension attribute '{name}' is not registered as a Span extension"
            ))),
        }
    }

    /// `span._.has(name)`.
    pub fn has_extension(name: &str) -> bool {
        has_extension(ExtType::Span, name)
    }
}
