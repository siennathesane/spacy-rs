//! Port of the confection (pinned 1.3.4) config parser as used by spaCy
//! v3.8.21 model configs. Reference: confection/_parser.py,
//! confection/util.py (`try_load_json`, `VARIABLE_RE`),
//! confection/_constants.py, and Python 3.12 `configparser` (strict=True,
//! optionxform=identity, delimiters ["=", ":"], comment_prefixes ["#", ";"],
//! empty_lines_in_values=True) with confection's `_CustomInterpolation`
//! (ExtendedInterpolation-style `${...}`).
//!
//! Grammar of model config.cfg files:
//! - `[section]` / `[section.sub]` headers (dotted paths; parents must be
//!   declared before children; section names keep verbatim inner spacing)
//! - `key = value` or `key: value` (FIRST `=` or `:` on the line is the
//!   delimiter; key and value are stripped)
//! - values: try JSON parse (so ints/floats/bools/null/strings/arrays/
//!   objects are typed); fall back to Python literals True/False/None; fall
//!   back to the raw string. There is NO "- item" list syntax in confection;
//!   lists are inline JSON (multiline JSON works via continuation joining).
//! - multiline values: continuation lines are lines indented deeper than the
//!   option line; segments joined with "\n" and right-stripped; blank
//!   continuation lines contribute empty segments; whole-line comments
//!   (#/;) are dropped
//! - `${a.b}` / `${a:b}` references: bare single reference keeps the
//!   target's JSON type; compound strings concatenate (JSON strings
//!   unquoted, JSON non-strings dumped with escaped quotes); `$$` = literal
//!   `$`; a bare `$` not followed by `$`/`{` is an error; recursion depth
//!   limit 10 (configparser.MAX_INTERPOLATION_DEPTH)
//! - `${section}` (1-part path that is not a key in the current section, or
//!   is a self-reference) is a SECTION reference resolving to the whole
//!   nested section object
//!
//! spaCy's `Language.from_disk` reads configs un-interpolated and resolves
//! lazily; the final component construction always sees the interpolated
//! values, so this port always resolves. Known deviation: Python's
//! json.loads accepts NaN/Infinity literals; serde_json does not, so those
//! become plain strings.

use crate::{Config, ConfigValue, Error, Result};

/// configparser.MAX_INTERPOLATION_DEPTH.
const MAX_INTERPOLATION_DEPTH: usize = 10;

const SECTION_PREFIX: &str = "__SECTION__:";

/// A raw section: dotted name + (key, raw segment list) entries in file order.
struct RawSection {
    name: String,
    entries: Vec<(String, Vec<String>)>,
}

/// `confection.util.try_load_json`: json.loads, else Python literals
/// True/False/None, else the original string.
fn try_load_json(value: &str) -> Result<ConfigValue> {
    match serde_json::from_str::<serde_json::Value>(value) {
        Ok(v) => Ok(json_to_config_value(&v)),
        Err(_) => match value {
            "True" => Ok(ConfigValue::Bool(true)),
            "False" => Ok(ConfigValue::Bool(false)),
            "None" => Ok(ConfigValue::Null),
            _ => Ok(ConfigValue::Str(value.to_string())),
        },
    }
}

fn json_to_config_value(v: &serde_json::Value) -> ConfigValue {
    match v {
        serde_json::Value::Bool(b) => ConfigValue::Bool(*b),
        serde_json::Value::Null => ConfigValue::Null,
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ConfigValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                // Values beyond i64::MAX cannot occur in spaCy configs; keep
                // them as floats rather than failing the parse.
                ConfigValue::Float(u as f64)
            } else {
                ConfigValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => ConfigValue::Str(s.clone()),
        serde_json::Value::Array(xs) => {
            ConfigValue::List(xs.iter().map(json_to_config_value).collect())
        }
        serde_json::Value::Object(o) => {
            ConfigValue::Object(o.iter().map(|(k, v)| (k.clone(), json_to_config_value(v))).collect())
        }
    }
}

/// Phase 0: line-based parse mirroring `configparser._read` with
/// strict=True. Returns sections in file order.
fn parse_lines(text: &str) -> Result<Vec<RawSection>> {
    let mut sections: Vec<RawSection> = Vec::new();
    let mut cursect: Option<usize> = None; // index into sections
    let mut optname: Option<String> = None;
    let mut indent_level: usize = 0;
    let mut sections_added: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut opts_added: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();

    for (line_no, line) in text.lines().enumerate() {
        let line_no = line_no + 1;
        let line = line.strip_suffix('\r').unwrap_or(line);
        let stripped = line.trim();
        // full-line comments (comment_start = 0; the segment is skipped)
        if stripped.starts_with('#') || stripped.starts_with(';') {
            continue;
        }
        if stripped.is_empty() {
            // empty_lines_in_values=True: blank lines append an empty
            // segment when an option is open
            if let (Some(si), Some(name)) = (cursect, &optname) {
                if let Some((_, segs)) =
                    sections[si].entries.iter_mut().find(|(k, _)| k == name)
                {
                    segs.push(String::new());
                }
            }
            continue;
        }
        let cur_indent_level =
            line.len() - line.trim_start_matches(|c: char| c == ' ' || c == '\t').len();
        if cursect.is_some() && optname.is_some() && cur_indent_level > indent_level {
            // continuation line
            let name = optname.as_ref().unwrap();
            let (_, segs) = sections[cursect.unwrap()]
                .entries
                .iter_mut()
                .find(|(k, _)| k == name)
                .ok_or_else(|| Error::BadConfig("internal: continuation for missing option".into()))?;
            segs.push(stripped.to_string());
            continue;
        }
        indent_level = cur_indent_level;
        // section header? SECTCRE `\[(?P<header>.+)\]` on the stripped line:
        // greedy `.+` backtracks to the LAST ']' on the line.
        if stripped.starts_with('[') {
            if let Some(last_bracket) = stripped.rfind(']') {
                if last_bracket >= 1 {
                    let sectname = &stripped[1..last_bracket];
                    if sections_added.contains(sectname) {
                        return Err(Error::BadConfig(format!(
                            "section '{sectname}' already exists"
                        )));
                    }
                    sections.push(RawSection {
                        name: sectname.to_string(),
                        entries: Vec::new(),
                    });
                    cursect = Some(sections.len() - 1);
                    sections_added.insert(sectname.to_string());
                    // So sections can't start with a continuation line
                    optname = None;
                    continue;
                }
            }
        }
        // option line? OPTCRE `(?P<option>.*?)\s*(?P<vi>=|:)\s*(?P<value>.*)`:
        // lazy option -> the FIRST '=' or ':' on the line wins
        let Some(delim) = stripped.find(['=', ':']) else {
            return Err(Error::BadConfig(format!(
                "source line {line_no}:\n    {line}\nMake sure the sections and values are formatted correctly."
            )));
        };
        let key = stripped[..delim].trim_end();
        if key.is_empty() {
            return Err(Error::BadConfig(format!(
                "source line {line_no}:\n    {line}\nMake sure the sections and values are formatted correctly."
            )));
        }
        let optval = stripped[delim + 1..].trim();
        let sect = sections[cursect.ok_or_else(|| {
            Error::BadConfig(format!(
                "source line {line_no}:\n    {line}\nFile contains no section headers."
            ))
        })?]
        .name
        .clone();
        if opts_added.contains(&(sect.clone(), key.to_string())) {
            return Err(Error::BadConfig(format!(
                "option '{key}' in section '{sect}' already exists"
            )));
        }
        opts_added.insert((sect, key.to_string()));
        sections[cursect.unwrap()].entries.push((key.to_string(), vec![optval.to_string()]));
        optname = Some(key.to_string());
    }
    Ok(sections)
}

/// `_join_multiline_values`: "\n".join(segments).rstrip()
fn join_segments(segments: &[String]) -> String {
    segments.join("\n").trim_end().to_string()
}

/// confection `_validate_configparser`: parent sections must exist before
/// children; no key may conflict with a child section name. ("*" implicit
/// list sections are not supported by this port; spaCy model configs never
/// use them.)
fn validate_sections(raw: &[RawSection]) -> Result<()> {
    let names: std::collections::HashSet<&str> = raw.iter().map(|s| s.name.as_str()).collect();
    for section in raw {
        let path: Vec<&str> = section.name.split('.').collect();
        for i in 1..path.len() {
            let parent = path[..i].join(".");
            if !names.contains(parent.as_str()) {
                return Err(Error::BadConfig(format!(
                    "Error parsing config section. Perhaps a section name is wrong?\n{} -> {}\nSection '{}' is not defined",
                    path[i - 1],
                    path[i],
                    path[i - 1]
                )));
            }
        }
        for other in raw {
            let prefix = format!("{}.", section.name);
            if let Some(child) = other.name.strip_prefix(&prefix) {
                let first = child.split('.').next().unwrap_or(child);
                if section.entries.iter().any(|(k, _)| k == first) {
                    return Err(Error::BadConfig(format!(
                        "{} -> {}\nfound conflicting values",
                        section.name, child
                    )));
                }
            }
        }
    }
    Ok(())
}

impl Config {
    fn raw_lookup<'a>(raws: &'a [RawSection], section: &str, key: &str) -> Option<&'a [String]> {
        raws.iter()
            .find(|s| s.name == section)
            .and_then(|s| s.entries.iter().find(|(k, _)| k == key))
            .map(|(_, segs)| segs.as_slice())
    }

    fn raw_section_exists(raws: &[RawSection], section: &str) -> bool {
        raws.iter().any(|s| s.name == section)
    }

    fn raw_value(raws: &[RawSection], section: &str, key: &str) -> Option<String> {
        Self::raw_lookup(raws, section, key).map(join_segments)
    }

    /// Phase 2: `_CustomInterpolation.before_get` + `_interpret_value` for
    /// one option.
    fn interpret_option(
        raws: &[RawSection],
        section: &str,
        key: &str,
        raw: &str,
        depth: usize,
    ) -> Result<ConfigValue> {
        let pieces = interpolate_pieces(raws, section, key, raw, depth)?;
        let value: ConfigValue = match pieces.len() {
            // bare reference or plain value: keep JSON type
            1 => try_load_json(&pieces[0])?,
            // compound string: coerce each piece and concatenate
            _ => {
                let mut joined = String::new();
                for piece in &pieces {
                    joined.push_str(&coerce_for_string_context(piece));
                }
                try_load_json(&joined)?
            }
        };
        match value {
            // section-ref markers resolve to the whole section object
            // (confection `_get_section_ref`)
            ConfigValue::Str(s) if s.starts_with(SECTION_PREFIX) => Ok(ConfigValue::Section(
                s[SECTION_PREFIX.len()..].to_string(),
            )),
            ConfigValue::Str(s) if s.contains(SECTION_PREFIX) => Err(Error::BadConfig(
                "Can't reference whole sections or return values of function blocks inside a string or list"
                    .into(),
            )),
            other => Ok(other),
        }
    }
}

/// `coerce_for_string_context`: for compound strings, unwrap JSON string
/// quotes, re-dump non-string JSON with inner quotes escaped, keep section
/// markers verbatim.
fn coerce_for_string_context(piece: &str) -> String {
    if piece.contains(SECTION_PREFIX) {
        return piece.to_string();
    }
    match serde_json::from_str::<serde_json::Value>(piece) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(v) => serde_json::to_string(&v)
            .unwrap_or_else(|_| piece.to_string())
            .replace('"', "\\\""),
        Err(_) => piece.to_string(),
    }
}

/// Mirror of `_CustomInterpolation.interpolate`: scan for `$`, handle `$$`,
/// `${ref}` references, recurse into targets that themselves contain `$`.
/// Returns the string pieces (len 1 = bare value / plain literal).
fn interpolate_pieces(
    raws: &[RawSection],
    section: &str,
    key: &str,
    rest: &str,
    depth: usize,
) -> Result<Vec<String>> {
    if depth > MAX_INTERPOLATION_DEPTH {
        return Err(Error::BadConfig(format!(
            "Recursion limit exceeded in value substitution: option '{key}' in section '{section}' contains an interpolation key."
        )));
    }
    let mut pieces: Vec<String> = Vec::new();
    let mut literal = String::new();
    let mut rest = rest;
    while !rest.is_empty() {
        let Some(p) = rest.find('$') else {
            literal.push_str(rest);
            break;
        };
        if p > 0 {
            literal.push_str(&rest[..p]);
            rest = &rest[p..];
        }
        // rest now starts with '$'
        if rest.len() < 2 {
            return Err(Error::BadConfig(format!(
                "'$' must be followed by '$' or '{{', found: {rest:?} (option '{key}' in section '{section}')"
            )));
        }
        match rest.as_bytes()[1] {
            b'$' => {
                literal.push('$');
                rest = &rest[2..];
            }
            b'{' => {
                let close = rest.find('}').ok_or_else(|| {
                    Error::BadConfig(format!(
                        "bad interpolation variable reference {rest:?} in option '{key}' of section '{section}'"
                    ))
                })?;
                let orig_var = &rest[2..close];
                rest = &rest[close + 1..];
                let path_full = orig_var.replace(':', ".");
                let parts: Vec<&str> = path_full.rsplitn(2, '.').collect();
                let resolved: Option<String> = if parts.len() == 1 {
                    // single part: key in the same section, else a section
                    // reference (self-reference also means section ref)
                    let opt = parts[0];
                    let self_raw = Config::raw_value(raws, section, key).ok_or_else(|| {
                        Error::BadConfig("internal: current option missing".into())
                    })?;
                    match Config::raw_value(raws, section, opt) {
                        Some(target) if target == self_raw => Some(format!(
                            "\"{SECTION_PREFIX}{opt}\""
                        )),
                        Some(_) => Some(resolve_value_string(raws, section, opt, depth + 1)?),
                        None => {
                            if Config::raw_section_exists(raws, opt) {
                                Some(format!("\"{SECTION_PREFIX}{opt}\""))
                            } else {
                                return Err(Error::BadConfig(format!(
                                    "Bad value substitution: option '{key}' in section '{section}' contains an interpolation key which cannot be found: '{orig_var}'"
                                )));
                            }
                        }
                    }
                } else {
                    let (sect, opt) = (parts[1], parts[0]);
                    match Config::raw_value(raws, sect, opt) {
                        Some(_) => Some(resolve_value_string(raws, sect, opt, depth + 1)?),
                        None => {
                            if Config::raw_section_exists(raws, &path_full) {
                                Some(format!("\"{SECTION_PREFIX}{path_full}\""))
                            } else {
                                return Err(Error::BadConfig(format!(
                                    "Bad value substitution: option '{key}' in section '{section}' contains an interpolation key which cannot be found: '{orig_var}'"
                                )));
                            }
                        }
                    }
                };
                match resolved {
                    None => {}
                    Some(s) => {
                        // a plain (non-marker) resolved value that is a bare
                        // piece merges with adjacent literals only through
                        // the compound path; markers and values end the
                        // current literal
                        if s.contains(SECTION_PREFIX) || is_json_typed(&s) {
                            if !literal.is_empty() {
                                pieces.push(std::mem::take(&mut literal));
                            }
                            pieces.push(s);
                        } else {
                            literal.push_str(&coerce_for_string_context(&s));
                        }
                    }
                }
            }
            other => {
                let _ = other;
                return Err(Error::BadConfig(format!(
                    "'$' must be followed by '$' or '{{', found: {rest:?} (option '{key}' in section '{section}')"
                )));
            }
        }
    }
    if !literal.is_empty() {
        pieces.push(literal);
    }
    if pieces.is_empty() {
        pieces.push(String::new());
    }
    Ok(pieces)
}

/// True when the string parses as JSON, i.e. keeping it as a separate piece
/// preserves its type for the bare-ref path.
fn is_json_typed(s: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(s).is_ok()
}

/// Resolve a value reference target to its final string. If the raw value
/// contains `$`, interpolate it recursively; multi-piece results flatten to
/// one coerced string.
fn resolve_value_string(raws: &[RawSection], section: &str, key: &str, depth: usize) -> Result<String> {
    let raw = Config::raw_value(raws, section, key)
        .ok_or_else(|| Error::BadConfig(format!("missing reference target {section}.{key}")))?;
    if raw.contains('$') {
        let pieces = interpolate_pieces(raws, section, key, &raw, depth)?;
        if pieces.len() == 1 {
            return Ok(pieces[0].clone());
        }
        let mut joined = String::new();
        for piece in &pieces {
            joined.push_str(&coerce_for_string_context(piece));
        }
        return Ok(joined);
    }
    Ok(raw)
}

/// Public parse entry point (`Config::from_str` in lib.rs delegates here).
pub(crate) fn parse_config(input: &str) -> Result<Config> {
    let raws = parse_lines(input)?;
    validate_sections(&raws)?;
    let mut sections = Vec::with_capacity(raws.len());
    for raw in &raws {
        let mut entries = Vec::with_capacity(raw.entries.len());
        for (key, segs) in &raw.entries {
            let raw_value = join_segments(segs);
            let value = Config::interpret_option(&raws, &raw.name, key, &raw_value, 1)?;
            entries.push((key.clone(), value));
        }
        sections.push((raw.name.clone(), entries));
    }
    Ok(Config { sections })
}

/// Resolve `Config` into a nested JSON value for parity comparisons:
/// dotted sections nest in file order, section references expand to the
/// referenced subtree. (serde_json::Map sorts keys; parity tests compare
/// structurally by key.) Expansion builds the skeleton once, then replaces
/// marker strings by lookup — cycles raise an error (Python instead shares
/// the referenced dict object, which JSON cannot express).
pub(crate) fn to_resolved_value(config: &Config) -> Result<serde_json::Value> {
    const MARKER: &str = "\u{0}SECTION_REF\u{0}";

    // Pass 1: nested skeleton; section refs stay as marker strings.
    let mut root = serde_json::Map::new();
    for (name, entries) in &config.sections {
        let mut node = &mut root;
        let parts: Vec<&str> = name.split('.').collect();
        for part in &parts[..parts.len() - 1] {
            node = node
                .entry(part.to_string())
                .or_insert_with(|| serde_json::Value::Object(Default::default()))
                .as_object_mut()
                .ok_or_else(|| Error::BadConfig(format!("conflicting config path at '{part}'")))?;
        }
        let last = parts[parts.len() - 1];
        let obj = node
            .entry(last.to_string())
            .or_insert_with(|| serde_json::Value::Object(Default::default()))
            .as_object_mut()
            .ok_or_else(|| Error::BadConfig(format!("conflicting config path at '{last}'")))?;
        for (k, v) in entries {
            obj.insert(k.clone(), config_value_to_json(v));
        }
    }

    fn config_value_to_json(v: &ConfigValue) -> serde_json::Value {
        match v {
            ConfigValue::Bool(b) => serde_json::Value::Bool(*b),
            ConfigValue::Int(i) => serde_json::Value::Number((*i).into()),
            ConfigValue::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            ConfigValue::Str(s) => serde_json::Value::String(s.clone()),
            ConfigValue::Null => serde_json::Value::Null,
            ConfigValue::List(xs) => {
                serde_json::Value::Array(xs.iter().map(config_value_to_json).collect())
            }
            ConfigValue::Object(o) => {
                let mut m = serde_json::Map::new();
                for (k, x) in o {
                    m.insert(k.clone(), config_value_to_json(x));
                }
                serde_json::Value::Object(m)
            }
            ConfigValue::Section(name) => {
                serde_json::Value::String(format!("{MARKER}{name}"))
            }
        }
    }

    // Pass 2: expand markers by lookup with cycle protection.
    // Borrow puzzle: expand_markers needs to clone subtrees out of root
    // while mutating root. Clone the skeleton first (small configs), then
    // mutate the clone while reading the original.
    let mut resolved = serde_json::Value::Object(root.clone());
    {
        fn lookup<'a>(
            tree: &'a serde_json::Value,
            name: &str,
        ) -> Result<serde_json::Value> {
            let mut node = tree;
            for part in name.split('.') {
                node = node
                    .get(part)
                    .ok_or_else(|| Error::BadConfig(format!("section reference to unknown path '{name}'")))?;
            }
            Ok(node.clone())
        }

        fn walk(
            node: &mut serde_json::Value,
            skeleton: &serde_json::Value,
            depth: usize,
        ) -> Result<()> {
            if depth > MAX_INTERPOLATION_DEPTH * 2 {
                return Err(Error::BadConfig(
                    "circular section reference while expanding config".into(),
                ));
            }
            match node {
                serde_json::Value::String(s) => {
                    if let Some(name) = s.strip_prefix(MARKER) {
                        let mut target = lookup(skeleton, name)?;
                        walk(&mut target, skeleton, depth + 1)?;
                        *node = target;
                    }
                    Ok(())
                }
                serde_json::Value::Array(xs) => {
                    for x in xs {
                        walk(x, skeleton, depth)?;
                    }
                    Ok(())
                }
                serde_json::Value::Object(m) => {
                    for v in m.values_mut() {
                        walk(v, skeleton, depth)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            }
        }

        let skeleton = serde_json::Value::Object(root);
        walk(&mut resolved, &skeleton, 0)?;
    }
    Ok(resolved)
}

/// Typed accessor helpers used by the model-package loader.
impl Config {
    /// String value at `[section].key`, empty-string default for null/other.
    pub fn get_str_or(&self, section: &str, key: &str, default: &str) -> String {
        match self.get(section, key) {
            Some(ConfigValue::Str(s)) => s.clone(),
            Some(ConfigValue::Null) | None => default.to_string(),
            _ => default.to_string(),
        }
    }

    pub fn get_bool_or(&self, section: &str, key: &str, default: bool) -> bool {
        match self.get(section, key) {
            Some(ConfigValue::Bool(b)) => *b,
            _ => default,
        }
    }

    /// Integer value at `[section].key` (Python int config values).
    pub fn get_int_or(&self, section: &str, key: &str, default: i64) -> i64 {
        match self.get(section, key) {
            Some(ConfigValue::Int(n)) => *n,
            _ => default,
        }
    }

    /// Float value at `[section].key` (Python float config values).
    pub fn get_float_or(&self, section: &str, key: &str, default: f64) -> f64 {
        match self.get(section, key) {
            Some(ConfigValue::Float(f)) => *f,
            Some(ConfigValue::Int(n)) => *n as f64,
            _ => default,
        }
    }

    /// List-of-strings value at `[section].key`.
    pub fn get_strings(&self, section: &str, key: &str) -> Option<Vec<String>> {
        match self.get(section, key) {
            Some(ConfigValue::List(xs)) => Some(
                xs.iter()
                    .filter_map(|v| match v {
                        ConfigValue::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Value at a dotted path whose LAST segment is the key, e.g.
    /// `lookup_path("components.tagger.model")` ==
    /// `get("components.tagger", "model")`.
    pub fn lookup_path(&self, path: &str) -> Option<&ConfigValue> {
        let (section, key) = path.rsplit_once('.')?;
        self.get(section, key)
    }

    /// All entries of a section by dotted name.
    pub fn section(&self, name: &str) -> Option<&[(String, ConfigValue)]> {
        self.sections.iter().find(|(n, _)| n == name).map(|(_, e)| e.as_slice())
    }

    /// Inline JSON object value at `[section].key` as an entry slice.
    pub fn get_object(&self, section: &str, key: &str) -> Option<&[(String, ConfigValue)]> {
        match self.get(section, key) {
            Some(ConfigValue::Object(entries)) => Some(entries.as_slice()),
            _ => None,
        }
    }
}
