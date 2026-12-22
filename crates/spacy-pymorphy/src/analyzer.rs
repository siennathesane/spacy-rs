//! Port of `pymorphy3.MorphAnalyzer` (2.0.6) with the default unit stacks of
//! `pymorphy3.lang.ru` / `pymorphy3.lang.uk` — the exact configuration the
//! spaCy ru/uk core models construct (`MorphAnalyzer(lang="ru"|"uk")`).
//!
//! Parse flow (`MorphAnalyzer.parse`):
//!   word -> word.lower() -> units until a terminal unit produced results ->
//!   optional P(t|w) probability re-scoring (ru dicts ship p_t_given_w).
//!
//! Unit order (from `DEFAULT_UNITS`, with terminal flags):
//!   ru: [Dict, FirstInitial, Patronymic(term)], Number(term), Punct(term),
//!       [Roman, Latin(term)], HyphenParticle(term), HyphenAdverb(term),
//!       Hyphenated(term), KnownPrefix(term),
//!       [UnknownPrefix, KnownSuffix(term)], Unkn(term)
//!   uk: [Dict, FirstInitial, Patronymic, Roman, Latin(term)], Number(term),
//!       Punct(term), HyphenParticle(term), Hyphenated(term),
//!       KnownPrefix(term), [UnknownPrefix, KnownSuffix(term)], Unkn(term)
//!
//! Word manipulation is CHARACTER-based (Python str semantics): all slicing
//! (prefix/suffix strips, `word[:-i]`, split points) operates on
//! `Vec<char>`, while DAWG traversal re-encodes per-character UTF-8.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use crate::dict::{
    prediction_similar_items, words_similar_items, ConditionalProbDist, OpenCorporaDict,
};
use crate::dawg::CompiledReplaces;
use crate::lang::{config_for, LangConfig};
use crate::shapes::{
    is_latin, is_punctuation, is_roman_number, py_float_parses, py_int_parses,
};
use crate::tag::Tag;
use crate::{Error, Parse, Result};

/// One element of a parse's methods stack (`parse[4]`). Only its IDENTITY
/// matters for parse dedup (`add_parse_if_not_seen` keys on
/// `(word, tag, methods_stack[0][2])`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Method {
    /// (analyzer, word, para_id, idx)
    Dict { word: Vec<char>, para_id: usize, idx: usize },
    /// (analyzer, word) — shape / initials / unkn / hyphen-adverb analyzers
    Word(Vec<char>),
    /// (analyzer, prefix) — Known/Unknown prefix analyzers
    Prefix(Vec<char>),
    /// (analyzer, particle) — HyphenSeparatedParticleAnalyzer
    Particle(Vec<char>),
    /// (analyzer, fixed_suffix) — KnownSuffixAnalyzer
    Suffix(Vec<char>),
    /// (analyzer, left, right_methods) — HyphenatedWords fixed-left parse
    HyphFixedLeft { left: Vec<char>, right: MethodStack },
    /// (analyzer, left_methods, right_methods) — HyphenatedWords both-parse
    HyphVar { left: MethodStack, right: MethodStack },
}

pub type MethodStack = Arc<[Method]>;

/// `parse[4][0][2]` with IndexError -> None semantics.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum ParaId {
    None,
    Id(usize),
    Stack(MethodStack),
}

fn para_id_of(stack: &MethodStack) -> ParaId {
    match stack.first() {
        None => ParaId::None,
        Some(Method::Dict { para_id, .. }) => ParaId::Id(*para_id),
        // (analyzer, left, right_methods) — element 2 is a tuple
        Some(Method::HyphFixedLeft { right, .. }) => ParaId::Stack(right.clone()),
        Some(Method::HyphVar { right, .. }) => ParaId::Stack(right.clone()),
        Some(_) => ParaId::None, // 2-tuples -> IndexError -> None
    }
}

/// A parse as returned by the unit pipeline (before the public conversion).
#[derive(Clone, Debug)]
pub struct RawParse {
    pub word: Vec<char>,
    pub tag: Arc<Tag>,
    pub normal_form: Vec<char>,
    pub score: f64,
    pub stack: MethodStack,
}

/// Dedup key: `(word, tag, para_id)` — the tag stands for Python's
/// OpencorporaTag object (grammemes-tuple identity == gramtab string
/// identity for every tag reachable here).
type SeenKey = (Vec<char>, Arc<str>, ParaId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    Dict,
    InitialFirstName,
    InitialPatronymic,
    Number,
    Punct,
    Roman,
    Latin,
    HyphenParticle,
    HyphenAdverb,
    Hyphenated,
    KnownPrefix,
    UnknownPrefix,
    KnownSuffix,
    Unkn,
}

struct Unit {
    kind: UnitKind,
    terminal: bool,
}

fn units_for(config: &LangConfig) -> Vec<Unit> {
    // DEFAULT_UNITS flattened; a list `[a, b, c]` is non-terminal until its
    // LAST member which is terminal.
    let mut units = vec![
        Unit { kind: UnitKind::Dict, terminal: false },
        Unit { kind: UnitKind::InitialFirstName, terminal: false },
        Unit { kind: UnitKind::InitialPatronymic, terminal: true },
    ];
    if config.lang == "uk" {
        // uk merges Roman/Latin into the first group.
        units[1].terminal = false;
        units[2].terminal = false;
        units.push(Unit { kind: UnitKind::Roman, terminal: false });
        units.push(Unit { kind: UnitKind::Latin, terminal: true });
    }
    units.push(Unit { kind: UnitKind::Number, terminal: true });
    units.push(Unit { kind: UnitKind::Punct, terminal: true });
    if config.lang == "ru" {
        units.push(Unit { kind: UnitKind::Roman, terminal: false });
        units.push(Unit { kind: UnitKind::Latin, terminal: true });
    }
    units.push(Unit { kind: UnitKind::HyphenParticle, terminal: true });
    if config.lang == "ru" {
        units.push(Unit { kind: UnitKind::HyphenAdverb, terminal: true });
    }
    units.push(Unit { kind: UnitKind::Hyphenated, terminal: true });
    units.push(Unit { kind: UnitKind::KnownPrefix, terminal: true });
    units.push(Unit { kind: UnitKind::UnknownPrefix, terminal: false });
    units.push(Unit { kind: UnitKind::KnownSuffix, terminal: true });
    units.push(Unit { kind: UnitKind::Unkn, terminal: true });
    units
}

/// `MorphAnalyzer` for one language.
pub struct PymorphyAnalyzer {
    dict: OpenCorporaDict,
    config: &'static LangConfig,
    replaces: CompiledReplaces,
    prob: Option<ConditionalProbDist>,
    units: Vec<Unit>,

    // runtime-created tags (score-analyzers build these from TagClass)
    tag_punct: Arc<Tag>,
    tag_latin: Arc<Tag>,
    tag_roman: Arc<Tag>,
    tag_unkn: Arc<Tag>,
    tag_num_int: Arc<Tag>,
    tag_num_real: Arc<Tag>,
    tag_advb: Arc<Tag>,
    tag_first_initials: Vec<Arc<Tag>>,
    tag_patronymic_initials: Vec<Arc<Tag>>,

    // PythonPrefixMatcher state: config-order prefix tuple
    known_prefixes: Vec<Vec<char>>,
    paradigm_prefixes_reversed: Vec<(usize, Vec<char>)>,
    prediction_splits: Vec<usize>, // [max..1]
}

const FIRST_NAME_PATTERN: &str =
    "NOUN,anim,{gender},Sgtm,Name,Fixd,Abbr,Init sing,{case}";
const PATRONYMIC_PATTERN: &str =
    "NOUN,anim,{gender},Sgtm,Patr,Fixd,Abbr,Init sing,{case}";
const INITIAL_GENDERS: [&str; 2] = ["masc", "femn"];
const INITIAL_CASES: [&str; 6] = ["nomn", "gent", "datv", "accs", "ablt", "loct"];

fn initials_tags(pattern: &str) -> Vec<Arc<Tag>> {
    let mut tags = Vec::new();
    for gender in INITIAL_GENDERS {
        for case in INITIAL_CASES {
            let s = pattern
                .replace("{gender}", gender)
                .replace("{case}", case);
            tags.push(Arc::new(Tag::parse(&s)));
        }
    }
    tags
}

impl PymorphyAnalyzer {
    /// `MorphAnalyzer(path=...)` — load dictionaries from a compiled dict
    /// directory (meta.json, gramtab-opencorpora-int.json, suffixes.json,
    /// paradigms.array, words.dawg, prediction-suffixes-N.dawg, and
    /// p_t_given_w.intdawg when meta declares "P(t|w)").
    pub fn from_dict_path(path: impl AsRef<Path>) -> Result<PymorphyAnalyzer> {
        let path = path.as_ref();
        let dict = OpenCorporaDict::load(path)?;
        let lang = dict
            .lang
            .as_deref()
            .ok_or_else(|| Error::BadDictionary(format!("{}: meta lacks language_code", path.display())))?;
        let config = config_for(lang).ok_or_else(|| {
            Error::Unsupported(format!("no pymorphy3 language config for {lang:?}"))
        })?;
        let has_ptw = {
            // meta.json is a LIST of [key, value] pairs (OrderedDict dump);
            // the estimator ships only when "P(t|w)" was compiled.
            match std::fs::read_to_string(path.join("meta.json")) {
                Ok(text) => serde_json::from_str::<serde_json::Value>(&text)
                    .map(|v| {
                        let obj = crate::dict::meta_object(&v);
                        obj.get("P(t|w)").is_some()
                    })
                    .unwrap_or(false),
                Err(_) => false,
            }
        };
        let prob = if has_ptw {
            Some(ConditionalProbDist::load(&path.join("p_t_given_w.intdawg"))?)
        } else {
            None
        };

        let known_prefixes: Vec<Vec<char>> =
            config.known_prefixes.iter().map(|p| p.chars().collect()).collect();
        let paradigm_prefixes_reversed: Vec<(usize, Vec<char>)> = dict
            .paradigm_prefixes
            .iter()
            .enumerate()
            .rev()
            .map(|(i, p)| (i, p.clone()))
            .collect();
        let prediction_splits: Vec<usize> = (1..=dict.max_suffix_length).rev().collect();

        Ok(PymorphyAnalyzer {
            replaces: OpenCorporaDict::compile_replaces(config),
            units: units_for(config),
            tag_punct: Arc::new(Tag::parse("PNCT")),
            tag_latin: Arc::new(Tag::parse("LATN")),
            tag_roman: Arc::new(Tag::parse("ROMN")),
            tag_unkn: Arc::new(Tag::parse("UNKN")),
            tag_num_int: Arc::new(Tag::parse("NUMB,intg")),
            tag_num_real: Arc::new(Tag::parse("NUMB,real")),
            tag_advb: Arc::new(Tag::parse("ADVB")),
            tag_first_initials: initials_tags(FIRST_NAME_PATTERN),
            tag_patronymic_initials: initials_tags(PATRONYMIC_PATTERN),
            known_prefixes,
            paradigm_prefixes_reversed,
            prediction_splits,
            prob,
            config,
            dict,
        })
    }

    /// `MorphAnalyzer(lang=...)` — resolve the dictionary path the way
    /// pymorphy3 does: the `SPACY_PYMORPHY_DICTS_<LANG>` env var first
    /// (matrix-runner hook), else the default `pymorphy3_dicts_<lang>`
    /// data dir inside a Python `site-packages` discovered from
    /// `SPACY_PYTHON_SITE_PACKAGES`, else the workspace `.venv` next to the
    /// checkout.
    pub fn for_lang(lang: &str) -> Result<PymorphyAnalyzer> {
        let env_key = format!("SPACY_PYMORPHY_DICTS_{}", lang.to_uppercase());
        if let Ok(path) = std::env::var(&env_key) {
            return PymorphyAnalyzer::from_dict_path(path);
        }
        let rel = format!("pymorphy3_dicts_{lang}/data");
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(site) = std::env::var("SPACY_PYTHON_SITE_PACKAGES") {
            candidates.push(std::path::PathBuf::from(site).join(&rel));
        }
        // workspace-local .venv (works for cargo test from this checkout).
        // CARGO_MANIFEST_DIR is a compile-time cargo variable — read it with
        // option_env! so the *compiled binary* still finds the workspace
        // .venv at runtime (std::env::var would only be set under cargo).
        if let Some(manifest) = std::option_env!("CARGO_MANIFEST_DIR") {
            let root = std::path::PathBuf::from(manifest)
                .ancestors()
                .nth(2)
                .map(Path::to_path_buf)
                .unwrap_or_default();
            if let Ok(entries) = std::fs::read_dir(root.join(".venv/lib")) {
                for e in entries.flatten() {
                    candidates.push(
                        root.join(".venv/lib")
                            .join(e.file_name())
                            .join("site-packages")
                            .join(&rel),
                    );
                }
            }
        }
        for c in candidates {
            if c.join("meta.json").exists() {
                return PymorphyAnalyzer::from_dict_path(c);
            }
        }
        Err(Error::Unsupported(format!(
            "no pymorphy3 dictionaries for {lang:?}; install pymorphy3-dicts-{lang} and set \
             {env_key} (or SPACY_PYTHON_SITE_PACKAGES) to the pymorphy3_dicts_{lang}/data dir"
        )))
    }

    pub fn lang(&self) -> &'static str {
        self.config.lang
    }

    pub fn dict_path(&self) -> &Path {
        &self.dict.path
    }

    /// `morph.parse(word)` — full parse including the probability estimator.
    pub fn parse(&self, word: &str) -> Vec<Parse> {
        let raw = self.morph_parse_str(word);
        raw.into_iter()
            .map(|p| {
                let is_known = self.dict.word_is_known(&p.word, &self.replaces);
                Parse {
                    word: chars_to_string(&p.word),
                    tag: p.tag.str_.clone(),
                    normal_form: chars_to_string(&p.normal_form),
                    score: p.score,
                    is_known,
                }
            })
            .collect()
    }

    /// `morph.word_is_known(word)` (lowercased, char-substituted match).
    pub fn word_is_known(&self, word: &str) -> bool {
        let word_lower: Vec<char> = word.to_lowercase().chars().collect();
        self.dict.word_is_known(&word_lower, &self.replaces)
    }

    // ---- MorphAnalyzer.parse core --------------------------------------

    fn morph_parse_str(&self, word: &str) -> Vec<RawParse> {
        let word_lower: Vec<char> = word.to_lowercase().chars().collect();
        let mut seen = HashSet::new();
        let mut res = self.parse_units(word, &word_lower, &mut seen);
        if let Some(_prob) = &self.prob {
            res = self.apply_prob(&word_lower, res);
        }
        res
    }

    /// `morph.parse` for an already-lowercased char buffer (recursive unit
    /// entry points pass `word_lower` slices as both word and word_lower).
    fn morph_parse_chars(&self, word_lower: &[char]) -> Vec<RawParse> {
        let mut seen = HashSet::new();
        let mut res = self.parse_units("", word_lower, &mut seen);
        if let Some(_prob) = &self.prob {
            res = self.apply_prob(word_lower, res);
        }
        res
    }

    fn parse_units(
        &self,
        word: &str,
        word_lower: &[char],
        seen: &mut HashSet<SeenKey>,
    ) -> Vec<RawParse> {
        let mut res: Vec<RawParse> = Vec::new();
        for unit in &self.units {
            match unit.kind {
                UnitKind::Dict => self.parse_dict(word_lower, res.as_mut()),
                UnitKind::InitialFirstName => {
                    self.parse_initials(word, word_lower, &self.tag_first_initials, res.as_mut())
                }
                UnitKind::InitialPatronymic => {
                    self.parse_initials(word, word_lower, &self.tag_patronymic_initials, res.as_mut())
                }
                UnitKind::Number => self.parse_number(word, word_lower, res.as_mut()),
                UnitKind::Punct => self.parse_punct(word, word_lower, res.as_mut()),
                UnitKind::Roman => self.parse_roman(word, word_lower, res.as_mut()),
                UnitKind::Latin => self.parse_latin(word, word_lower, res.as_mut()),
                UnitKind::HyphenParticle => {
                    self.parse_hyphen_particle(word_lower, seen, res.as_mut())
                }
                UnitKind::HyphenAdverb => {
                    self.parse_hyphen_adverb(word, word_lower, res.as_mut())
                }
                UnitKind::Hyphenated => self.parse_hyphenated(word_lower, seen, res.as_mut()),
                UnitKind::KnownPrefix => self.parse_known_prefix(word_lower, seen, res.as_mut()),
                UnitKind::UnknownPrefix => {
                    self.parse_unknown_prefix(word_lower, seen, res.as_mut())
                }
                UnitKind::KnownSuffix => self.parse_known_suffix(word_lower, seen, res.as_mut()),
                UnitKind::Unkn => self.parse_unkn(word, word_lower, seen, res.as_mut()),
            }
            if unit.terminal && !res.is_empty() {
                break;
            }
        }
        res
    }

    /// `ProbabilityEstimator.apply_to_parses`.
    fn apply_prob(&self, word_lower: &[char], mut res: Vec<RawParse>) -> Vec<RawParse> {
        let prob = self.prob.as_ref().unwrap();
        if res.is_empty() {
            return res;
        }
        let probs: Vec<f64> = res
            .iter()
            .map(|p| prob.prob(word_lower, &p.tag.str_))
            .collect();
        // Python 3.12's builtin sum() uses Neumaier compensated summation
        // for floats (CPython bltinmodule.c builtin_sum_impl) — naive
        // accumulation differs in the last ULP, which shows up in the
        // normalized scores.
        let sum: f64 = py_sum_f64(probs.iter().copied());
        if sum == 0.0 {
            // no P(t|w) information available; return normalized estimate
            let score_sum: f64 = py_sum_f64(res.iter().map(|p| p.score));
            let k = 1.0 / score_sum;
            for p in res.iter_mut() {
                p.score *= k;
            }
            res
        } else {
            // replace score with P(t|w) probability, sort desc (stable)
            for (p, prob) in res.iter_mut().zip(probs) {
                p.score = prob;
            }
            res.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            res
        }
    }

    // ---- units ----------------------------------------------------------

    /// `DictionaryAnalyzer.parse` — appends raw (no dedup), score 1.0.
    fn parse_dict(&self, word_lower: &[char], res: &mut Vec<RawParse>) {
        let items = words_similar_items(&self.dict.words, word_lower, &self.replaces);
        for (fixed_word, records) in items {
            for record in records {
                let para_id = record[0] as usize;
                let idx = record[1] as usize;
                let normal_form = self.dict.build_normal_form(para_id, idx, &fixed_word);
                let tag = self.dict.build_tag_info(para_id, idx);
                res.push(RawParse {
                    word: fixed_word.clone(),
                    tag,
                    normal_form,
                    score: 1.0,
                    stack: Arc::new([Method::Dict {
                        word: fixed_word.clone(),
                        para_id,
                        idx,
                    }]),
                });
            }
        }
    }

    /// `_InitialsAnalyzer.parse` — single uppercase Cyrillic letter.
    fn parse_initials(
        &self,
        word: &str,
        word_lower: &[char],
        tags: &[Arc<Tag>],
        res: &mut Vec<RawParse>,
    ) {
        let in_letters = {
            let mut chars = word.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => self.config.initial_letters.contains(c),
                _ => false,
            }
        };
        if !in_letters {
            return;
        }
        for tag in tags {
            res.push(RawParse {
                word: word_lower.to_vec(),
                tag: tag.clone(),
                normal_form: word_lower.to_vec(),
                score: 0.1,
                stack: Arc::new([Method::Word(word.chars().collect())]),
            });
        }
    }

    /// `NumberAnalyzer.parse` — NUMB,intg / NUMB,real, score 0.9.
    fn parse_number(&self, word: &str, word_lower: &[char], res: &mut Vec<RawParse>) {
        let shape = if py_int_parses(word) {
            Some(true)
        } else if py_float_parses(&word.replace(',', ".")) {
            Some(false)
        } else {
            None
        };
        if let Some(is_int) = shape {
            res.push(RawParse {
                word: word_lower.to_vec(),
                tag: if is_int {
                    self.tag_num_int.clone()
                } else {
                    self.tag_num_real.clone()
                },
                normal_form: word_lower.to_vec(),
                score: 0.9,
                stack: Arc::new([Method::Word(word.chars().collect())]),
            });
        }
    }

    /// `PunctuationAnalyzer.parse` — PNCT, score 0.9.
    fn parse_punct(&self, word: &str, word_lower: &[char], res: &mut Vec<RawParse>) {
        if is_punctuation(word) {
            res.push(RawParse {
                word: word_lower.to_vec(),
                tag: self.tag_punct.clone(),
                normal_form: word_lower.to_vec(),
                score: 0.9,
                stack: Arc::new([Method::Word(word.chars().collect())]),
            });
        }
    }

    /// `RomanNumberAnalyzer.parse` — ROMN, score 0.9.
    fn parse_roman(&self, word: &str, word_lower: &[char], res: &mut Vec<RawParse>) {
        if is_roman_number(word) {
            res.push(RawParse {
                word: word_lower.to_vec(),
                tag: self.tag_roman.clone(),
                normal_form: word_lower.to_vec(),
                score: 0.9,
                stack: Arc::new([Method::Word(word.chars().collect())]),
            });
        }
    }

    /// `LatinAnalyzer.parse` — LATN, score 0.9.
    fn parse_latin(&self, word: &str, word_lower: &[char], res: &mut Vec<RawParse>) {
        if is_latin(word) {
            res.push(RawParse {
                word: word_lower.to_vec(),
                tag: self.tag_latin.clone(),
                normal_form: word_lower.to_vec(),
                score: 0.9,
                stack: Arc::new([Method::Word(word.chars().collect())]),
            });
        }
    }

    /// `HyphenSeparatedParticleAnalyzer.parse`, score multiplier 0.9. At most
    /// one particle split is considered (the matching particle in config
    /// order; the loop breaks after it).
    fn parse_hyphen_particle(
        &self,
        word_lower: &[char],
        seen: &mut HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        if !word_lower.contains(&'-') {
            return;
        }
        for particle in self.config.particles_after_hyphen {
            let pchars: Vec<char> = particle.chars().collect();
            if !ends_with(word_lower, &pchars) {
                continue;
            }
            let unsuffixed_len = word_lower.len() - pchars.len();
            if unsuffixed_len == 0 {
                continue;
            }
            let unsuffixed = &word_lower[..unsuffixed_len];
            for p in self.morph_parse_chars(unsuffixed) {
                let mut word = p.word.clone();
                word.extend_from_slice(&pchars);
                let mut normal_form = p.normal_form.clone();
                normal_form.extend_from_slice(&pchars);
                let mut stack = p.stack.as_ref().to_vec();
                stack.push(Method::Particle(pchars.clone()));
                add_parse_if_not_seen(
                    RawParse {
                        word,
                        tag: p.tag.clone(),
                        normal_form,
                        score: p.score * 0.9,
                        stack: Arc::from(stack),
                    },
                    res,
                    seen,
                );
            }
            // If a word ends with one of the particles, it can't end with
            // another one.
            break;
        }
    }

    /// `HyphenAdverbAnalyzer.parse` — "по-" adverbs, ADVB, score 0.7.
    /// Python adds the full 5-tuple to `seen_parses`, which can never match
    /// a reduced 3-tuple key — a documented no-op skipped here.
    fn parse_hyphen_adverb(&self, word: &str, word_lower: &[char], res: &mut Vec<RawParse>) {
        if !self.hyphen_adverb_should_parse(word_lower) {
            return;
        }
        res.push(RawParse {
            word: word_lower.to_vec(),
            tag: self.tag_advb.clone(),
            normal_form: word_lower.to_vec(),
            score: 0.7,
            stack: Arc::new([Method::Word(word.chars().collect())]),
        });
    }

    fn hyphen_adverb_should_parse(&self, word_lower: &[char]) -> bool {
        if word_lower.len() < 5 || !starts_with(word_lower, &['п', 'о', '-']) {
            return false;
        }
        let rest = chars_to_string(&word_lower[3..]);
        let tags = self.morph_tag_str(&rest);
        // any({'ADJF', 'sing', 'datv'} in tag for tag in tags)
        tags.iter()
            .any(|t| t.contains("ADJF") && t.contains("sing") && t.contains("datv"))
    }

    /// `HyphenatedWordsAnalyzer.parse`, score multiplier 0.75.
    fn parse_hyphenated(
        &self,
        word_lower: &[char],
        _seen: &mut HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        if !self.hyphenated_should_parse(word_lower) {
            return;
        }
        let hyphen_pos = word_lower.iter().position(|&c| c == '-').unwrap();
        let left = &word_lower[..hyphen_pos];
        let right = &word_lower[hyphen_pos + 1..];

        let left_parses = self.morph_parse_chars(left);
        let right_parses = self.morph_parse_chars(right);

        // Step 2: both parts inflect alike (`_parse_as_variable_both`).
        let right_features: Vec<HashSet<Arc<str>>> = right_parses
            .iter()
            .map(|p| p.tag.similarity_features())
            .collect();
        for left_parse in &left_parses {
            if left_parse.tag.is_unknown() {
                continue;
            }
            let left_feat = left_parse.tag.similarity_features();
            for (right_parse, right_feat) in right_parses.iter().zip(&right_features) {
                if &left_feat != right_feat {
                    continue;
                }
                let mut word = left_parse.word.clone();
                word.push('-');
                word.extend_from_slice(&right_parse.word);
                let mut normal_form = left_parse.normal_form.clone();
                normal_form.push('-');
                normal_form.extend_from_slice(&right_parse.normal_form);
                res.push(RawParse {
                    word,
                    tag: left_parse.tag.clone(),
                    normal_form,
                    score: left_parse.score * 0.75,
                    stack: Arc::new([
                        Method::HyphVar {
                            left: left_parse.stack.clone(),
                            right: right_parse.stack.clone(),
                        },
                    ]),
                });
            }
        }

        // Step 1: left part is an immutable prefix (`_parse_as_fixed_left`).
        for right_parse in &right_parses {
            if right_parse.tag.is_unknown() {
                continue;
            }
            let mut word = left.to_vec();
            word.push('-');
            word.extend_from_slice(&right_parse.word);
            let mut normal_form = left.to_vec();
            normal_form.push('-');
            normal_form.extend_from_slice(&right_parse.normal_form);
            res.push(RawParse {
                word,
                tag: right_parse.tag.clone(),
                normal_form,
                score: right_parse.score * 0.75,
                stack: Arc::new([Method::HyphFixedLeft {
                    left: left.to_vec(),
                    right: right_parse.stack.clone(),
                }]),
            });
        }
    }

    fn hyphenated_should_parse(&self, word_lower: &[char]) -> bool {
        if !word_lower.contains(&'-') {
            return false;
        }
        let stripped = word_lower
            .iter()
            .copied()
            .skip_while(|&c| c == '-')
            .collect::<Vec<_>>();
        let stripped = {
            let mut v = stripped;
            while let Some(&'-') = v.last() {
                v.pop();
            }
            v
        };
        if stripped != word_lower {
            // don't handle words that start or end with a hyphen
            return false;
        }
        if stripped.iter().filter(|&&c| c == '-').count() != 1 {
            // require exactly 1 hyphen, in the middle of the word
            return false;
        }
        if self.has_skip_prefix(word_lower) {
            // such words should really be parsed by KnownPrefixAnalyzer
            return false;
        }
        true
    }

    fn has_skip_prefix(&self, word_lower: &[char]) -> bool {
        self.known_prefixes
            .iter()
            .any(|p| starts_with(word_lower, p))
    }

    /// `KnownPrefixAnalyzer.parse`, score multiplier 0.75, min remainder 3.
    fn parse_known_prefix(
        &self,
        word_lower: &[char],
        seen: &mut HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        for (prefix, unprefixed_word) in self.known_prefix_possible_splits(word_lower) {
            for p in self.morph_parse_chars(&unprefixed_word) {
                if !p.tag.is_productive() {
                    continue;
                }
                let mut word = prefix.clone();
                word.extend_from_slice(&p.word);
                let mut normal_form = prefix.clone();
                normal_form.extend_from_slice(&p.normal_form);
                let mut stack = p.stack.as_ref().to_vec();
                stack.push(Method::Prefix(prefix.clone()));
                add_parse_if_not_seen(
                    RawParse {
                        word,
                        tag: p.tag.clone(),
                        normal_form,
                        score: p.score * 0.75,
                        stack: Arc::from(stack),
                    },
                    res,
                    seen,
                );
            }
        }
    }

    fn known_prefix_possible_splits(&self, word_lower: &[char]) -> Vec<(Vec<char>, Vec<char>)> {
        // PythonPrefixMatcher.prefixes (config order), then a STABLE sort by
        // length descending.
        let mut word_prefixes: Vec<&Vec<char>> = self
            .known_prefixes
            .iter()
            .filter(|p| starts_with(word_lower, p))
            .collect();
        word_prefixes.sort_by_key(|p| std::cmp::Reverse(p.len()));
        let mut out = Vec::new();
        for prefix in word_prefixes {
            let unprefixed_word = word_lower[prefix.len()..].to_vec();
            if unprefixed_word.len() < 3 {
                // min_remainder_length
                continue;
            }
            out.push((prefix.clone(), unprefixed_word));
        }
        out
    }

    /// `UnknownPrefixAnalyzer.parse`, score multiplier 0.5; suffix parsed by
    /// the bare dictionary (no estimator, no recursion).
    fn parse_unknown_prefix(
        &self,
        word_lower: &[char],
        seen: &mut HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        for (prefix, unprefixed_word) in word_splits(word_lower, 3, 5) {
            let mut dict_res = Vec::new();
            self.parse_dict(&unprefixed_word, dict_res.as_mut());
            for p in dict_res {
                if !p.tag.is_productive() {
                    continue;
                }
                let mut word = prefix.clone();
                word.extend_from_slice(&p.word);
                let mut normal_form = prefix.clone();
                normal_form.extend_from_slice(&p.normal_form);
                let mut stack = p.stack.as_ref().to_vec();
                stack.push(Method::Prefix(prefix.clone()));
                add_parse_if_not_seen(
                    RawParse {
                        word,
                        tag: p.tag.clone(),
                        normal_form,
                        score: p.score * 0.5,
                        stack: Arc::from(stack),
                    },
                    res,
                    seen,
                );
            }
        }
    }

    /// `KnownSuffixAnalyzer.parse`, score multiplier 0.5, min word length 4.
    fn parse_known_suffix(
        &self,
        word_lower: &[char],
        seen: &mut HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        if word_lower.len() < 4 {
            return;
        }
        // smoothing
        let mut total_counts = vec![1usize; self.dict.paradigm_prefixes.len()];
        let mut pending: Vec<(usize, Vec<char>, Arc<Tag>, Vec<char>, usize, MethodStack)> =
            Vec::new();

        for (prefix_id, prefix) in &self.paradigm_prefixes_reversed {
            if !starts_with(word_lower, prefix) {
                continue;
            }
            let suffixes_dawg = &self.dict.prediction_suffixes_dawgs[*prefix_id];
            for &i in &self.prediction_splits {
                let split_at = word_lower.len().saturating_sub(i);
                let word_start = &word_lower[..split_at];
                let word_end = &word_lower[split_at..];

                let para_data =
                    prediction_similar_items(suffixes_dawg, word_end, &self.replaces);
                for (fixed_suffix, records) in para_data {
                    let mut fixed_word = word_start.to_vec();
                    fixed_word.extend_from_slice(&fixed_suffix);
                    for record in records {
                        let cnt = record[0] as usize;
                        let para_id = record[1] as usize;
                        let idx = record[2] as usize;
                        let tag = self.dict.build_tag_info(para_id, idx);

                        // skip non-productive tags
                        if !tag.is_productive() {
                            continue;
                        }

                        total_counts[*prefix_id] += cnt;

                        // avoid duplicate parses
                        let key: SeenKey = (fixed_word.clone(), tag.str_.as_str().into(), ParaId::Id(para_id));
                        if seen.contains(&key) {
                            continue;
                        }
                        seen.insert(key);

                        let normal_form = self.dict.build_normal_form(para_id, idx, &fixed_word);
                        let stack: MethodStack = Arc::from(vec![
                            Method::Dict {
                                word: fixed_word.clone(),
                                para_id,
                                idx,
                            },
                            Method::Suffix(fixed_suffix.clone()),
                        ]);
                        pending.push((cnt, fixed_word.clone(), tag, normal_form, *prefix_id, stack));
                    }
                }

                if total_counts[*prefix_id] > 1 {
                    break;
                }
            }
        }

        let mut out: Vec<RawParse> = pending
            .into_iter()
            .map(|(cnt, word, tag, normal_form, prefix_id, stack)| RawParse {
                word,
                tag,
                normal_form,
                score: cnt as f64 / total_counts[prefix_id] as f64 * 0.5,
                stack,
            })
            .collect();
        // result.sort(key=_cnt_getter, reverse=True) — stable, by score
        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        res.extend(out);
    }

    /// `UnknAnalyzer.parse` — UNKN, score 1.0, only when nothing was seen.
    fn parse_unkn(
        &self,
        word: &str,
        word_lower: &[char],
        seen: &HashSet<SeenKey>,
        res: &mut Vec<RawParse>,
    ) {
        if !seen.is_empty() {
            return;
        }
        res.push(RawParse {
            word: word_lower.to_vec(),
            tag: self.tag_unkn.clone(),
            normal_form: word_lower.to_vec(),
            score: 1.0,
            stack: Arc::new([Method::Word(word.chars().collect())]),
        });
    }

    // ---- MorphAnalyzer.tag (only consumed by the hyphen-adverb check) ---

    fn morph_tag_str(&self, word: &str) -> Vec<Arc<Tag>> {
        let word_lower: Vec<char> = word.to_lowercase().chars().collect();
        let mut seen_tags: HashSet<Arc<str>> = HashSet::new();
        let mut res: Vec<Arc<Tag>> = Vec::new();
        for unit in &self.units {
            match unit.kind {
                UnitKind::Dict => self.tag_dict(&word_lower, res.as_mut()),
                UnitKind::InitialFirstName => {
                    self.tag_initials(word, &self.tag_first_initials, &mut seen_tags, res.as_mut())
                }
                UnitKind::InitialPatronymic => {
                    self.tag_initials(word, &self.tag_patronymic_initials, &mut seen_tags, res.as_mut())
                }
                UnitKind::Number => self.tag_shape(word, |w| {
                    if py_int_parses(w) {
                        Some(self.tag_num_int.clone())
                    } else if py_float_parses(&w.replace(',', ".")) {
                        Some(self.tag_num_real.clone())
                    } else {
                        None
                    }
                }, &mut seen_tags, res.as_mut()),
                UnitKind::Punct => self.tag_shape(word, |w| {
                    is_punctuation(w).then(|| self.tag_punct.clone())
                }, &mut seen_tags, res.as_mut()),
                UnitKind::Roman => self.tag_shape(word, |w| {
                    is_roman_number(w).then(|| self.tag_roman.clone())
                }, &mut seen_tags, res.as_mut()),
                UnitKind::Latin => self.tag_shape(word, |w| {
                    is_latin(w).then(|| self.tag_latin.clone())
                }, &mut seen_tags, res.as_mut()),
                UnitKind::HyphenParticle => {
                    self.tag_hyphen_particle(&word_lower, res.as_mut())
                }
                UnitKind::HyphenAdverb => {
                    self.tag_hyphen_adverb(&word_lower, &mut seen_tags, res.as_mut())
                }
                UnitKind::Hyphenated => {
                    // base tag(): parse with a fresh seen set, dedup tags
                    let mut fresh_seen = HashSet::new();
                    let mut parses = Vec::new();
                    self.parse_hyphenated(&word_lower, &mut fresh_seen, parses.as_mut());
                    for p in parses {
                        add_tag_if_not_seen(p.tag, res.as_mut(), &mut seen_tags);
                    }
                }
                UnitKind::KnownPrefix => self.tag_known_prefix(&word_lower, &mut seen_tags, res.as_mut()),
                UnitKind::UnknownPrefix => {
                    self.tag_unknown_prefix(&word_lower, &mut seen_tags, res.as_mut())
                }
                UnitKind::KnownSuffix => self.tag_known_suffix(&word_lower, res.as_mut()),
                UnitKind::Unkn => {
                    if seen_tags.is_empty() {
                        res.push(self.tag_unkn.clone());
                    }
                }
            }
            if unit.terminal && !res.is_empty() {
                break;
            }
        }
        if let Some(prob) = &self.prob {
            // apply_to_tags: sort by prob desc (stable); order is not
            // observable through the `any(...)` consumers but kept faithful.
            res.sort_by(|a, b| {
                prob.prob(&word_lower, &b.str_)
                    .partial_cmp(&prob.prob(&word_lower, &a.str_))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        res
    }

    fn tag_dict(&self, word_lower: &[char], res: &mut Vec<Arc<Tag>>) {
        let items = words_similar_items(&self.dict.words, word_lower, &self.replaces);
        for (_fixed_word, records) in items {
            for record in records {
                let para_id = record[0] as usize;
                let idx = record[1] as usize;
                res.push(self.dict.build_tag_info(para_id, idx));
            }
        }
    }

    fn tag_initials(
        &self,
        word: &str,
        tags: &[Arc<Tag>],
        seen_tags: &mut HashSet<Arc<str>>,
        res: &mut Vec<Arc<Tag>>,
    ) {
        let single = {
            let mut chars = word.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            }
        };
        if let Some(c) = single {
            if self.config.initial_letters.contains(c) {
                for tag in tags {
                    add_tag_if_not_seen(tag.clone(), res, seen_tags);
                }
            }
        }
    }

    fn tag_shape(
        &self,
        word: &str,
        check: impl Fn(&str) -> Option<Arc<Tag>>,
        seen_tags: &mut HashSet<Arc<str>>,
        res: &mut Vec<Arc<Tag>>,
    ) {
        if let Some(tag) = check(word) {
            add_tag_if_not_seen(tag, res, seen_tags);
        }
    }

    fn tag_hyphen_particle(&self, word_lower: &[char], res: &mut Vec<Arc<Tag>>) {
        if !word_lower.contains(&'-') {
            return;
        }
        for particle in self.config.particles_after_hyphen {
            let pchars: Vec<char> = particle.chars().collect();
            if !ends_with(word_lower, &pchars) {
                continue;
            }
            let unsuffixed_len = word_lower.len() - pchars.len();
            if unsuffixed_len == 0 {
                continue;
            }
            let rest = chars_to_string(&word_lower[..unsuffixed_len]);
            res.extend(self.morph_tag_str(&rest));
            break;
        }
    }

    fn tag_hyphen_adverb(
        &self,
        word_lower: &[char],
        seen_tags: &mut HashSet<Arc<str>>,
        res: &mut Vec<Arc<Tag>>,
    ) {
        if !self.hyphen_adverb_should_parse(word_lower) || seen_tags.contains("ADVB") {
            return;
        }
        seen_tags.insert(self.tag_advb.str_.as_str().into());
        res.push(self.tag_advb.clone());
    }

    fn tag_known_prefix(
        &self,
        word_lower: &[char],
        seen_tags: &mut HashSet<Arc<str>>,
        res: &mut Vec<Arc<Tag>>,
    ) {
        for (_prefix, unprefixed_word) in self.known_prefix_possible_splits(word_lower) {
            let rest = chars_to_string(&unprefixed_word);
            for tag in self.morph_tag_str(&rest) {
                if !tag.is_productive() {
                    continue;
                }
                add_tag_if_not_seen(tag, res, seen_tags);
            }
        }
    }

    fn tag_unknown_prefix(
        &self,
        word_lower: &[char],
        seen_tags: &mut HashSet<Arc<str>>,
        res: &mut Vec<Arc<Tag>>,
    ) {
        for (_prefix, unprefixed_word) in word_splits(word_lower, 3, 5) {
            let mut dict_tags = Vec::new();
            self.tag_dict(&unprefixed_word, dict_tags.as_mut());
            for tag in dict_tags {
                if !tag.is_productive() {
                    continue;
                }
                add_tag_if_not_seen(tag, res, seen_tags);
            }
        }
    }

    fn tag_known_suffix(&self, word_lower: &[char], res: &mut Vec<Arc<Tag>>) {
        if word_lower.len() < 4 {
            return;
        }
        let mut found: Vec<(usize, Arc<Tag>)> = Vec::new();
        let mut seen_tags: HashSet<Arc<str>> = HashSet::new();
        for (_prefix_id, prefix) in &self.paradigm_prefixes_reversed {
            if !starts_with(word_lower, prefix) {
                continue;
            }
            let suffixes_dawg = &self.dict.prediction_suffixes_dawgs[*_prefix_id];
            for &i in &self.prediction_splits {
                let split_at = word_lower.len().saturating_sub(i);
                let word_end = &word_lower[split_at..];
                let para_data =
                    prediction_similar_items(suffixes_dawg, word_end, &self.replaces);
                let mut found_any = false;
                for (_fixed_suffix, records) in para_data {
                    for record in records {
                        let cnt = record[0] as usize;
                        let para_id = record[1] as usize;
                        let idx = record[2] as usize;
                        let tag = self.dict.build_tag_info(para_id, idx);
                        if !tag.is_productive() {
                            continue;
                        }
                        found_any = true;
                        add_tag_if_not_seen_record(cnt, tag, &mut found, &mut seen_tags);
                    }
                }
                if found_any {
                    break;
                }
            }
        }
        // result.sort(reverse=True) on (cnt, tag) pairs
        found.sort_by(|a, b| {
            b.0.cmp(&a.0).then_with(|| tag_tuple_cmp(&b.1, &a.1))
        });
        res.extend(found.into_iter().map(|(_cnt, tag)| tag));
    }
}

// ---- shared helpers ---------------------------------------------------------

/// Python 3.12+ builtin `sum()` over floats: Neumaier compensated summation
/// (CPython `Modules/bltinmodule.c`, float branch). pymorphy3's
/// ProbabilityEstimator relies on `sum()` for `sum(probs)` and the
/// score-normalization `k = 1.0 / sum(scores)`; plain accumulation drifts
/// by 1 ULP.
fn py_sum_f64(values: impl Iterator<Item = f64>) -> f64 {
    let mut p = 0.0f64;
    let mut c = 0.0f64;
    for x in values {
        let t = p + x;
        if p.abs() >= x.abs() {
            c += (p - t) + x;
        } else {
            c += (x - t) + p;
        }
        p = t;
    }
    p + c
}

fn chars_to_string(chars: &[char]) -> String {
    chars.iter().collect()
}

fn starts_with(hay: &[char], needle: &[char]) -> bool {
    hay.len() >= needle.len() && hay[..needle.len()] == *needle
}

fn ends_with(hay: &[char], needle: &[char]) -> bool {
    hay.len() >= needle.len() && hay[hay.len() - needle.len()..] == *needle
}

/// `pymorphy3.utils.word_splits(word, min_reminder=3, max_prefix_length=5)`.
fn word_splits(word: &[char], min_reminder: usize, max_prefix_length: usize) -> Vec<(Vec<char>, Vec<char>)> {
    let len = word.len();
    let max_split = max_prefix_length.min(len.saturating_sub(min_reminder));
    (1..=max_split)
        .map(|i| (word[..i].to_vec(), word[i..].to_vec()))
        .collect()
}

/// `units.utils.add_parse_if_not_seen`.
fn add_parse_if_not_seen(
    parse: RawParse,
    res: &mut Vec<RawParse>,
    seen: &mut HashSet<SeenKey>,
) {
    let key: SeenKey = (
        parse.word.clone(),
        parse.tag.str_.as_str().into(),
        para_id_of(&parse.stack),
    );
    if seen.contains(&key) {
        return;
    }
    seen.insert(key);
    res.push(parse);
}

/// `units.utils.add_tag_if_not_seen` (tags dedup by tag string).
fn add_tag_if_not_seen(
    tag: Arc<Tag>,
    res: &mut Vec<Arc<Tag>>,
    seen_tags: &mut HashSet<Arc<str>>,
) {
    let key: Arc<str> = tag.str_.as_str().into();
    if seen_tags.contains(&key) {
        return;
    }
    seen_tags.insert(key);
    res.push(tag);
}

/// KnownSuffix.tag helper: (cnt, tag) pair dedup.
fn add_tag_if_not_seen_record(
    cnt: usize,
    tag: Arc<Tag>,
    found: &mut Vec<(usize, Arc<Tag>)>,
    seen_tags: &mut HashSet<Arc<str>>,
) {
    let key: Arc<str> = tag.str_.as_str().into();
    if seen_tags.contains(&key) {
        return;
    }
    seen_tags.insert(key);
    found.push((cnt, tag));
}

/// OpencorporaTag ordering: grammemes tuple comparison.
fn tag_tuple_cmp(a: &Tag, b: &Tag) -> std::cmp::Ordering {
    a.grammemes.cmp(&b.grammemes)
}
