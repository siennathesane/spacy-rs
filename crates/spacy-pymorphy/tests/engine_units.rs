//! Unit tests for the self-contained pieces (no dictionaries needed).

use spacy_pymorphy::oc2ud;
use spacy_pymorphy::shapes::{
    is_latin, is_punctuation, is_roman_number, py_float_parses, py_int_parses,
};

#[test]
fn oc2ud_matches_spacy() {
    // Values AND dict-insertion order verified against
    // spacy.lang.ru.lemmatizer.oc2ud (grams outer, sorted gram_map inner).
    let (pos, morph) = oc2ud("NOUN,anim,masc sing,nomn");
    assert_eq!(pos, "NOUN");
    assert_eq!(
        morph,
        vec![
            ("Animacy".to_string(), "Anim".to_string()),
            ("Gender".to_string(), "Masc".to_string()),
            ("Number".to_string(), "Sing".to_string()),
            ("Case".to_string(), "Nom".to_string()),
        ]
    );

    let (pos, morph) = oc2ud("ADJF femn,sing,nomn");
    assert_eq!(pos, "ADJ");
    assert_eq!(
        morph,
        vec![
            ("Gender".to_string(), "Fem".to_string()),
            ("Number".to_string(), "Sing".to_string()),
            ("Case".to_string(), "Nom".to_string()),
        ]
    );

    // COMP maps to both Degree:Cmp and _POS:ADJ (sorted order: Degree first)
    let (pos, morph) = oc2ud("COMP");
    assert_eq!(pos, "ADJ");
    assert_eq!(morph, vec![("Degree".to_string(), "Cmp".to_string())]);

    let (pos, morph) = oc2ud("VERB,perf,tran plur,impr,excl");
    assert_eq!(pos, "VERB");
    assert_eq!(
        morph,
        vec![
            ("VerbForm".to_string(), "Fin".to_string()),
            ("Aspect".to_string(), "Perf".to_string()),
            ("Number".to_string(), "Plur".to_string()),
            ("Mood".to_string(), "Imp".to_string()),
            ("Person".to_string(), "2".to_string()),
        ]
    );

    let (pos, morph) = oc2ud("Apro sing,gen1");
    assert_eq!(pos, "DET");
    assert_eq!(
        morph,
        vec![
            ("Number".to_string(), "Sing".to_string()),
            ("Case".to_string(), "Gen".to_string()),
        ]
    );

    let (pos, _) = oc2ud("PREP");
    assert_eq!(pos, "ADP");

    let (pos, morph) = oc2ud("NOUN,anim,masc,Sgtm,Name Geox sing,nomn,Infr");
    assert_eq!(pos, "PROPN");
    assert_eq!(
        morph,
        vec![
            ("Animacy".to_string(), "Anim".to_string()),
            ("Gender".to_string(), "Masc".to_string()),
            ("Number".to_string(), "Sing".to_string()),
            ("Case".to_string(), "Nom".to_string()),
        ]
    );

    let (pos, _) = oc2ud("Auxt");
    assert_eq!(pos, "AUX");

    let (pos, morph) = oc2ud("NOUN,inan,Pltm");
    assert_eq!(pos, "NOUN");
    assert_eq!(
        morph,
        vec![
            ("Animacy".to_string(), "Inan".to_string()),
            ("Number".to_string(), "Ptan".to_string()),
        ]
    );

    let (pos, _) = oc2ud("UNKN");
    assert_eq!(pos, "X");
}

#[test]
fn shape_checks_match_python() {
    // is_roman_number: full-match regex, IGNORECASE (incl. backtracking)
    assert!(is_roman_number("II"));
    assert!(is_roman_number("ix"));
    assert!(is_roman_number("MCMXCIX"));
    assert!(is_roman_number("DCXC"));
    assert!(is_roman_number("DCC"));
    assert!(!is_roman_number("XIIIII"));
    assert!(!is_roman_number(""));
    assert!(!is_roman_number("IIX"));
    assert!(!is_roman_number("XMCM"));
    assert!(!is_roman_number("МОСКВА"));

    // is_latin
    assert!(is_latin("foo"));
    assert!(is_latin("123-FOO"));
    assert!(!is_latin("123"));
    assert!(!is_latin(":)"));
    assert!(!is_latin(""));
    assert!(!is_latin("ёж"));

    // is_punctuation
    assert!(is_punctuation(", "));
    assert!(is_punctuation("..!"));
    assert!(is_punctuation("«»"));
    assert!(!is_punctuation("x"));
    assert!(!is_punctuation(" "));
    assert!(!is_punctuation(""));

    // int()
    assert!(py_int_parses("12"));
    assert!(py_int_parses("-345"));
    assert!(py_int_parses(" 12 "));
    assert!(py_int_parses("+7"));
    assert!(py_int_parses("1_000"));
    assert!(!py_int_parses("12.4"));
    assert!(!py_int_parses("_12"));
    assert!(!py_int_parses("12_"));
    assert!(!py_int_parses("1__0"));
    assert!(!py_int_parses("xyz"));

    // float()
    assert!(py_float_parses("12.4"));
    assert!(py_float_parses("1e5"));
    assert!(py_float_parses(".5"));
    assert!(py_float_parses("5."));
    assert!(py_float_parses("-2.5e-3"));
    assert!(py_float_parses("inf"));
    assert!(py_float_parses("NaN"));
    assert!(py_float_parses("Infinity"));
    assert!(!py_float_parses("1e"));
    assert!(!py_float_parses("e5"));
    assert!(!py_float_parses("."));
    assert!(!py_float_parses(""));
    assert!(!py_float_parses("кот"));
}
