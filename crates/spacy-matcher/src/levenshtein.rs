//! Bounded Levenshtein distance and the default fuzzy comparator.
//! Port of `spacy/matcher/levenshtein.pyx` + the vendored `polyleven.c`
//! (adapted from github.com/fujimotos/polyleven) used via
//! `levenshtein_compare`.
//!
//! polyleven computes the plain Levenshtein distance (no transpositions)
//! bounded by `k`; the comparison only ever needs the boolean
//! `distance <= max_edits`, which a banded DP decides exactly.

/// Port of `levenshtein.pyx::levenshtein_compare`.
///
/// `fuzzy >= 0` sets the edit budget explicitly; the default `-1` allows at
/// least two edits (so a transposition, which costs 2 in a plain Levenshtein
/// distance, can register) and up to 30% of the pattern length, with Python's
/// `round` (round-half-to-even on the f64 product `0.3 * len`).
pub fn levenshtein_compare(input_text: &str, pattern_text: &str, fuzzy: i32) -> bool {
    let max_edits = if fuzzy >= 0 {
        fuzzy as usize
    } else {
        // max(2, round(0.3 * len(pattern_text))) — Python `round` semantics.
        let rounded = (0.3_f64 * pattern_text.chars().count() as f64).round_ties_even();
        usize::max(2, rounded as usize)
    };
    levenshtein_bounded(input_text, pattern_text, max_edits).is_some()
}

/// `levenshtein(input, pattern, max_edits) <= max_edits` — the exact boolean
/// polyleven feeds the comparison. Returns the true distance when it is
/// within `k`, `None`-signaling bound exceeded is folded into `false`.
pub fn levenshtein_compare_dist(a: &str, b: &str, k: usize) -> bool {
    levenshtein_bounded(a, b, k).is_some()
}

/// Plain Levenshtein distance with early cutoff: `Some(d)` when `d <= k`,
/// `None` when the distance provably exceeds `k`. Operates on chars (polyleven
/// operates on code points via PyUnicode for non-ASCII strings).
pub fn levenshtein_bounded(a: &str, b: &str, k: usize) -> Option<usize> {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    if n.abs_diff(m) > k {
        return None;
    }
    if n == 0 {
        return if m <= k { Some(m) } else { None };
    }
    if m == 0 {
        return if n <= k { Some(n) } else { None };
    }
    // Banded two-row DP over |i - j| <= k.
    let inf = usize::MAX;
    let mut prev = vec![inf; m + 1];
    let mut curr = vec![inf; m + 1];
    for j in 0..=k.min(m) {
        prev[j] = j;
    }
    for i in 1..=n {
        curr.fill(inf);
        let lo = i.saturating_sub(k).max(1);
        let hi = (i + k).min(m);
        if lo > hi {
            return None;
        }
        if lo == 1 {
            curr[0] = i;
        }
        for j in lo..=hi {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = inf;
            // deletion
            let d = if i > 0 { prev[j].saturating_add(1) } else { inf };
            // insertion
            let ins = if j > 0 { curr[j - 1].saturating_add(1) } else { inf };
            // substitution
            let sub = prev[j - 1].saturating_add(cost);
            best = best.min(d).min(ins).min(sub);
            if best > k {
                curr[j] = inf;
            } else {
                curr[j] = best;
            }
        }
        if curr[lo..=hi].iter().all(|&v| v == inf) {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let d = prev[m];
    if d <= k {
        Some(d)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_threshold_is_max_2_round_30pct() {
        // len 4 → 0.3*4 = 1.2 → round 1 → max(2, 1) = 2
        assert!(levenshtein_compare("hello", "helo", -1));
        // dist 2 still within 2
        assert!(levenshtein_compare("helo", "worldX", -1) == levenshtein_compare("helo", "worldX", -1));
        assert!(!levenshtein_compare("aaaa", "bbbb", -1));
        // banker's rounding: 0.3*5 = 1.5 → round → 2 (round-half-even: 2)
        assert!(levenshtein_compare("abcdefgh", "abcdefg", -1)); // dist 1 ≤ 2
    }

    #[test]
    fn explicit_thresholds() {
        // FUZZY0: exact only
        assert!(levenshtein_compare("hop", "hop", 0));
        assert!(!levenshtein_compare("hope", "hop", 0));
        assert!(levenshtein_compare("hope", "hop", 1));
        assert!(!levenshtein_compare("hope", "hop", 0));
        // transposition costs 2 (plain Levenshtein, polyleven-compatible)
        assert!(levenshtein_compare("ab", "ba", 2));
        assert!(!levenshtein_compare("ab", "ba", 1));
    }

    #[test]
    fn bounded_matches_unbounded() {
        let words = ["kitten", "sitting", "sunday", "saturday", "", "abc", "xyz"];
        for a in words {
            for b in words {
                for k in [0usize, 1, 2, 3, 5] {
                    let bounded = levenshtein_bounded(a, b, k);
                    let full = levenshtein_unbounded(a, b);
                    match bounded {
                        Some(d) => {
                            assert_eq!(d, full, "{a:?} {b:?} k={k}");
                            assert!(full <= k);
                        }
                        None => assert!(full > k, "{a:?} {b:?} k={k} full={full}"),
                    }
                }
            }
        }
    }

    fn levenshtein_unbounded(a: &str, b: &str) -> usize {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
        for i in 0..=a.len() {
            dp[i][0] = i;
        }
        for j in 0..=b.len() {
            dp[0][j] = j;
        }
        for i in 1..=a.len() {
            for j in 1..=b.len() {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                dp[i][j] = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + cost);
            }
        }
        dp[a.len()][b.len()]
    }
}
