//! Thinc's embedding key hashing, ported from
//! `thinc/backends/numpy_ops.pyx::MurmurHash3_x86_128_uint64` (v10.0.0).
//!
//! This is a MurmurHash3_x64_128-style mix over a single 8-byte block with
//! `h1` starting at 0, and the usual `rotl(h1,31); h1 += h2; h1 = h1*5+c`
//! body step omitted. It is *not* spaCy's StringStore hash (MurmurHash64A,
//! seed 1) and is intentionally implemented independently here.

/// Hash a 64-bit id with a 32-bit seed into 4 uint32 keys, exactly as thinc's
/// CPU kernel does (`ops.hash(ids, seed)` returns an (n, 4) uint32 matrix).
#[inline]
pub fn thinc_hash4(val: u64, seed: u32) -> [u32; 4] {
    let mut h1: u64 = val;
    h1 = h1.wrapping_mul(0x87c3_7b91_1142_53d5);
    h1 = h1.rotate_left(31);
    h1 = h1.wrapping_mul(0x4cf5_ad43_2745_937f);
    h1 ^= seed as u64;
    h1 ^= 8;
    let mut h2: u64 = seed as u64;
    h2 ^= 8;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    // fmix64
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h2 ^= h2 >> 33;

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    [h1 as u32, (h1 >> 32) as u32, h2 as u32, (h2 >> 32) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_spread() {
        // Known-good check: the same (id, seed) pair must always produce the
        // same keys, distinct seeds must produce distinct keys, and the low
        // bits must be exercised (numeric ids differ).
        let a = thinc_hash4(42, 8);
        let b = thinc_hash4(42, 8);
        let c = thinc_hash4(43, 8);
        let d = thinc_hash4(42, 9);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }
}
