"""CPython set-order simulation tuning: compare a Python model of the C set
against the real set() over the fuzz corpus, so the exact constants can be
nailed down before porting back to Rust.
Run: .venv/bin/python -I scratch/entityruler/sim_check.py
"""
import json

M64 = (1 << 64) - 1
XX1 = 11400714785074694791
XX2 = 14029467366897019727
XX5 = 2870177450012600261
MOD61 = (1 << 61) - 1
LINEAR_PROBES = 9
PERTURB_SHIFT = 5
MINSIZE = 8


def int_hash(v):
    return v % MOD61


def tuple3_hash(t):
    acc = XX5
    for lane in t:
        lane = int_hash(lane)
        acc = (acc + lane * XX2) & M64
        acc = ((acc << 31) | (acc >> 33)) & M64  # rotate left 31
        acc = (acc * XX1) & M64
    acc = (acc + (3 ^ (XX5 ^ 3527539))) & M64
    if acc == M64:
        return 1546275796
    return acc


def sim(entries, tail_xor=True, resize_mult=4, shift_then=True):
    slots = [None] * MINSIZE
    size = MINSIZE
    fill = used = 0

    def probe_insert(slots, h, idx):
        mask = len(slots) - 1
        i = h & mask
        perturb = h
        while True:
            probes = LINEAR_PROBES if i + LINEAR_PROBES <= mask else 0
            for step in range(probes + 1):
                j = i + step
                if slots[j] is None:
                    slots[j] = (h, idx)
                    return False
                eh, held = slots[j]
                if eh == h and entries[held] == entries[idx]:
                    return True
            if shift_then:
                perturb >>= PERTURB_SHIFT
            i = (i * 5 + 1 + perturb) & mask
            if not shift_then:
                perturb >>= PERTURB_SHIFT

    for idx in range(len(entries)):
        h = tuple3_hash(entries[idx])
        if not probe_insert(slots, h, idx):
            fill += 1
            used += 1
        mask = size - 1
        if fill * 5 >= mask * 3:
            minused = used * resize_mult
            newsize = MINSIZE
            while newsize <= minused:
                newsize <<= 1
            old = slots
            slots = [None] * newsize
            size = newsize
            for slot in old:
                if slot is not None:
                    probe_insert(slots, slot[0], slot[1])
    return [entries[s[1]] for s in slots if s is not None]


fuzz = json.load(open("/Users/sienna/Development/spacy-rs/crates/spacy-pipeline/tests/fixtures/entityruler_set_order.json"))

# First: validate tuple3_hash against Python's hash()
bad_hash = 0
for case in fuzz[:20]:
    for (k, s, e) in case["entries"][:5]:
        py_h = hash((k, s, e)) & M64
        mine = tuple3_hash((k, s, e))
        if py_h != mine:
            bad_hash += 1
            if bad_hash <= 3:
                print("hash mismatch", (k, s, e), "py", hex(py_h), "sim", hex(mine))
print("hash mismatches:", bad_hash)

fails = 0
for t, case in enumerate(fuzz):
    entries = [tuple(x) for x in case["entries"]]
    want = [tuple(case["entries"][i]) for i in case["order"]]
    got = sim(entries)
    if got != want:
        fails += 1
        if fails <= 2:
            print("trial", t, "FAIL")
            print("  entries:", entries)
            print("  want:", want)
            print("  got: ", got)
print("sim fails:", fails, "/", len(fuzz))
