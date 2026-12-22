"""Verify that Rust-written Vectors.to_disk output is byte-compatible with
numpy/srsly. Run AFTER:
  SPACY_VECTORS_EXPORT_DIR=/tmp/rust_vectors_out cargo test -p spacy-vectors \
      export_dir_for_python_verifier
then:
  .venv/bin/python -I scratch/vectors/verify_rust_export.py /tmp/rust_vectors_out

Checks numpy.load on the `vectors` npy and srsly.msgpack_loads on `key2row`,
and compares against the Python-generated synthetic fixture table.
"""
import json
import os
import sys

import numpy as np
import srsly

FIX = "/Users/sienna/Development/spaCy-rs/crates/spacy-vectors/tests/fixtures"

out = sys.argv[1]
files = sorted(os.listdir(out))
assert files == ["key2row", "vectors", "vectors.cfg"], files

data = np.load(os.path.join(out, "vectors"))
py_data = np.load(os.path.join(FIX, "synthetic_vectors", "vectors"))
assert data.dtype == np.float32 and data.dtype.byteorder in ("<", "=", "|"), data.dtype
assert data.shape == py_data.shape, (data.shape, py_data.shape)
assert np.array_equal(data, py_data), "table contents differ from the Python table"

k2r = srsly.msgpack_loads(open(os.path.join(out, "key2row"), "rb").read())
py_k2r = srsly.msgpack_loads(open(os.path.join(FIX, "synthetic_vectors", "key2row"), "rb").read())
assert k2r == py_k2r, "key2row differs"
assert all(isinstance(k, int) for k in k2r), "keys must decode as ints"

cfg = srsly.read_json(os.path.join(out, "vectors.cfg"))
assert cfg == {"mode": "default"}, cfg

print(f"ok: Rust to_disk export verified ({data.shape[0]}x{data.shape[1]}, {len(k2r)} keys)")
