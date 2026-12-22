"""Explosion model test-matrix runner.

For each model family in the explosion/spacy-models catalog (latest v3.x
release per family): install the wheel, run the parity batch (Rust CLI vs
Python spaCy on the same 12 texts), record the result, uninstall.

Excluded languages (project decision): ja/ko/th/vi/km — marked EXCLUDED.

Output: scratch/matrix/matrix.json + docs/MODEL_MATRIX.md (regenerated per
row so partial results are always visible). Resumable via matrix.json.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV = ROOT / ".venv"
PY = VENV / "bin" / "python"
SITE = VENV / "lib" / "python3.12" / "site-packages"
RS = ROOT / "target" / "debug" / "spacy-rs"
STATE = Path(__file__).parent / "matrix.json"
MD = ROOT / "docs" / "MODEL_MATRIX.md"

EXCLUDED_LANGS = {"ja", "ko", "th", "vi", "km"}
FAMILY_RE = re.compile(
    r"^(?P<lang>[a-z]{2})_(?P<type>[a-z_]+?)_(?P<tier>sm|md|lg|trf|hftrf)"
    r"-(?P<ver>\d+\.\d+\.\d+(?:a\d|b\d|rc\d)?)-py3-none-any\.whl$"
)

def catalog():
    assets = Path(__file__).parent.joinpath("matrix_raw_assets.txt").read_text().split()
    fams = {}
    for a in assets:
        m = FAMILY_RE.match(a)
        if not m:
            continue
        ver = m.group("ver")
        if ver.split(".")[0] != "3":
            continue
        fam = f"{m.group('lang')}_{m.group('type')}_{m.group('tier')}"
        key = tuple(int(x) for x in re.split(r"[abrc]", ver)[0].split(".")[:3])
        if fam not in fams or key > fams[fam][0]:
            fams[fam] = (key, ver, a)
    out = []
    for fam, (_, ver, asset) in sorted(fams.items()):
        lang = fam.split("_")[0]
        out.append({
            "family": fam,
            "version": ver,
            "url": f"https://github.com/explosion/spacy-models/releases/download/{fam}-{ver}/{asset}",
            "excluded": lang in EXCLUDED_LANGS,
        })
    return out

def run(cmd, timeout=1800, env_extra=None):
    import os
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PATH": os.environ.get("PATH", "") or "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin:/Users/sienna/.local/bin"}
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)

UV = shutil.which("uv") or "/Users/sienna/.local/bin/uv"

def model_dir(family, version):
    d = SITE / family / f"{family}-{version}"
    return d if d.is_dir() else None

def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    results = state.setdefault("results", {})
    cat = catalog()
    todo = [m for m in cat if m["family"] not in results]
    print(f"{len(cat)} families, {len(todo)} to test", flush=True)
    rs_ok = RS.exists()
    for m in todo:
        fam = m["family"]
        if fam.split("_")[-1] in ("trf", "hftrf"):
            # trf track: needs the transformer stack; the trf agent also owns
            # en_core_web_trf in the venv — do not install/uninstall under it.
            results[fam] = {"status": "TRF_TRACK", "reason": "awaiting spacy-trf crate"}
        elif m["excluded"]:
            results[fam] = {"status": "EXCLUDED", "reason": "language support excluded (external tokenizer deps)"}
        elif not rs_ok:
            results[fam] = {"status": "SKIP", "reason": "rust binary missing"}
        else:
            print(f"=== {fam}-{m['version']} ===", flush=True)
            row = {"status": "FAIL", "version": m["version"]}
            try:
                # --no-deps: a model wheel's only dependency is spacy itself,
                # which is version-pinned in this venv (the ground truth).
                # Resolving deps lets uv DOWNGRADE spacy for older wheels
                # (sr 3.6.0a5 pins spacy<3.7 -> thinc source build -> fail).
                inst = run([UV, "pip", "install", "--python", str(PY), "--no-deps", m["url"]], timeout=1800)
                if inst.returncode != 0:
                    # uv venv contention with concurrent agents — retry once
                    time.sleep(60)
                    inst = run([UV, "pip", "install", "--python", str(PY), "--no-deps", m["url"]], timeout=1800)
                if inst.returncode != 0:
                    row = {"status": "INSTALL_FAIL", "stderr": inst.stderr.strip()[-300:]}
                else:
                    d = model_dir(fam, m["version"])
                    if not d:
                        row = {"status": "INSTALL_FAIL", "stderr": "model dir not found after install"}
                    else:
                        batch = run([str(PY), "-I", str(ROOT / "scratch/pipeline/parity_batch.py"), str(d)], timeout=1800)
                        out, err = batch.stdout.strip(), batch.stderr.strip()
                        if batch.returncode == 0 and "ALL PARITY" in out:
                            row = {"status": "PASS"}
                        else:
                            row = {"status": "FAIL", "detail": err[-300:] or out[-200:]}
            except subprocess.TimeoutExpired:
                row = {"status": "TIMEOUT"}
            finally:
                run([UV, "pip", "uninstall", "--python", str(PY), fam], timeout=600)
                time.sleep(2)
            results[fam] = row
        STATE.write_text(json.dumps({"results": results}, indent=1))
        write_md(cat, results)
    print("DONE")

def write_md(cat, results):
    rows = []
    for m in cat:
        r = results.get(m["family"], {"status": "PENDING"})
        mark = {"PASS": "✅", "FAIL": "❌", "EXCLUDED": "⊘", "PENDING": "⏳", "TIMEOUT": "⏱", "TRF_TRACK": "🚧", "UNSUPPORTED": "⛔"}.get(r["status"], "💥")
        detail = r.get("detail", r.get("reason", r.get("stderr", "")))
        rows.append(f"| {m['family']} | {m['version']} | {mark} {r['status']} | {detail[:120]} |")
    n_pass = sum(1 for m in cat if results.get(m["family"], {}).get("status") == "PASS")
    n_excl = sum(1 for m in cat if results.get(m["family"], {}).get("status") == "EXCLUDED")
    MD.parent.mkdir(exist_ok=True)
    MD.write_text(
        "# Explosion model parity matrix\n\n"
        "Rust spacy-rs vs Python spaCy 3.8.21 (vendored build), same 12-text parity batch.\n\n"
        f"**{n_pass} PASS / {len(cat)} total / {n_excl} excluded (external tokenizer deps: ja/ko/th/vi/km langs, zh pkuseg)**\n\n"
        "| model | version | status | detail |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
    )

if __name__ == "__main__":
    main()
