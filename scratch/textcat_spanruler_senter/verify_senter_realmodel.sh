#!/bin/zsh
# Enabled-senter parity against a real released model: sv_core_news_sm copy
# with "senter" removed from [nlp] disabled (see README-ish header in
# dump_senter_realmodel_expected.py). Python ground truth first (idempotent),
# then the Rust CLI diff.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PKG="$ROOT/scratch/textcat_spanruler_senter/sv_core_news_sm_senter_enabled"
if [ ! -d "$PKG" ]; then
  cp -r "$ROOT"/.venv/lib/python3.12/site-packages/sv_core_news_sm/sv_core_news_sm-3.8.0 "$PKG"
  python3 - "$PKG/config.cfg" <<'PYEOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s = re.sub(r"^disabled *=.*$", "disabled = []", s, count=1, flags=re.M)
open(p, "w").write(s)
print("senter enabled in", p)
PYEOF
fi
"$ROOT/.venv/bin/python" -I "$ROOT/scratch/textcat_spanruler_senter/dump_senter_realmodel_expected.py"
"$ROOT/.venv/bin/python" -I "$ROOT/scratch/textcat_spanruler_senter/verify_senter_realmodel.py"
