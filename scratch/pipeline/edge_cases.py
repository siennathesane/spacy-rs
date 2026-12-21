import json
from confection import Config
import importlib.metadata as _im  # noqa: E402assert _im.version("confection") == "1.3.4", (    f"ground-truth confection must be the pinned 1.3.4, got {_im.version('confection')}")
cases = {
  # multiline continuation
  "multiline": 'a = [\n  "x",\n  "y"\n]',
  "multiline_key_same_delim": 'a: "x:y"\n',
  # ':' as first delimiter
  "colon_delim": 'a : {"k":"v"}',
  "colon_in_value": 'a = "x:y"',
  # comments
  "full_comment": '# top\n[a]\nkey = value # trailing\n; sem\nb = 2',
  # blank line inside continuation
  "blank_in_continuation": '[a]\nkey = "x",\n\n  "y"',
  # empty value
  "empty_value": '[a]\nkey =',
  # quoted empty string
  "quoted_empty": '[a]\nkey = ""',
  # python literals
  "py_literals": '[a]\nx = True\ny = False\nz = None',
  # true/false lowercase (JSON)
  "json_bools": '[a]\nx = true\ny = false\nz = null',
  # int vs float
  "nums": '[a]\ni = 1\nf = 1.0\ne = 1e-3\nneg = -5\nplus = +5',
  # single quotes warning -> stays a string
  "single_quotes": "[a]\nx = 'hello'",
  # escaped chars in JSON string
  "escapes": '[a]\nx = "a\\nb\\t\\"y\\"z"',
  # nested sections
  "nested": '[a.b]\nk = 1\n[a.b.c]\nj = 2\n[a]\nz = 3',
  # duplicate section merge
  "dup_section": '[a]\nk = 1\n[a]\nj = 2',
  # duplicate key
  "dup_key": '[a]\nk = 1\nk = 2',
  # interpolation value ref
  "interp_val": '[a]\nw = 96\n[b]\nh = ${a.w}',
  "interp_colon": '[a]\nw = 96\n[b]\nh = ${a:w}',
  "interp_compound": '[a]\nw = 96\n[b]\nh = ${a.w}px',
  "interp_quoted": '[a]\np = "hi"\n[b]\nq = ${a.p}',
  "interp_null": '[a]\nn = null\n[b]\nm = ${a.n}',
  "interp_into_list": '[a]\nn = null\n[b]\nm = [${a.n}]',
  "interp_chain": '[a]\nw = ${c.deep}\n[c.deep]\nx = 5\n[b]\nh = ${a.w}',
  "dollar_escape": '[a]\nx = "costs $$5"',
  "dollar_plain": '[a]\nx = "100$ total"',
  # key with dots? and case sensitivity
  "case": '[a]\nKey = 1\nkey = 2',
  # value ending with colon
  "trailing_colon": '[a]\nx: y:',
  # section named like key conflict
  "conflict": '[a]\nb = 1\n[a.b]\nc = 2',
}
for name, text in cases.items():
    try:
        cfg = Config().from_str(text)
        print(f"{name!r:32} -> {json.dumps(dict(cfg))}")
    except Exception as e:
        print(f"{name!r:32} -> ERROR {type(e).__name__}: {str(e)[:120]}")
