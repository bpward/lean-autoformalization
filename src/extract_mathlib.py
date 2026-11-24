"""Extract (docstring, Lean statement) pairs from Mathlib for training the reranker."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATHLIB_DIR = ROOT / "lean_project" / ".lake" / "packages" / "mathlib" / "Mathlib"
OUT_PATH = ROOT / "data" / "mathlib_pairs.jsonl"

# A docstring, optional attributes and modifiers, then theorem/lemma, its name,
# and everything up to the first `:=`. Regex-based, so it will miss or mangle some declarations.
DECL = re.compile(
    r"/--(?P<doc>.*?)-/\s*"
    r"(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:protected|private|nonrec)\s+)*"
    r"(?:theorem|lemma)\s+(?P<name>\S+)\s+(?P<sig>.*?)\s*:=",
    re.DOTALL,
)


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    kept = seen = 0
    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for path in sorted(MATHLIB_DIR.rglob("*.lean")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for m in DECL.finditer(text):
                seen += 1
                doc = " ".join(m.group("doc").split())
                sig = " ".join(m.group("sig").split())
                n_words = len(doc.split())
                if not (4 <= n_words <= 60) or len(sig) > 400:
                    continue
                out.write(json.dumps({
                    "file": str(path.relative_to(MATHLIB_DIR)),
                    "name": m.group("name"),
                    "doc": doc,
                    "lean": f"theorem formalized {sig}",
                    "n_code_spans": doc.count("`") // 2,  # filter on this later
                }, ensure_ascii=False) + "\n")
                kept += 1
    print(f"{seen} declarations with docstrings found, {kept} kept -> {OUT_PATH}")


if __name__ == "__main__":
    main()