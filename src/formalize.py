"""Ask an LLM to formalize each benchmark statement in Lean 4 and check that it compiles."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from src.checker import check

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "benchmark" / "statements.json"
RESULTS_DIR = ROOT / "results"
PREAMBLE = "import Mathlib\n\n"
DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = """You are an expert in Lean 4 and Mathlib. Translate the given mathematical \
statement into a Lean 4 theorem statement.

Rules:
- Output exactly one theorem, inside a single ```lean code block.
- Do not write import lines; Mathlib is already imported.
- Name the theorem `formalized`.
- Use `:= by sorry` as the proof. Do not attempt to prove it.
- Be faithful to the statement: do not add hypotheses it does not contain and do not change its meaning.
- Write nothing outside the code block."""


def extract_lean(reply_text):
    """Pull Lean code out of a reply, dropping any import lines."""
    match = re.search(r"```(?:lean4?)?\s*\n(.*?)```", reply_text, re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else reply_text
    lines = [line for line in code.splitlines() if not line.strip().startswith("import ")]
    return "\n".join(lines).strip() + "\n"


def formalize(client, model, statement):
    """Return (raw reply text, input tokens, output tokens) for one statement."""
    reply = client.messages.create(
        model=model,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Statement: {statement}"}],
    )
    # A reply is a list of blocks of different types; keep only the text ones.
    text = "".join(block.text for block in reply.content if block.type == "text")
    return text, reply.usage.input_tokens, reply.usage.output_tokens


def save_results(results, out_path):
    """Write all results so far to out_path without ever leaving a half-written file."""
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    tmp_path.replace(out_path)  # swaps the finished file into place in one step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N statements")
    args = parser.parse_args()

    load_dotenv()
    client = anthropic.Anthropic(timeout=60.0)

    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        statements = json.load(f)
    if args.limit:
        statements = statements[: args.limit]

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}.json"
    print(f"saving results to {out_path}\n")

    results = []
    for entry in statements:
        record = {
            "id": entry["id"],
            "tier": entry["tier"],
            "natural_language": entry["natural_language"],
            "reference_lean": entry["reference_lean"],
            "model": args.model,
        }
        try:
            raw, tokens_in, tokens_out = formalize(client, args.model, entry["natural_language"])
        except anthropic.APIError as e:
            record.update(raw_output=None, lean_code=None, compiles=False, errors=[f"API error: {e}"])
            results.append(record)
            save_results(results, out_path)
            print(f"API ERR {entry['id']}")
            continue

        lean_code = extract_lean(raw)
        success, errors = check(PREAMBLE + lean_code, allow_sorry=True)
        record.update(
            raw_output=raw,
            lean_code=lean_code,
            compiles=success,
            errors=errors,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            faithful=None,  # fill in by hand when grading,
            relation=None,  # "equivalent" | "stronger" | "weaker" | "different"
            notes=None,  # fill in by hand when grading,
        )
        results.append(record)
        save_results(results, out_path)  # saved after every statement
        print(f"{'ok  ' if success else 'FAIL'} {entry['id']}")

    compiled = sum(r["compiles"] for r in results)
    total_in = sum(r.get("input_tokens", 0) for r in results)
    total_out = sum(r.get("output_tokens", 0) for r in results)
    print(f"\n{compiled}/{len(results)} compile | tokens: {total_in} in, {total_out} out")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()