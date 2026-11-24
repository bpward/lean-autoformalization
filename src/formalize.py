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

# Baseline prompt: do not edit this text, or new runs stop being comparable to old reports.
BASELINE_PROMPT = """You are an expert in Lean 4 and Mathlib. Translate the given mathematical \
statement into a Lean 4 theorem statement.

Rules:
- Output exactly one theorem, inside a single ```lean code block.
- Do not write import lines; Mathlib is already imported.
- Name the theorem `formalized`.
- Use `:= by sorry` as the proof. Do not attempt to prove it.
- Be faithful to the statement: do not add hypotheses it does not contain and do not change its meaning.
- Write nothing outside the code block."""

# Variant: the baseline plus ONE extra rule about universe levels.
UNIVERSE_RULE = (
    "- State the theorem universe-polymorphically: use `Type*` (or declare universe "
    "parameters, e.g. `theorem formalized.{u}`) and never fix a universe level such as "
    "`Type` or `.{0}`, unless the statement only involves specific fixed objects like ℕ or ℝ.\n"
)
_LAST_RULE = "- Write nothing outside the code block."
assert _LAST_RULE in BASELINE_PROMPT
UNIVERSE_POLY_PROMPT = BASELINE_PROMPT.replace(_LAST_RULE, UNIVERSE_RULE + _LAST_RULE)

PROMPTS = {"baseline": BASELINE_PROMPT, "universe_poly": UNIVERSE_POLY_PROMPT}

REPAIR_INSTRUCTIONS = (
    "The Lean code you wrote did not compile. Here is the compiler output:\n\n{errors}\n\n"
    "Fix the code. Keep the statement faithful to the original mathematical claim: change only "
    "what is needed to make it compile, and do not weaken the statement to avoid the error. "
    "Follow the same output rules as before: one theorem in a single ```lean block, named "
    "`formalized`, with `:= by sorry` as the proof."
)

def extract_lean(reply_text):
    """Pull Lean code out of a reply, dropping any import lines."""
    match = re.search(r"```[\w]*\s*\n(.*?)```", reply_text, re.DOTALL)
    code = match.group(1) if match else reply_text
    lines = [line for line in code.splitlines() if not line.strip().startswith("import ")]
    return "\n".join(lines).strip() + "\n"


def normalize_code(code):
    """Collapse whitespace so formatting-only differences count as the same formalization."""
    return " ".join(code.split())


def formalize(client, model, statement, system_prompt, temperature=None, max_tokens=1000):
    """Return (raw reply text, input tokens, output tokens, stop reason) for one statement."""
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    reply = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": f"Statement: {statement}"}],
        **kwargs,
    )
    text = "".join(block.text for block in reply.content if block.type == "text")
    return text, reply.usage.input_tokens, reply.usage.output_tokens, reply.stop_reason




def repair(client, model, statement, system_prompt, bad_code, errors,
           temperature=None, max_tokens=1000):
    """Ask the model to fix its own code, given Lean's errors. Returns (raw, tokens_in, tokens_out, stop_reason)."""
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    messages = [
        {"role": "user", "content": f"Statement: {statement}"},
        {"role": "assistant", "content": f"```lean\n{bad_code}```"},
        {"role": "user", "content": REPAIR_INSTRUCTIONS.format(errors="\n".join(errors))},
    ]
    reply = client.messages.create(
        model=model, max_tokens=max_tokens, system=system_prompt, messages=messages, **kwargs
    )
    text = "".join(block.text for block in reply.content if block.type == "text")
    return text, reply.usage.input_tokens, reply.usage.output_tokens, reply.stop_reason


def save_results(results, out_path):
    """Write all results so far to out_path without ever leaving a half-written file."""
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    tmp_path.replace(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N statements")
    parser.add_argument("--batch", type=int, default=None, help="only run statements from this batch (statements without a batch field are batch 1)")
    parser.add_argument("--samples", type=int, default=1, help="attempts per statement")
    parser.add_argument("--repair-rounds", type=int, default=0,
                        help="max rounds of compiler-feedback repair for non-compiling samples (0 = off)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="sampling temperature; omit to use the API default")
    parser.add_argument("--max-tokens", type=int, default=1000,
                        help="cap on reply length; raise it if replies stop at max_tokens")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="baseline",
                        help="which system prompt variant to use")
    args = parser.parse_args()
    system_prompt = PROMPTS[args.prompt]

    load_dotenv()
    client = anthropic.Anthropic(timeout=60.0)

    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        statements = json.load(f)
    if args.batch: 
            statements = [e for e in statements if e.get("batch", 1) == args.batch]
    if args.limit:
        statements = statements[: args.limit]

    RESULTS_DIR.mkdir(exist_ok=True)
    cap_tag = "" if args.max_tokens == 1000 else f"_mt{args.max_tokens}"
    out_path = RESULTS_DIR / (
        f"{args.model}_{args.prompt}{cap_tag}_n{args.samples}_{datetime.now():%Y%m%d_%H%M%S}.json"
    )

    print(f"prompt variant: {args.prompt}")
    print(f"saving results to {out_path}\n")

    results = []
    check_cache = {}
    first_seen = {}

    for entry in statements:
        for sample_index in range(args.samples):
            record = {
                "id": entry["id"],
                "tier": entry["tier"],
                "batch": entry.get("batch",1),
                "kind": entry.get("kind", "uses_mathlib"),
                "natural_language": entry["natural_language"],
                "reference_lean": entry["reference_lean"],
                "model": args.model,
                "prompt_variant": args.prompt,
                "sample_index": sample_index,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "date": datetime.now().isoformat(timespec="seconds"),
            }
            try:
                raw, tokens_in, tokens_out, stop_reason = formalize(
                    client, args.model, entry["natural_language"], system_prompt, args.temperature, args.max_tokens,
                )
            except anthropic.APIError as e:
                record.update(raw_output=None, lean_code=None, compiles=False,
                              errors=[f"API error: {e}"])
                results.append(record)
                save_results(results, out_path)
                print(f"API ERR {entry['id']} #{sample_index}")
                continue

            if not raw.strip():
                record.update(
                    raw_output=raw, lean_code=None, compiles=False,
                    errors=[f"empty response (stop_reason={stop_reason})"],
                    input_tokens=tokens_in, output_tokens=tokens_out,
                    stop_reason=stop_reason,
                )
                results.append(record)
                save_results(results, out_path)
                print(f"EMPTY   {entry['id']} #{sample_index}")
                continue

            lean_code = extract_lean(raw)
            key = normalize_code(lean_code)
            if key in check_cache:
                success, errors = check_cache[key]
            else:
                success, errors = check(PREAMBLE + lean_code, allow_sorry=True)
                check_cache[key] = (success, errors)

            repair_history = []
            rounds = 0
            while not success and rounds < args.repair_rounds:
                rounds += 1
                repair_history.append({"code": lean_code, "errors": errors})
                raw_r, tin, tout, stop_r = repair(
                    client, args.model, entry["natural_language"], system_prompt,
                    lean_code, errors, args.temperature, args.max_tokens)
                tokens_in += tin
                tokens_out += tout
                if not raw_r.strip():
                    break  # an empty repair reply ends the loop; the sample stays failed
                lean_code = extract_lean(raw_r)
                success, errors = check(PREAMBLE + lean_code, allow_sorry=True)
                
            key = normalize_code(lean_code)  # lean_code may have changed during repair
            check_cache[key] = (success, errors)  # cache the final code's result
            first = first_seen.setdefault((entry["id"], key), sample_index)
            duplicate_of = None if first == sample_index else first

            record.update(
                raw_output=raw,
                lean_code=lean_code,
                compiles=success,
                errors=errors,
                repair_rounds=rounds,            # 0 means it compiled on the first try
                repair_history=repair_history,   # the failed attempts and their errors
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                stop_reason=stop_reason,
                duplicate_of=duplicate_of,
                faithful=None,
                relation=None,
                harmless_specialization=None,
                notes=None,
            )
            results.append(record)
            save_results(results, out_path)
            tag = " (duplicate)" if duplicate_of is not None else ""
            print(f"{'ok  ' if success else 'FAIL'} {entry['id']} #{sample_index}{tag}")

    usable = [r for r in results if r["lean_code"] is not None]
    compiled = sum(r["compiles"] for r in usable)
    total_in = sum(r.get("input_tokens", 0) for r in results)
    total_out = sum(r.get("output_tokens", 0) for r in results)
    print(f"\n{compiled}/{len(usable)} compile | tokens: {total_in} in, {total_out} out")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()