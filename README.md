# Autoformalizing set theory into Lean 4

This project translates natural-language set-theory statements into Lean 4
(Mathlib) with an LLM, checks every output with the Lean compiler, repairs
failures using compiler feedback, and measures **faithfulness**: whether the
Lean statement says what the English says. Faithfulness is graded by hand,
because a statement that compiles can still be the wrong statement. The repo
includes a 33-statement benchmark, a Python-to-Lean checker, prompt and repair
ablations, and a Mathlib retrieval component (PyTorch) that is in progress.

**What I found**

- **Compiling is not correctness.** Every run compiled 100% of the time (after
  repair, where used). Under the original prompt, only 83.8% of outputs were
  strictly faithful. Ten of the twelve failures were the model quietly
  specializing a statement to universe 0; the other two were false statements.
- **One prompt rule fixed most of it.** Adding a rule about universe levels
  raised strict faithfulness from 83.8% to 98.7% on the same 15 statements.
- **Compiler-feedback repair works.** On batches 2 and 3, 22 of 90 samples
  needed at least one repair round, and every one ended up compiling and
  faithful.
- **The benchmark is nearly saturated for this model.** All 35 samples on
  tier 4 (concepts beyond what Mathlib covers, such as diamond and the
  Mostowski collapse) were faithful, so differences between methods are small
  and the benchmark would need harder statements to separate them.

---

## Quick start

Tested with Python 3.14, Lean v4.35.0 and Mathlib at tag `v4.35.0`
(pinned in `lean_project/`).

```bash
# 1. Lean: install elan (the Lean version manager) first, see
#    https://leanprover-community.github.io/get_started.html
cd lean_project
lake exe cache get          # download prebuilt Mathlib for the pinned version
cd ..
# Do not run `lake update`: results depend on this exact Mathlib version.

# 2. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. API key
echo 'ANTHROPIC_API_KEY=your-key-here' > .env
```

Check that the setup works:

```bash
pytest                                   # checker tests
python3 -m src.validate_benchmark        # every reference solution compiles
```

Run the pipeline (start with `--limit 3` for a cheap trial):

```bash
python3 -m src.formalize \
    --model claude-haiku-5-5 --prompt universe_poly \
    --samples 5 --max-tokens 6000 --repair-rounds 2 --limit 3
```

Results are written to `results/` (not in git). To grade and summarize:

```bash
python3 -m src.to_grade -i results/<file>.json     # record grades interactively
python3 -m src.summarize results/<file>.json       # rates, pass@k, failures
python3 -m src.compare <graded_a>.json <graded_b>.json
```

Raw runs go to results/ (not tracked); curated, graded runs and their summaries are in reports/ (see reports/README.md).

---

## Task and benchmark

The benchmark has 33 statements in `benchmark/statements.json`. Each entry has
a natural-language statement, a reference Lean statement that compiles, a
difficulty tier, and notes. The reference solutions are checked with
`validate_benchmark`.

| Tier | Statements | Examples |
|------|-----------:|----------|
| 1 | 2 | `de_morgan_union`, `inter_subset_left` |
| 2 | 11 | `cantor_surjection`, `zorn_lemma`, `schroeder_bernstein` |
| 3 | 13 | `no_universal_set`, `hartogs`, `konig`, `continuum_hypothesis` |
| 4 | 7 | `diamond_omega1`, `square_omega1`, `mostowski`, `solovay` |

**Tier definitions**

- **Tier 1:** basic naive set theory, as taught in an introductory proofs
  course (subsets, unions, intersections, De Morgan).
- **Tier 2:** basic formal set theory, known to
  many undergraduate math students (Cantor's theorem, Zorn's lemma,
  Schröder–Bernstein, basic ordinal facts).
- **Tier 3:** basic formal set theory, covered in a mathematical
  logic course (cardinals and ordinals as objects, regularity, Hartogs, König,
  the continuum hypothesis).
- **Tier 4:** statements that need inline constructions on top of Mathlib's
  order and club API, with many valid encodings, and often independent of ZFC.

Tiers 1-3 roughly track mathematical level and Tier 4 tracks formalization difficulty.

Tier 4 was added to go beyond what Mathlib already covers. Mathlib has clubs,
stationary sets and Fodor's lemma, but not diamond, Suslin trees or the
Mostowski collapse, so these statements cannot be answered by recalling a
Mathlib name. Entries from batch 3 carry a `kind` field (`uses_mathlib` or
`from_scratch`).

The grading rubric is in [`reports/GRADING.md`](reports/GRADING.md).

---

## Pipeline

```mermaid
flowchart LR
    A[English statement] --> B[LLM: n samples]
    B --> C[Lean check]
    C -- errors --> D[Repair from compiler feedback]
    D --> C
    C -- compiles --> E[Hand grading]
```

1. **Generate.** For each statement, the model produces `n` candidate Lean
   statements (at the API's default temperature unless `--temperature` is set).
2. **Check.** `src/checker.py` writes each candidate to a temporary file and
   runs `lake env lean` from the pinned Lean project. A candidate passes only
   if it compiles; `sorry` counts as a failure unless explicitly allowed.
3. **Repair.** A failing candidate is sent back to the model with the compiler
   errors, for up to `--repair-rounds` rounds.
4. **Grade.** Only samples that compile, are not duplicates and are ungraded
   are shown for grading, so no effort is spent on repeats.

Details that matter for correctness of the measurements:

- **Duplicates.** Candidates are whitespace-normalized; repeats are marked
  `duplicate_of` and not re-checked or re-graded. A check cache avoids
  recompiling identical code.
- **Empty replies.** A reply that is empty (for example, cut off by the token
  limit) is recorded with its `stop_reason` and never sent to the compiler,
  since an empty file compiles trivially.
- **Atomic saves.** Result files are written atomically, so an interrupted run
  cannot leave a half-written file.
- **Prompts.** `baseline` is frozen. `universe_poly` is the baseline plus one
  rule:

  > State the theorem universe-polymorphically: use `Type*` (or declare
  > universe parameters, e.g. `theorem formalized.{u}`) and never fix a universe
  > level such as `Type` or `.{0}`, unless the statement only involves specific
  > fixed objects like ℕ or ℝ.

---

## Evaluation method

Every distinct compiled sample is graded by hand against the English statement
using a four-way relation: **equivalent**, **stronger**, **weaker**, or **different**.
A sample is *faithful* if it is equivalent or stronger.

- **Strict faithful rate:** the share of samples that are faithful.
- **Lenient faithful rate:** also counts *harmless specializations*, where the
  statement is weaker only because it fixes a universe, and every object it
  talks about is bounded by that universe (for example ℕ, ℝ or ω).
- **pass@k:** the probability that at least one of `k` samples is faithful,
  computed with the standard unbiased estimator and averaged over statements.
- **Majority vote vs oracle** (for statements where candidates disagree): does
  picking the most common formalization beat picking at random, and how far is
  it from an oracle that picks a faithful one whenever one exists?

Why universe levels matter: in Lean, an unannotated `Ordinal` or `ZFSet` is
automatically universe-polymorphic, but writing `Ordinal.{0}` or `Type` fixes
one universe. For statements about arbitrary ordinals or sets, that quietly
proves a weaker theorem while still compiling.

**Limitations of the grading.** One person graded everything. A blind regrade
of a sample of the outputs is planned to estimate how consistent the grading
is.

---

## Results / Reports

All runs use `claude-haiku-5-5` at the API's default temperature with 5
samples per statement.

### Prompt ablation (statements 1 to 15, no repair)

| Prompt | Samples | Compile | Strict faithful | Lenient faithful | pass@1 (strict) | pass@2 (strict) |
|--------|--------:|--------:|----------------:|-----------------:|----------------:|----------------:|
| baseline | 74 | 100% | 83.8% | 97.3% | 84.0% | 86.7% |
| universe_poly | 75 | 100% | 98.7% | 98.7% | 98.7% | 100% |

The baseline run has 74 samples because one API call failed.

| Tier | baseline | universe_poly |
|------|---------:|--------------:|
| 1 | 100.0% (10) | 100.0% (10) |
| 2 | 85.0% (40) | 100.0% (40) |
| 3 | 75.0% (24) | 96.0% (25) |

*Strict faithful rate, with sample count in parentheses.*

### What the failures were

Under the baseline prompt, 12 of 74 samples were not strictly faithful:

- **10 were universe specializations** (relation: weaker). All five samples of
  `cantor_surjection` specialized to universe 0, as did single samples of
  `no_self_membership` and `cantor_cardinality` and three of `no_universal_set`.
  Counting them as harmless specializations gives the 97.3% lenient rate.
- **2 were false statements** (relation: different), both for
  `no_universal_set`: the formalization was false, since `Set.univ` is a
  counterexample. The collection of all subsets of `α` is a perfectly good set
  one type level up, so the "no universal set" claim does not hold as written.

With the universe rule, one sample in 75 was not faithful: a `no_universal_set`
output that stated Cantor's theorem (no surjection from `α` onto `Set α`).
That is true and compiles, but it is a different statement.

### Compiler-feedback repair (statements 16 to 33)

| Batch | Statements | Samples | Needed repair | Rounds (1 / 2) | Compile after repair | Strict faithful |
|-------|-----------:|--------:|--------------:|---------------:|---------------------:|----------------:|
| 2 | 10 | 50 | 10 | 7 / 3 | 10 / 10 | 100% |
| 3 (tier 4) | 8 | 40 | 12 | 10 / 2 | 12 / 12 | 100% |

Batch 3 was run with `--max-tokens 6000`. An earlier run with a 1000-token cap
produced 8 empty replies, which is why the cap is now an option and why empty
replies are recorded rather than compiled.

### Takeaways

1. **Hand grading is necessary.** A compile-rate-only evaluation would have
   scored baseline and `universe_poly` identically at 100%.
2. **The failure was systematic, not random.** Most of it was one pattern,
   which a single prompt rule removed.
3. **The benchmark has run out of headroom for this model.** After the universe
   rule, almost every sample is faithful, so a learned selector or reranker
   has little to improve on natural outputs. That motivated the retrieval
   work described next.

<!-- Sections 7 to 11 (Mathlib retrieval, limitations, repository layout,
reproducing results, next steps) to come. -->