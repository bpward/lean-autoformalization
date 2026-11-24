# Grading rubric

Each model output is graded by hand against the **natural-language statement**
first. The reference Lean statement and grading notes are a cross-check, not
an answer key: a model may find a valid formalization the reference does not
anticipate.

## Fields

- `faithful` (true/false): true if `relation` is `equivalent` or `stronger`.
- `relation`: how the Lean statement compares to the English claim.
  - `equivalent`: same meaning, including different but valid formalizations
    (e.g. a type-level version instead of a set-level one, or a predicate
    instead of a set).
  - `stronger`: implies the English claim but says more
    (e.g. `Set Ordinal` where the English says "set of ordinals").
  - `weaker`: implied by the English claim but says less
    (e.g. a dropped hypothesis, `≤` instead of `<`, a fixed universe level).
  - `different`: neither implies the other, or it is about something else,
    including statements that compile but are false.
- `harmless_specialization` (true if flagged, otherwise absent or null): the
  statement is `weaker` only because of a technicality, such as fixing a
  universe level (`ZFSet.{0}`), where the proof is identical at every level.
  Strict `faithful` stays false. Reports give two rates: strict, and lenient
  (counting harmless specializations as faithful).
- `notes`: one line on the reasoning, especially for failures.

Field added after the first runs: a missing `harmless_specialization` means
"not flagged."

## Tiers
- `tier 4`: statements that need inline constructions on top of Mathlib's order and club API, many valid encodings, often independent of ZFC.

### `kind` field
- `uses_mathlib`: the central notion is defined in Mathlib; the model must find and apply it.
- `from_scratch`: the central notion is not in Mathlib; the model builds it inline.
Entries without a `kind` field (batches 1 and 2) are mostly standard material and count as `uses_mathlib`.

## Universe levels

- No annotation (`ZFSet`, `Ordinal`): auto-generalized, so equivalent to the
  polymorphic reference.
- Explicit `.{u}` in the theorem header: also generalized, so equivalent.
- Explicit number (`.{0}`): a specialization, so a priori `weaker`.
- A fixed universe level is equivalent when the statement mentions only specific objects that exist at every level (ℕ, ℝ, 1, ω). It is weaker with harmless_specialization when the statement quantifies over a universe-dependent range (all types, all sets in ZFSet.{0}) and a universe-polymorphic version was intended.

## Failure categories (taxonomy so far)

- Compiles but false (e.g. `no_universal_set` over a fixed type)
- Dropped hypothesis / vacuous statement
- Wrong type or structure (set vs. class, ordinal vs. cardinal)
- Universe specialization
- Hallucinated or renamed lemma (compile failure)

## File naming

`<model>_<what it is>_<graded?>.json`, lowercase with underscores.
Examples: `haiku_baseline15_graded.json`, `haiku_toy5_run1_zfset0_graded.json`.
`toy5` marks five-entry smoke tests. Add `_graded` only when grading is finished.

## Lifting a bound to a higher universe

When a statement quantifies over a large collection (e.g. `Set Cardinal.{u}`, which can
be as large as all cardinals of universe `u`) and the model puts the conclusion one
universe up (e.g. `∃ c : Cardinal.{u+1}, ∀ x ∈ S, Cardinal.lift x ≤ c`), grade it
`equivalent` if the statement is true, nontrivial, and captures the English claim. It
avoids the set/class obstruction without a smallness hypothesis, so it is incomparable
with a `Small`-hypothesis reference as a Lean statement but faithful to the English.
Mark such grades as borderline in `notes`.

## Smallness encoded by indexing

A family indexed by a type in a universe no larger than the values' universe encodes smallness; grade equivalent when the statement is true and matches the English claim.