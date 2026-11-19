# Reports context

- `haiku_toy5_run1_zfset0_graded.json`: claude-haiku-5-5, 5 statements, 1 sample each, API default temperature. Generated and graded 2026-11-17. Smoke test. Model specialized no_self_membership to ZFSet.{0}.
- `haiku_toy5_run2_zfsetu_graded.json`: same setup, rerun. Model used ZFSet.{u}. Kept to show run-to-run variation.
- `haiku_baseline15_graded.json`: claude-haiku-5-5, 15 statements, 1 sample each, API default temperature. Generated and graded 2026-11-17. First baseline.
- `haiku_baseline15_n5_graded.json`: claude-haiku-5-5, 15 statements, 5 samples each (74 usable; one came back empty), API default temperature. Generated 2026-11-17, graded 2026-11-19. Rubric refined during grading: a fixed `Type` is `equivalent` when the statement involves only objects bounded by that universe (e.g. CH, ordinal addition); universe-0 restrictions of statements that quantify over all types or sets stay `weaker` with `harmless_specialization`.