# Release corrections and remaining evidence gaps (2026-12-24)

The author confirms that historical SkillsBench results used native task-verifier
reward. The manuscripts' uniform CTRF pass-fraction wording was incorrect.
Task preparation now preserves native reward by default; ctrf_fraction is an
explicitly separate experimental protocol. No released reward was changed.

New evolution runs require explicit attempt policy and complete raw attempt
records. SkillsBench uses both attempts independently with task normalization.
Legacy selected-attempt summaries are not automatically reinterpreted as
all-attempt evidence. ALFWorld retains its separate one-attempt training budget.

The author confirms that the reported token values are total tokens and that
input-only wording was a typo. New aggregation computes input plus output over
the same scored attempts, reporting incomplete coverage explicitly. The
manuscripts consistently define T as total tokens; 1 - 3.45/5.06 = 31.82%, which
rounds to the reported 32%. Existing numerical results are unchanged.

Resolved dialogue-parser scoring question:

An earlier audit incorrectly treated 35 parameterized pytest cases as the
reward denominator. The task pins pytest-json-ctrf==0.3.6. That plugin's
Report.process_retries strips the parameter suffix (test_id.split('[')[0]) and
merges cases by function name. Its summary counts six function-level records;
a failed parameter makes its function group non-passing. The native test.sh
reads that summary and computes round(passed/tests, 3), giving
0, 0.167, 0.333, 0.5, 0.667, 0.833, 1. All 16 published dialogue-parser scores,
including the eight partial scores previously flagged, are compatible with
this rule. A synthetic probe with the pinned pytest==8.3.4 and plugin==0.3.6
reproduced all seven values from 35 parameterized cases. The prior claim of
incompatible scores is withdrawn; no score or verifier needs modification.

Remaining evidence gaps:

- Published graph edge distributions agree with manuscript counts. However,
  round 1 -> 2 adds 288 workflow edges and removes 25 (net +263); round 2 -> 3
  adds 138 and removes 35 (net +103). Released delta files do not reproduce the
  later graph snapshots. Graphs and associated historical rewards are unchanged.
- Released held-out signals contain 50 task-level attempt summaries; round2 and
  round3 contain 87 each. They lack complete two-attempt records and cannot
  establish that all-attempt evolution generated the historical results.
- Main score-to-graph mappings and complete run configurations remain unknown.
  Referenced raw trace archives and several conditions' execution records are
  not included. This release does not supply a new end-to-end evaluation.

Recover the original artifacts or rerun affected conditions before marking
these gaps resolved. Manifest checks validate file integrity, not experiment
provenance or scoring correctness.
