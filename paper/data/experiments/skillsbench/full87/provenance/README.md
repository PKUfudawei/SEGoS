# Multi-round avoid evidence

`avoid_transition_evidence.json` records an audit of the released graph
relations against the source attempts using the `successful-couse-veto-v1`
policy. The report includes input hashes, recorded rewards, and task and
attempt identifiers.

For round r, all attempts from rounds 0 through r-1 are inspected separately.
Failed co-use requires at least one distinct task with reward below 0.9;
successful co-use (reward >= 0.9) vetoes induction and retracts an existing avoid
relation. New avoid relations also require no navigation relation on the pair.
Non-use does not justify deletion. Success/failure here describes task outcome,
not a causal estimate of the skill pair's effect.

| Transition | Previous avoid | Removed | Retained | Added | Current avoid |
|---|---:|---:|---:|---:|---:|
| Round 1 → 2 | 27 | 13 | 14 | 6 | 20 |
| Round 2 → 3 | 20 | 0 | 20 | 24 | 44 |

All 13 relations removed at round 2 have successful co-use in round-1
attempts. Each is witnessed on one distinct task; repeated attempts do not
turn that into two tasks. The old two-successful-task threshold therefore did
not explain these removals. Both retained and newly added relations have failed
co-use and no prior successful co-use. The report contains file hashes, task and
attempt identifiers, rewards and source rounds for each relation.

The graphs and performance scores remain the author-confirmed released results.
This audit verifies avoid evidence on the released navigation graphs; it does
not claim to reproduce every graph update or to rerun any evaluation.
