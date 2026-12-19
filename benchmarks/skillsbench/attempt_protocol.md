# SkillsBench evolution attempt protocols

The paper protocol and CLI/parser default are `all_attempts` (version
`all-attempts-v1`). Each training task contributes all valid attempts.

## Evidence and aggregation

Only valid parsed attempts from the requested training tasks are used. The two
attempts of a task remain separate records: reward, queries, used skills and
first-use order are never pooled into a synthetic trajectory. As before, when
multiple supplied jobs contain the same task, the later job replaces that task's
attempts; pass the intended training jobs, not unrelated graph versions. Avoid
history is a separate input and is not used for other updates.

For task t with n_t valid attempts:

- Workflow witnesses pair a query seed and used skill within the same successful
  attempt. Each query occurrence contributes 1/n_t support; any positive support
  creates an edge. Initial weight is min(0.9, 0.6 + 0.05 max(0, support - 1)),
  so a single witness retains the base weight even with fractional support.
- Dependency requires successful ordered use within one attempt and qualifying
  schema overlap. Support counts distinct tasks, not repeated attempts. Missing
  first-use order produces no dependency evidence in this mode.
- Reinforcement adds eta/n_t times the attempt's reward to each non-avoid edge
  targeting a skill used in that attempt. n_t includes zero-reward attempts.
- Semantic attenuation counts distinct tasks that surfaced a skill across any
  attempt, and only attenuates skills never used in any included training attempt.
- Description updates collect miss queries from all failed training attempts.
  Exact duplicate queries are removed per skill. The no-eviction check uses all
  training queries and used skills, including successful attempts. The existing
  per-skill candidate and edit budgets are unchanged; more eligible skills can
  increase total rewriting and retrieval cost.
- Avoid retains its existing distinct-task, actual within-attempt co-use rules
  and cumulative successful counterevidence. It never merges skill sets across
  attempts.

The normalization limits changes caused solely by repeated sampling of a task;
it does not establish better performance. New graph versions require evaluation
before assigning performance claims. Caches include the attempt policy, protocol
version and consumed evidence, including all description-update inputs.

## Commands

```bash
segos signals --jobs /path/to/train-job --graph /path/to/base.json \
  --attempt-policy all_attempts --output runs/signals.json
```

`segos evolve` consumes the policy stored in the signals. Use unmerged raw
attempts; do not relabel selected-only or merged records. The optional
`selected_attempt` mode is a single-attempt comparison, not the paper protocol.
An explicit selection manifest fixes its records. Signals without a policy are rejected; re-extract them from raw attempts for
the paper protocol, or explicitly select the legacy mode for historical analysis.

Missing `evolution_attempt_policy` is now an error, not an implicit
selected-attempt run. `segos evolve` requires all-attempt evidence unless
`--legacy-selected-attempt` is explicit. The normal SkillsBench budget is two
valid attempts per training task; missing tasks or attempts are errors.
Legacy archives must be re-extracted from real jobs to support the new protocol.
