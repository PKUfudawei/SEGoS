# SkillsBench adapter

Install the `skillsbench` extra, Docker and Compose. Use `segos prepare` with
explicit task, skill and graph paths, then `segos run` on the generated YAML.
The adapter uses Harbor 0.26.0's public Codex agent and your configured API.
The endpoint must support the Responses protocol; offline L3 rewriting uses
the separately configured Chat Completions endpoint.

The fixed retrieval configuration is 4 lexical seeds, 5 candidates, reverse-aware
PPR (restart 0.2), and 1,800/9,000 character budgets. The bundled standalone
query script is copied from `segos.retrieval.query` into task images.

`evo/signals.py` extracts rewards and actual skill use from structured traces.
`segos.evolution.pipeline` is the shared evolution implementation. Benchmark entry points use this shared implementation.
Use `segos evolve` for each condition, with the same base graph and training
signals; do not combine deltas computed for another condition.

Task preparation preserves native verifier scripts and reward by default.
Binary, weighted, tiered and fractional native scores remain unchanged.
`--reward-protocol ctrf_fraction` explicitly selects a separate experimental
metric and requires compatible CTRF-producing verifiers; it is not the paper
protocol. `segos prepare` records the selected protocol and input hashes.
No deployment-specific Docker overlay is required.

This adapter derives from the upstream SkillsBench harness. Its license is
retained in `LICENSE`.

For paper evolution runs, `segos signals --attempt-policy all_attempts` retains
each attempt independently for all update channels. The benchmark runners use the same all-attempt parser default. See [attempt protocols](attempt_protocol.md)
for normalization, evidence boundaries and reproduction commands.
