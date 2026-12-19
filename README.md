# SE-GoS: Self-Evolving Graph-of-Skills

SE-GoS updates a skill-retrieval graph offline from execution feedback. It learns
topology, edge weights and retrieval descriptions while retaining source skill
files and model weights.

## Install

Use Python 3.14 and install the benchmark you need:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[skillsbench]'
python -m segos --help
```

For ALFWorld, install `.[alfworld]` and the public Codex CLI, then unpack the
included task and TextWorld game assets following [DATA.md](DATA.md). SkillsBench additionally needs Docker and Compose.
Copy `.env.example` to `.env`, fill in your endpoint and key, then export it:

```bash
set -a
source .env
set +a
```

The task-solving CLI uses a Responses-compatible endpoint. Offline description
rewriting uses Chat Completions and can have its own endpoint and key. Set the
execution model explicitly; rewriting follows that same model ID. Graph
inspection, existing-table inspection and structural updates need no model API.

## Paper materials

[paper/tables/index.json](paper/tables/index.json) indexes all 12 manuscript
tables, including both panels of the held-out table. JSON preserves column
headings, units in captions, numeric values, display precision and cell spans.
[paper/README.md](paper/README.md) describes the included graph snapshots,
scores, evolution records and task split. Complete SkillsBench tasks, ALFWorld task and TextWorld game assets, and all four
skill archives are downloaded on demand from the data release. See [DATA.md](DATA.md) for data
download, checksum verification and unpacking commands.

```bash
segos inspect paper/data/experiments/skillsbench/full87/graphs/segos_evolved_skills1000_round1.json
segos query paper/data/experiments/skillsbench/full87/graphs/segos_evolved_skills1000_round1.json 'edit an xlsx workbook'
```

## Run a fixed graph on SkillsBench

Follow [DATA.md](DATA.md) to unpack the included tasks and skill library, then run:

```bash
segos prepare --tasks-root runs/inputs/tasks --skills-root paper/data/skillsets/skills_1000 \
  --graph paper/data/experiments/skillsbench/full87/graphs/segos_evolved_skills1000_round1.json \
  --model openai/gpt-5.2-codex --attempts 2 --concurrency 4 --output runs/skillsbench-eval
segos run runs/skillsbench-eval/run.yaml
```

`prepare` writes the task tree, Harbor configuration and an input manifest. Use
`--task TASK_NAME` for a smoke run. It refuses an existing output directory.
Full87 evaluation has 87 tasks × 2 attempts; held-out evaluation uses the 37
tasks listed in `configs/paper/splits/train50_eval37.json`.

## Evolve a graph

```bash
segos signals --jobs /path/to/completed-job --graph /path/to/coldstart.json --attempt-policy all_attempts --output runs/signals.json
segos evolve --graph /path/to/coldstart.json --signals runs/signals.json \
  --split configs/paper/splits/train50_eval37.json --condition L1L2L3 \
  --model gpt-5.2-codex --output runs/heldout/graph.json
```

SkillsBench evolution uses `--attempt-policy all_attempts`: all valid training
attempts remain independent, with task-normalized workflow support and reward
reinforcement. Do not merge trajectories or substitute selected attempts.
Newly generated graphs still require evaluation; the protocol label alone does
not establish their performance.
See [the protocol specification](benchmarks/skillsbench/attempt_protocol.md). Each factorial condition recomputes enabled updates
in L1 → L2 → L3 order on the preceding updated graph; caches include input hashes
and retrieval budgets. See [benchmarks/alfworld/README.md](benchmarks/alfworld/README.md)
for its separate train/evaluation pipeline.

## Retrieval configurations

| Benchmark | Seeds | Candidate limit | Characters per skill / bundle |
|---|---:|---:|---:|
| SkillsBench | 4 | 5 | 1,800 / 9,000 |
| ALFWorld | 5 | 8 | 2,400 / 12,000 |

SkillsBench follows GoS's released lightweight retriever defaults. The reported
ALFWorld experiments use GoS v4's retrieval settings. Evaluation and offline
evolution use the same retrieval configuration within each benchmark.

## Repository layout

`src/segos/` contains shared graph operations, retrieval, evolution and clients.
`benchmarks/` contains environment adapters. `configs/paper/` contains explicit
protocol settings. `evaluation/` contains shared skill-loading and analysis
helpers. Runtime outputs belong under `runs/` and are not release data.

Run `python -m pytest -q` for the regression suite. Original upstream licenses
are retained; see `LICENSE` and `benchmarks/skillsbench/LICENSE`.

The SkillsBench task archive includes the task Dockerfiles and build inputs.
Task preparation copies those environments and adds graph retrieval.

## Explicit experiment protocols

Task preparation defaults to `--reward-protocol native`, preserving the task's
verifier and its binary or partial reward. `ctrf_fraction` is a separate opt-in
metric, not an interchangeable implementation of native scoring.

New SkillsBench signals retain both attempts with `all_attempts` and check the
expected budget (default two per task). Evolution rejects missing policy fields
and missing raw attempts. Use `segos evolve --legacy-selected-attempt` only to
inspect an explicitly identified historical single-attempt protocol; it does
not reproduce all-attempt evolution. ALFWorld training keeps its separate
one-attempt episode budget.

`attempt_token_stats` now defines T_M as mean input plus output tokens over the
scored-attempt population. Incomplete usage yields T_M=null with coverage and
missing-record counts, rather than treating missing output as zero. Cache and
reasoning subsets are not added twice. The author confirms that published token
metrics use total tokens; existing numerical results are unchanged. See
[release limitations](paper/RELEASE_LIMITATIONS.md).

### Current workflow retirement protocol

New full L1/L2 evolution uses source-conditioned workflow retirement by default.
Queries are replayed on the frozen pre-update graph; this is reconstructed exposure,
not a recorded display log. Two distinct successful tasks with replayed exposure but
no target use trigger a 0.5 weight scale, unless any successful source-seeded use
provides positive evidence. A second consecutive qualifying round removes the edge.
A nonqualifying round resets the streak. New and reinduced edges start at zero.
The mechanism is disabled when either L1 or L2 is ablated; there is no legacy
workflow protocol switch. Both evolution entry points use the same serial pipeline.

The graph stores `segos_workflow_retirement` state, evidence witnesses and consumed
attempt identities. Feed each new round fresh execution attempts from its parent
graph; an already-consumed attempt is rejected. Resuming from the same parent is
safe. Full87/multiround jobs use a new namespace to avoid reusing old evaluations.
The standalone `updates` entry point writes the complete updated `bundle.json`,
including state, plus per-stage deltas.

The published tables and archived graphs retain the preceding semantic-only
attenuation protocol. Evaluation of workflow retirement will be updated after
rerunning experiments; no historical edge deletion is attributed to this new rule.
