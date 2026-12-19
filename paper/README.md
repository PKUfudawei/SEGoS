# Paper materials

`tables/` contains the 12 current manuscript tables, including all backbone significance comparisons. `data/` contains graphs, per-attempt scores, evolution evidence, protocols and manifests. Task and skill archives are downloaded on demand into ignored paths; see [DATA.md](../DATA.md).

Analysis and figure-generation tools are centralized in `scripts/`. Both manuscripts keep their own figure assets so compilation requires no external repository.

```bash
python scripts/paired_statistics.py --data-root ../SEGoS-data
python scripts/export_tables.py --paper-root ../SEGoS_ICLR --output paper/tables
python scripts/plot_skillsbench_evolution.py --paper-root ../SEGoS_ICLR --tables-root ../SEGoS-data/paper/tables
python scripts/plot_component_ablations.py --paper-root ../SEGoS_ICLR
python scripts/export_paper_data.py --data-root ../SEGoS-data --output paper
```

The preprint uses the same commands with its manuscript root. SkillsBench evolution uses all valid attempts independently, normalized per task; no attempts are merged. See [attempt protocols](../benchmarks/skillsbench/attempt_protocol.md). ALFWorld uses its separate 420-training/140-valid-seen protocol and retrieval budgets.
