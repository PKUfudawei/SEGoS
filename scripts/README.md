# Analysis tools

This is the single implementation of manuscript table export, figure generation and paired statistics. See [paper materials](../paper/README.md) for commands. Both figure scripts accept `--paper-root`; table export accepts either manuscript entry point. Figure assets remain checked into each manuscript for standalone compilation.

Statistics read the current per-model score files in `../SEGoS-data`, filter SE-GoS and SkillDAG, and support all three backbones. Run `python -m pytest tests/test_paired_statistics.py` for score-loader regression checks. Plotting requires NumPy and Matplotlib (`pip install -e '.[paper]'`).

`download_data.py` installs task and skill archives from the data release with size and SHA-256 verification. `export_paper_data.py` refreshes the checked-in evidence snapshot and manifests from a hydrated data release. Runtime archives stay ignored by Git.

`package_arxiv.py --paper-root ../SEGoS_paper --output ../SEGoS_paper/build/SEGoS_arxiv.zip` compiles the preprint and packages its local dependencies, including the custom TTF, TFM, encoding, and generated bibliography. Upload the ZIP with `main.tex` at its root.
