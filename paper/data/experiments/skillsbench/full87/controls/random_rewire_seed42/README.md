# random_rewire_seed42

This directory contains the released control graph and available supporting artifacts.
See the root manifest and manuscript table JSON for the corresponding reported results.
`provenance/randomization_seed42_report.json` records the exact source graph hash used to
produce this control. The current round-1 graph has updated metadata and does
not match that source hash; the script requires the recorded source version to
reproduce the released control graph byte for byte.

The released graph is in `graphs/`. The generator is
`provenance/randomize_graph.py`; its input, output, and report paths are explicit
command-line arguments and do not depend on the script's directory.
