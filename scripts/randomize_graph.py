#!/usr/bin/env python3
"""Independently resample every directed edge's endpoints, keeping its payload."""

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def counts(edges):
    return dict(sorted(Counter(e["type"] for e in edges).items()))


def payload(edge):
    return {k: v for k, v in edge.items() if k not in ("source", "target")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.input, args.output, args.report)]
    if len(set(paths)) != 3:
        parser.error("Input, output, and report must be distinct files.")
    if args.output.exists() or args.report.exists():
        parser.error("Output/report already exists; choose new paths.")

    source_bytes = args.input.read_bytes()
    original = json.loads(source_bytes)
    names = [s["name"] for s in original["skills"]]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("At least two uniquely named nodes are required.")
    name_set = set(names)
    for edge in original["edges"]:
        if edge["source"] not in name_set or edge["target"] not in name_set:
            raise ValueError("Source graph contains an unknown endpoint.")
        if "type" not in edge or "weight" not in edge:
            raise ValueError("Each edge must have type and weight.")

    graph = copy.deepcopy(original)
    rng = random.Random(args.seed)
    for edge in graph["edges"]:
        # Input node order and input edge order are deliberately preserved.
        # Each edge draws an ordered pair uniformly, excluding self-loops.
        # Different edges draw independently; duplicate pairs are allowed.
        edge["source"], edge["target"] = rng.sample(names, 2)

    before, after = original["edges"], graph["edges"]
    unchanged_pairs = sum(
        (a["source"], a["target"]) == (b["source"], b["target"])
        for a, b in zip(before, after)
    )
    typed_pairs = Counter((e["source"], e["target"], e["type"]) for e in after)
    checks = {
        "nodes_identical": graph["skills"] == original["skills"],
        "edge_count_preserved": len(before) == len(after),
        "edge_payloads_preserved_in_order": all(
            payload(a) == payload(b) for a, b in zip(before, after)
        ),
        "edge_type_counts_preserved": counts(before) == counts(after),
        "no_self_loops": all(e["source"] != e["target"] for e in after),
        "all_endpoints_valid": all(
            e["source"] in name_set and e["target"] in name_set for e in after
        ),
    }
    if not all(checks.values()):
        raise AssertionError(checks)

    provenance = {
        "seed": args.seed,
        "source_filename": args.input.name,
        "source_sha256": sha256(source_bytes),
        "scope": "all edges, including semantic/workflow/avoid/dependency if present",
        "algorithm": "random.Random(seed).sample(node_names_in_input_order, 2), per edge in input order",
        "self_loops_allowed": False,
        "duplicate_edges_allowed": True,
        "degree_preserving": False,
        "annotation_note": "Only endpoints are randomized. Original edge descriptions, confidence and evidence counts are retained as source annotations; they are not evidence for the new connections.",
    }
    # Preserve source metadata in the report and set the output edge counts
    # from the generated edge records.
    graph.setdefault("metadata", {}).update({
        "total_edges": len(after),
        "edge_count": len(after),
        "randomization": provenance,
    })
    output_bytes = (json.dumps(graph, ensure_ascii=False, indent=2) + "\n").encode()
    report = {
        "randomization": provenance,
        "original_metadata": original.get("metadata", {}),
        "node_count": len(names),
        "edge_count": len(after),
        "edge_type_counts_before": counts(before),
        "edge_type_counts_after": counts(after),
        "changed_endpoint_pairs": len(after) - unchanged_pairs,
        "unchanged_endpoint_pairs": unchanged_pairs,
        "duplicate_source_target_type_count": sum(n - 1 for n in typed_pairs.values()),
        "checks": checks,
        "output_sha256": sha256(output_bytes),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(output_bytes)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
