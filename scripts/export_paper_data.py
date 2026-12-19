"""Export the current data release to the implementation checkout."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def public_metadata(value):
    """Keep runtime graph fields and scores; omit free-form relation review notes."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "reviewed_relation" and isinstance(item, dict):
                item = {k: v for k, v in item.items() if k not in {"reason", "condition"}}
            result[key] = public_metadata(item)
        return result
    if isinstance(value, list):
        return [public_metadata(item) for item in value]
    if isinstance(value, str) and value.startswith("round(p/n,3), 0<=p<=n<=48, n>=1;"):
        return "round(p/n,3), 0<=p<=n<=48, n>=1; 0 or 1 when no valid counts are available"
    return value


def export(data_root, output):
    manifest = json.loads((data_root / "manifest.json").read_text())
    destination = output / "data"
    previous = json.loads((destination / "manifest.json").read_text())["files"] if (destination / "manifest.json").exists() else []
    records = []
    for record in manifest["files"]:
        relative = Path(record["path"])
        if relative == Path("RELEASE_LIMITATIONS.md"):
            source = data_root / relative
            if digest(source) != record["sha256"]:
                raise ValueError(f"Source checksum mismatch: {source}")
            shutil.copy2(source, output / relative)
            continue
        if relative.parts[0] not in {"experiments", "benchmarks", "skillsets"}:
            continue
        if "traces" in relative.parts or relative.name == "rename_report.json":
            continue
        source = data_root / relative
        if digest(source) != record["sha256"]:
            raise ValueError(f"Source checksum mismatch: {source}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative.suffix == ".json":
            target.write_text(json.dumps(public_metadata(json.loads(source.read_text())), indent=2, ensure_ascii=False) + "\n")
        elif relative.suffix == ".jsonl":
            rows = [public_metadata(json.loads(line)) for line in source.read_text().splitlines() if line.strip()]
            target.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows))
        elif not target.exists() or digest(target) != record["sha256"]:
            shutil.copy2(source, target)
        records.append({"path": relative.as_posix(), "bytes": target.stat().st_size, "sha256": digest(target)})
    keep = {r["path"] for r in records}
    for record in previous:
        if record["path"] not in keep:
            (destination / record["path"]).unlink(missing_ok=True)
    (destination / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": records}, indent=2) + "\n")
    paper_records = [{"path": "data/" + r["path"], "bytes": r["bytes"], "sha256": r["sha256"]} for r in records]
    for source in [destination / "manifest.json", output / "README.md", output / "RELEASE_LIMITATIONS.md", *sorted((output / "tables").glob("*"))]:
        if source.is_file():
            paper_records.append({"path": source.relative_to(output).as_posix(), "bytes": source.stat().st_size, "sha256": digest(source)})
    (output / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": sorted(paper_records, key=lambda r: r["path"])}, indent=2) + "\n")
    print(f"Exported {len(records)} data files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "paper")
    args = parser.parse_args()
    export(args.data_root, args.output)
