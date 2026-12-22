"""
Write a powerslurm copy of a train.py config: data paths moved from RunAI (/storage/reie/data/) to scratch.

Called once per run by slurm/recrir_train.sbatch (on the first start; a requeued job reuses the file).
The repo's config/ and the data tree are never edited: rewritten path lists go into <out>/paths/.

  python slurm/cluster_config.py --config config/X.toml --out /scratch300/.../experiments/<run> \
      --data /scratch300/reiematza/data [--no-check]

Fails (exit 1) when a /storage path is left that it cannot map, or when listed files are missing.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import toml

OLD_DATA = "/storage/reie/data/"
LIST_KEYS = ("src_pathlist", "rir_pathlist", "noise_pathlist")  # lists of path-list files
CSV_KEYS = ("localization_csv",)  # single CSV files whose rows hold paths


def map_path(p: str, data: str) -> str:
    return data.rstrip("/") + "/" + p[len(OLD_DATA):] if p.startswith(OLD_DATA) else p


def rewrite_file(src: Path, dst: Path, data: str) -> None:
    """Copy src to dst with every /storage/reie/data/ prefix mapped to the scratch data root."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text().replace(OLD_DATA, data.rstrip("/") + "/"))


def lines(p: Path):
    return [l.strip() for l in p.read_text().splitlines() if l.strip()]


def find_storage(obj, where=""):
    """Every string still starting with /storage/ anywhere in the config."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from find_storage(v, f"{where}.{k}" if where else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_storage(v, f"{where}[{i}]")
    elif isinstance(obj, str) and obj.startswith("/storage/"):
        yield where, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="scratch data root that replaces /storage/reie/data/")
    ap.add_argument("--no-check", action="store_true", help="skip the file-existence and label checks")
    a = ap.parse_args()

    repo = Path.cwd()
    out = Path(a.out)
    paths_dir = out / "paths"
    cfg = toml.load(a.config)
    args = cfg["dataloader"]["args"]

    def localize(p: str) -> str:
        """Map one path-list or CSV file: write a rewritten copy under <out>/paths/ and return its path."""
        src = Path(map_path(p, a.data))
        if not src.is_absolute():
            src = repo / src
        if not src.exists():
            sys.exit(f"cluster_config: {p} -> {src} does not exist")
        rel = p[len(OLD_DATA):] if p.startswith(OLD_DATA) else p.lstrip("/")
        dst = paths_dir / rel
        rewrite_file(src, dst, a.data)
        return str(dst)

    for k in LIST_KEYS:
        if k in args:
            args[k] = [localize(p) for p in args[k]]
    for k in CSV_KEYS:
        if k in args:
            args[k] = localize(args[k])

    # Any other /storage/reie/data/ string (e.g. a single file) is mapped in place; anything else is an error.
    def map_all(obj):
        if isinstance(obj, dict):
            return {k: map_all(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [map_all(v) for v in obj]
        return map_path(obj, a.data) if isinstance(obj, str) else obj
    cfg = map_all(cfg)
    left = list(find_storage(cfg))
    if left:
        for where, v in left:
            print(f"cluster_config: unmapped path {where} = {v}")
        sys.exit("cluster_config: config still has /storage paths (copy that data to scratch and map it)")

    if not a.no_check:
        args = cfg["dataloader"]["args"]
        bad = 0
        for k in LIST_KEYS:
            for f in args.get(k, []):
                listed = lines(Path(f))
                missing = [p for p in listed if not os.path.exists(p)]
                print(f"check {k} {Path(f).name}: {len(listed)} paths, missing {len(missing)}", missing[:3])
                bad += len(missing)
        if "localization_csv" in args and "rir_pathlist" in args:
            col = (args.get("localization_csv_columns") or ["rir_path"])[0]
            labelled = {os.path.normpath(r[col]) for r in csv.DictReader(open(args["localization_csv"]))}
            for f in args["rir_pathlist"][:2]:  # train and validation RIRs need labels
                listed = lines(Path(f))
                n = sum(os.path.normpath(p) in labelled for p in listed)
                print(f"check labels {Path(f).name}: {n}/{len(listed)}")
                bad += len(listed) - n
        if bad:
            sys.exit(f"cluster_config: {bad} problems; not starting (is the data copy complete?)")

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "cluster.toml.tmp"
    toml.dump(cfg, open(tmp, "w"))
    os.replace(tmp, out / "cluster.toml")
    print(f"cluster_config: wrote {out / 'cluster.toml'}")


if __name__ == "__main__":
    main()
