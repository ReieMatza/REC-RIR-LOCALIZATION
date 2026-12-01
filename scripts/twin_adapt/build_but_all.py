#!/usr/bin/env python3
"""Build a rotated BUT ReverbDB tree with every microphone-source pair (twin-adapt phase 1.2).

Rebuilds the convention of ``/storage/reie/Filteted and rotated BUT`` (whose export script is lost):
  * one sample per RIR measurement folder ``ROOM/MicID01/SpkIDnn_date_{S,T}/MM``, speaker 1 of the setup
    (the old export used speaker index 1 and ``_S`` folders only);
  * original frame: x = BUT "Width", y = BUT "Depth", z = "Height";
  * the microphone's nearest wall (in plan) is rotated to y = 0 with a proper rotation
    (same maps as ``prepare_dechorate_arr01.rotate_to_y0``); 90-degree walls swap the plan extents;
  * RT60: the old tree used the per-pair annotated ``EnvMic{MM}RelRT60``. Per the twin-adapt plan, ``rotated.RT60``
    here is the per-room value: the median over the room's pairs of that annotation
    (RT60_source "mic_meta.txt RelRT60, room median"); the per-pair value is kept in ``rotated.RT60_pair_annotated``;
  * the RIR wav (16 kHz, as distributed) is copied unchanged; when a folder holds several versions,
    the lexicographically last one is used (what ``eval_but`` reads).
No near-wall / inset filtering. Sample dirs: ``ROOM/M{MM}/S{setup}-1`` for ``_S`` folders and
``ROOM/M{MM}/S{setup}-1-T`` for ``_T`` folders (retransmission sessions: same positions, separate
measurement).

Usage:
  python scripts/twin_adapt/build_but_all.py build [--raw /storage/data/but] [--out /storage/reie/data/but-all]
  python scripts/twin_adapt/build_but_all.py check   # compare with the existing 66-sample tree
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import shutil
from pathlib import Path

RAW = Path("/storage/data/but")
OUT = Path("/storage/reie/data/but-all")
OLD = Path("/storage/reie/Filteted and rotated BUT")

# Labels the old export wrote for each nearest wall (kept for exact reproduction).
ROT_LABEL = {"y0": ("none", 0), "yL": ("180", 180), "xL": ("ccw", 90), "x0": ("cw", 90)}


def parse_meta(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("$"):
            continue
        parts = line[1:].split("\t")
        if len(parts) >= 2:
            out[parts[0].strip()] = parts[1].strip()
    return out


def fnum(meta: dict, key: str) -> float:
    try:
        return float(meta[key])
    except (KeyError, ValueError):
        return float("nan")


def nearest_wall(x, y, Lx, Ly):
    d = {"x0": x, "xL": Lx - x, "y0": y, "yL": Ly - y}
    w = min(d, key=d.get)
    return w, d[w]


def rotate_to_y0(mx, my, sx, sy, wall, Lx, Ly):
    if wall == "y0":
        return mx, my, sx, sy, Lx, Ly
    if wall == "yL":
        return Lx - mx, Ly - my, Lx - sx, Ly - sy, Lx, Ly
    if wall == "x0":
        return Ly - my, mx, Ly - sy, sx, Ly, Lx
    if wall == "xL":
        return my, Lx - mx, sy, Lx - sx, Ly, Lx
    raise ValueError(wall)


def iter_measurements(raw: Path):
    for mm in sorted(raw.glob("*/MicID*/SpkID*_*_*/*/mic_meta.txt")):
        yield mm


def build_one(mm_path: Path, raw: Path):
    """Return (rel_dir, meta, wav_path) or (None, reason, None)."""
    folder = mm_path.parent
    spk_dir = folder.parent
    room = spk_dir.parent.parent.name
    m = re.match(r"SpkID(\d+)_(\d+)_([A-Z])$", spk_dir.name)
    if not m:
        return None, f"unparsed speaker folder {spk_dir.name}", None
    setup, date, tag = int(m.group(1)), m.group(2), m.group(3)
    mic_setup = int(re.sub(r"\D", "", spk_dir.parent.name))
    mic_id = int(folder.name)
    wavs = sorted((folder / "RIR").glob("*.wav"))
    if not wavs:
        return None, "no RIR wav", None
    meta = parse_meta(mm_path)
    Lx, Ly, Lz = fnum(meta, "EnvWidth"), fnum(meta, "EnvDepth"), fnum(meta, "EnvHeight")
    k = f"EnvMic{mic_id}"
    mx, my, mz = fnum(meta, k + "Width"), fnum(meta, k + "Depth"), fnum(meta, k + "Height")
    sx, sy, sz = fnum(meta, "EnvSpk1Width"), fnum(meta, "EnvSpk1Depth"), fnum(meta, "EnvSpk1Height")
    vals = [Lx, Ly, Lz, mx, my, mz, sx, sy, sz]
    if any(math.isnan(v) for v in vals):
        return None, "missing geometry", None
    rt60 = fnum(meta, k + "RelRT60")
    if math.isnan(rt60):
        return None, "missing RT60", None
    wall, dwall = nearest_wall(mx, my, Lx, Ly)
    mx2, my2, sx2, sy2, Lx2, Ly2 = rotate_to_y0(mx, my, sx, sy, wall, Lx, Ly)
    mode, deg = ROT_LABEL[wall]
    n_spk = len({key for key in meta if re.match(r"EnvSpk\d+Depth$", key)})
    sample = f"S{setup}-1" + ("" if tag == "S" else f"-{tag}")
    rel = Path(room) / f"M{mic_id:02d}" / sample
    out = {
        "dataset": "BUT ReverbDB",
        "source_sample_path": str(folder),
        "environment": {
            "env_id": int(float(meta.get("EnvID", "nan"))),
            "env_name": meta.get("EnvName", room),
            "env_type": meta.get("EnvType", ""),
        },
        "rotation": {"mode": mode, "degrees": deg},
        "original": {
            "room": {"width": Lx, "depth": Ly, "height": Lz, "volume": fnum(meta, "EnvVolume")},
            "source": {"width": sx, "depth": sy, "height": sz},
            "mic": {"width": mx, "depth": my, "height": mz},
        },
        "rotated": {
            "RT60": rt60,
            "RT60_source": "mic_meta.txt",
            "room_sz_x": Lx2,
            "room_sz_y": Ly2,
            "room_sz_z": Lz,
            "volume": fnum(meta, "EnvVolume"),
            "source_x": sx2,
            "source_y": sy2,
            "source_z": sz,
            "mic_x": mx2,
            "mic_y": my2,
            "mic_z": mz,
        },
        "scenario": {
            "speaker": f"S{setup}-1",
            "speaker_setup_id": setup,
            "speaker_index": 1,
            "microphone": f"M{mic_id:02d}",
            "mic_setup_id": mic_setup,
            "mic_index": mic_id,
        },
        "acoustics_from_mic_meta": {
            "RT30": fnum(meta, k + "RelRT30"),
            "RT20": fnum(meta, k + "RelRT20"),
            "EDT": fnum(meta, k + "RelEDT"),
            "rir_distance_m": fnum(meta, k + "RelDistanceRIRMeasured"),
            "rir_delay_s": fnum(meta, k + "RelDelayRIRMeasured"),
        },
        "twin_adapt": {
            "nearest_wall": wall,
            "d_wall_m": dwall,
            "session_tag": tag,
            "session_date": date,
            "n_speakers_in_setup": n_spk,
            "l_shaped_room": meta.get("Env2Depth", "Not Defined") not in ("", "Not Defined"),
            "env_temp_c": fnum(meta, "EnvTemp"),
            "rir_wav_versions": [w.name for w in wavs],
            "geometric_mic_src_dist_m": math.dist((mx, my, mz), (sx, sy, sz)),
        },
    }
    return rel, out, wavs[-1]


def build(raw: Path, out: Path):
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite (remove it first)")
    out.mkdir(parents=True)
    skipped = collections.Counter()
    per_room = collections.Counter()
    seen = set()
    n = 0
    for mm in iter_measurements(raw):
        rel, meta, wav = build_one(mm, raw)
        if rel is None:
            skipped[meta] += 1
            continue
        if rel in seen:
            skipped["duplicate sample name"] += 1
            continue
        seen.add(rel)
        d = out / rel
        (d / "RIR").mkdir(parents=True)
        shutil.copy2(wav, d / "RIR" / wav.name)
        (d / "rotated_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        per_room[rel.parts[0]] += 1
        n += 1
    # per-room RT60 = median of the per-pair annotations
    import statistics
    by_room = collections.defaultdict(list)
    metas = sorted(out.rglob("rotated_metadata.json"))
    for mp in metas:
        by_room[mp.relative_to(out).parts[0]].append(json.loads(mp.read_text(encoding="utf-8"))["rotated"]["RT60"])
    room_rt60 = {r: statistics.median(v) for r, v in by_room.items()}
    for mp in metas:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        rot = meta["rotated"]
        rot["RT60_pair_annotated"] = rot["RT60"]
        rot["RT60"] = room_rt60[mp.relative_to(out).parts[0]]
        rot["RT60_source"] = "mic_meta.txt RelRT60, room median"
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = {"n_samples": n, "room_rt60_median_of_annotated": room_rt60, "per_room": dict(per_room), "skipped": dict(skipped), "raw": str(raw)}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def check(out: Path):
    """Every sample of the old tree must be reproduced: same metadata values and identical wav bytes."""
    import filecmp

    n, bad = 0, []
    for old_meta in sorted(OLD.rglob("rotated_metadata.json")):
        rel = old_meta.parent.relative_to(OLD)
        new_meta = out / rel / "rotated_metadata.json"
        if not new_meta.is_file():
            bad.append((str(rel), "missing in new tree"))
            continue
        a = json.loads(old_meta.read_text(encoding="utf-8"))
        b = json.loads(new_meta.read_text(encoding="utf-8"))
        for blk in ("environment", "rotation", "original", "rotated", "scenario", "acoustics_from_mic_meta"):
            for key, va in a[blk].items():
                vb = b[blk].get(key)
                if blk == "rotated" and key == "RT60":
                    vb = b[blk].get("RT60_pair_annotated")
                if blk == "rotated" and key == "RT60_source":
                    continue
                if isinstance(va, dict):
                    for k2, v2 in va.items():
                        if not _eq(v2, (vb or {}).get(k2)):
                            bad.append((str(rel), f"{blk}.{key}.{k2}: {v2} != {(vb or {}).get(k2)}"))
                elif not _eq(va, vb):
                    bad.append((str(rel), f"{blk}.{key}: {va} != {vb}"))
        ow = sorted((old_meta.parent / "RIR").glob("*.wav"))
        nw = sorted((new_meta.parent / "RIR").glob("*.wav"))
        if [w.name for w in ow] != [w.name for w in nw] or not all(
            filecmp.cmp(x, y, shallow=False) for x, y in zip(ow, nw)
        ):
            bad.append((str(rel), "wav differs"))
        n += 1
    res = {"n_old_samples": n, "n_mismatches": len(bad), "mismatches": bad[:50]}
    print(json.dumps(res, indent=2))
    return res


def _eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "build":
        build(Path(a.raw), Path(a.out))
    else:
        check(Path(a.out))


if __name__ == "__main__":
    main()
