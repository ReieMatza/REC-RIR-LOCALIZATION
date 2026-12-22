#!/usr/bin/env python3
"""P0, ACE corpus (Eaton et al.; Zenodo 6257551, CC BY 4.0 on Zenodo; 7 rooms at Imperial College, 2 microphone positions per room).

Geometry: the ACE technical report (arXiv:1606.03365), Tables 1 and 2: room (L, W, H), source position, and the centre of each array, plus channel 1
of the 8-channel linear array, in metres; every array and the source at 1.19 m (the Chromebook at 0.68 / 0.72 m). One channel per array:
  Crucif   channel 1 = the central microphone (report Sec. 1.2.1): exact position;
  Lin8Ch   channel 1: exact position (Table 2, "Ch 1 of 8-ch. linear");
  Mobile   channel 1 at the array centre (3 elements within a few cm; the element layout is not given);
  EM32     channel 1 at the sphere centre (radius 4.2 cm);
  Chromebook channel 1 at the centre of the 2-channel laptop.
The "Single" set duplicates one of these channels (checked: it is compared with each config's channel 1 and skipped if equal).
RT60: the corpus' measured full-band T60, mean over the channels of the configuration (Data/..._Corpus_Mean_DRRs_and_T60s.csv, "Mean T60").
2 ms rule: the median is taken per recording session (room x microphone position, across its arrays): ACE's sessions have different
latencies (position 1 about +3 to +5 ms against position 2 in the first build, grouped per array type).
Office 2 has a notch (79 x 113 cm, drawing) and the Building Lobby a column: both are kept and flagged (ID rules decide).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_common import TREES, write  # noqa: E402

A = Path("/storage/reie/data/external/ace")
X = A / "x"
H = 1.19
# room: code, (L, W, H), source, {pos: {config: (x, y, z)}}
ROOMS = {
    "Office_1": ("502", (3.32, 4.83, 2.95), (2.06, 1.04, H), {1: {"Crucif": (2.66, 2.14, H), "Mobile": (2.29, 2.15, H), "Lin8Ch": (1.68, 2.14, H), "EM32": (2.94, 2.15, H), "Chromebook": (3.02, 2.15, .68)},
                                                             2: {"Crucif": (2.49, 3.69, H), "Mobile": (2.15, 3.69, H), "Lin8Ch": (1.55, 3.67, H), "EM32": (2.92, 3.69, H), "Chromebook": (2.97, 3.49, .68)}}),
    "Office_2": ("803", (3.22, 5.1, 2.94), (1.41, 1.73, H), {1: {"Crucif": (1.25, 2.81, H), "Mobile": (1.25, 2.62, H), "Lin8Ch": (0.6, 2.78, H), "EM32": (2.69, 2.84, H), "Chromebook": (2.04, 2.84, .68)},
                                                            2: {"Crucif": (2.25, 4.35, H), "Mobile": (2.05, 4.16, H), "Lin8Ch": (1.34, 4.16, H), "EM32": (1.25, 4.25, H), "Chromebook": (0.83, 4.13, .68)}}),
    "Meeting_Room_1": ("503", (6.61, 5.11, 2.95), (1.39, 1.26, H), {1: {"Crucif": (2.74, 0.48, H), "Mobile": (2.74, 0.82, H), "Lin8Ch": (2.74, 1.38, H), "EM32": (2.74, 0.17, H), "Chromebook": (2.74, 1.65, .68)},
                                                                   2: {"Crucif": (3.96, 0.52, H), "Mobile": (3.96, 0.85, H), "Lin8Ch": (3.96, 1.38, H), "EM32": (3.96, 0.21, H), "Chromebook": (3.96, 1.55, .68)}}),
    "Meeting_Room_2": ("611", (10.3, 9.07, 2.63), (4.65, 4.07, H), {1: {"Crucif": (3.0, 4.39, H), "Mobile": (3.0, 3.99, H), "Lin8Ch": (3.0, 3.35, H), "EM32": (3.0, 4.79, H), "Chromebook": (3.0, 5.19, .68)},
                                                                   2: {"Crucif": (2.0, 4.39, H), "Mobile": (2.0, 3.99, H), "Lin8Ch": (2.0, 3.35, H), "EM32": (2.0, 4.79, H), "Chromebook": (2.0, 5.19, .68)}}),
    "Lecture_Room_1": ("508", (6.93, 9.73, 3.0), (3.65, 3.73, H), {1: {"Crucif": (2.81, 3.84, H), "Mobile": (2.8, 3.44, H), "Lin8Ch": (2.89, 2.8, H), "EM32": (2.79, 4.24, H), "Chromebook": (2.83, 4.64, .68)},
                                                                  2: {"Crucif": (1.07, 3.92, H), "Mobile": (1.07, 3.52, H), "Lin8Ch": (1.07, 2.88, H), "EM32": (1.16, 4.32, H), "Chromebook": (1.16, 4.72, .68)}}),
    "Lecture_Room_2": ("403a", (13.6, 9.29, 2.94), (6.03, 3.14, H), {1: {"Crucif": (5.09, 5.87, H), "Mobile": (5.09, 5.47, H), "Lin8Ch": (5.09, 4.83, H), "EM32": (5.09, 6.27, H), "Chromebook": (5.09, 6.67, .68)},
                                                                    2: {"Crucif": (3.93, 5.87, H), "Mobile": (3.93, 5.47, H), "Lin8Ch": (3.93, 4.83, H), "EM32": (3.93, 6.27, H), "Chromebook": (3.93, 6.67, .68)}}),
    "Building_Lobby": ("EE_lobby", (4.47, 5.13, 3.18), (1.98, 0.61, H), {1: {"Crucif": (2.69, 2.02, H), "Mobile": (2.33, 2.0, H), "Lin8Ch": (1.71, 2.03, H), "EM32": (3.1, 2.04, H), "Chromebook": (2.1, 3.49, .72)},
                                                                        2: {"Crucif": (2.62, 3.51, H), "Mobile": (2.25, 3.49, H), "Lin8Ch": (1.62, 3.54, H), "EM32": (2.95, 3.49, H), "Chromebook": (3.35, 3.41, .72)}}),
}
EXACT = {"Crucif": True, "Lin8Ch": True, "Mobile": False, "EM32": False, "Chromebook": False}
FLAG = {"Office_2": "notch in one corner (drawing: 79 x 113 cm)", "Building_Lobby": "lobby with a structural column"}


def t60s():
    d = pd.read_csv(A / "data_x/Data/20150814T154139_Corpus_Mean_DRRs_and_T60s.csv", skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d = d.iloc[:, :9]
    d.columns = ["config", "room", "decode", "pos", "chan", "fb_t60", "mean_t60", "fb_drr", "mean_drr"]
    return d.groupby(["config", "decode", "pos"]).mean_t60.first().to_dict()


def main(configs=("Crucif", "Lin8Ch", "Mobile", "EM32", "Chromebook")):
    T = t60s()
    rows, single = [], {}
    for room, (code, L, src, pos) in ROOMS.items():
        for p, cfg in pos.items():
            for c in configs:
                f = X / c / room / str(p) / f"{c}_{code}_{p}_RIR.wav"
                if not f.exists():
                    print("missing", f, flush=True); continue
                x, fs = sf.read(str(f), dtype="float64", always_2d=True)
                ch1 = x[:, 0]
                rt = float(T[(c, room, p)])
                m = np.array(cfg[c]); s = np.array(src)
                write("ace", f"ACE_{room}", f"P{p}_{c}", "Fostex", ch1, fs, L, m, s, rt, "ACE corpus measured full-band T60 (mean over the configuration's channels)", f"ace-{room}-P{p}",
                      extra={"channel": 1, "position_exact": EXACT[c], "room_flag": FLAG.get(room, ""), "n_channels": int(x.shape[1])})
                rows.append((room, p, c))
                sg = X / "Single" / room / str(p) / f"Single_{code}_{p}_RIR.wav"
                if sg.exists():
                    y, _ = sf.read(str(sg), dtype="float64")
                    n = min(len(y), len(ch1))
                    single[f"{room}/{p}/{c}"] = float(np.corrcoef(y[:n], ch1[:n])[0, 1])
    (TREES / "ace").mkdir(parents=True, exist_ok=True)
    (TREES / "ace" / "single_vs_channel1_corr.json").write_text(json.dumps(single, indent=1))
    print(len(rows), "RIRs written;", "Single best match per position:",
          {k: max(((c, v) for kk, v in single.items() if kk.rsplit("/", 1)[0] == k for c in [kk.rsplit("/", 1)[1]]), key=lambda t: t[1]) for k in {kk.rsplit("/", 1)[0] for kk in single}})


if __name__ == "__main__":
    main()
