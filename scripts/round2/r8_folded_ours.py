"""R8.1 companion: raw and mirror-folded angle + distance for the locked model and A8 on the cached
standard-protocol clips (full_test_cache_c2.pt: n = 5000, SNR U[5, 20], C2 lists, seed 2024). Evaluation only."""
import json
import os
import sys
from pathlib import Path

import toml
import torch

REPO = Path("/storage/reie/REC-RIR-LOCALIZATION")
CACHE = Path("/storage/reie/experiments/a4a-metadata-importance-full-test/full_test_cache_c2.pt")
RUNS = {
    "locked_s2024": (REPO / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml",
                     Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")),
    "a8_from_scratch": (Path(os.environ.get("A8_CONFIG", REPO / "config/Rec-RIR-a8-no-rir-reconstruction-miczfree-s2033-2gpu.toml")),  # on branch cursor/a8-no-rir-reconstruction-1d57
                        Path("/storage/reie/experiments/a8-no-rir-reconstruction-miczfree-s2033/ckpt/best.tar")),
}


def main():
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "/storage/reie/experiments/round2-r8/r8_folded_ours.json")
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    from scripts.eval_audio_vs_film import _eval_cached, _load_model

    cache = torch.load(CACHE, map_location="cpu", mmap=True)
    res = {"cache": str(CACHE), "cache_meta": cache.get("meta"), "models": {}}
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(RUNS)
    for name, (cfg_path, ckpt) in RUNS.items():
        if name not in only:
            continue
        cfg = toml.load(cfg_path)
        model, ep = _load_model(cfg, ckpt, dev)
        r = _eval_cached(model, cache, dev, condition="normal", rad_resolution=0.25, batchsize=32,
                         permute_seed=2024, noise_seed=2024, report_mirror=True)
        r.update({"checkpoint": str(ckpt), "checkpoint_epoch": ep, "config": str(cfg_path)})
        res["models"][name] = r
        del model
        torch.cuda.empty_cache()
        out.write_text(json.dumps(res, indent=1, default=str))  # save after each model
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["models"], indent=1, default=str))


if __name__ == "__main__":
    main()
