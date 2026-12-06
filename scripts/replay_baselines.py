"""Step 2 of the plan: run the untrained (random) policy and the handwritten privileged pilot, and write replay
videos (top view, clean vs degraded FPV, sticks, delay buffer). No training involved.

  python scripts/replay_baselines.py --out results/replays
"""
import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import jax

from stampfly_fpv import config, policies as P, viz
from stampfly_fpv.env import Env


def to_h264(src, dst):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", str(dst)], check=True)
    Path(src).unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/replays")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [("random", 1, False), ("scripted", 1, False), ("scripted", 1, True), ("scripted", 3, True)]
    for name, ng, rnd in runs:
        ov = [f"course.num_gates={ng}"] + (["course.room=[9.0,7.0,2.4]"] if ng > 1 else [])
        env = Env(config.load(overrides=ov), randomize=rnd)
        if name == "random":
            pol = lambda e, s, k, img, fi: P.random_policy(e, s, k)  # noqa: E731
        else:
            pol = lambda e, s, k, img, fi: P.scripted_policy(e, s)  # noqa: E731
        recs, meta = viz.record_episode(env, pol, jax.random.PRNGKey(args.seed))
        tag = f"{name}_{ng}gate_{'rand' if rnd else 'nominal'}"
        tmp = out / f"{tag}.raw.mp4"
        viz.write_video(recs, meta, tmp, title=f"{name} policy, {ng} gate(s), {'randomised' if rnd else 'nominal'}")
        to_h264(tmp, out / f"{tag}.mp4")
        print(tag, meta["outcome"], f"{len(recs)} steps", flush=True)


if __name__ == "__main__":
    main()
