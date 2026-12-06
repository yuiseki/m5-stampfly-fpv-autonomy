"""Replay videos of the trained policies (the student sees the true pipeline: VGA, blur, noise, JPEG q75).

  python scripts/replay_policy.py --policy teacher --out results/replays
  python scripts/replay_policy.py --policy student --out results/replays
  python scripts/replay_policy.py --policy teacher --find collision   # first fixed-seed episode with that outcome
"""
import argparse
import pickle
import sys
from pathlib import Path

import jax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import CONDITIONS, student_true_pipeline  # noqa: E402
from replay_baselines import to_h264  # noqa: E402

from stampfly_fpv import config, ppo, viz  # noqa: E402
from stampfly_fpv.env import Env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["teacher", "student"], default="teacher")
    ap.add_argument("--teacher", default="checkpoints/teacher/teacher.pkl")
    ap.add_argument("--student", default="checkpoints/student/student.pkl")
    ap.add_argument("--conditions", nargs="*", default=["1gate_nominal", "1gate_randomised", "3gates_randomised"])
    ap.add_argument("--find", default=None, help="search the fixed seeds for an episode with this outcome")
    ap.add_argument("--out", default="results/replays")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cname in args.conditions:
        ov, rnd, seed = CONDITIONS[cname]
        env = Env(config.load(overrides=ov), randomize=rnd)
        if args.policy == "teacher":
            d = pickle.load(open(args.teacher, "rb"))
            act = jax.jit(ppo.policy_fn(ppo.ActorCritic(), d["params"], d["norm"]))
            pol = lambda e, s, k, img, fi: act(e.privileged_obs(s))  # noqa: E731
            frames = True
        else:
            pol = student_true_pipeline(env, args.student)
            frames = True
        keys = jax.random.split(jax.random.PRNGKey(seed), 64)
        for i, k in enumerate(keys):
            # the student needs the rendered frames to act, so it cannot search without them
            search_frames = frames if (args.find is None or args.policy == "student") else False
            recs, meta = viz.record_episode(env, pol, k, frames=search_frames)
            if args.find is None or meta["outcome"] == args.find:
                if args.find is not None and not search_frames:   # re-record with frames
                    recs, meta = viz.record_episode(env, pol, k)
                break
        tag = f"{args.policy}_{cname}" + (f"_{args.find}" if args.find else "")
        tmp = out / f"{tag}.raw.mp4"
        viz.write_video(recs, meta, tmp, title=f"{args.policy} ({'FPV, true pipeline' if args.policy == 'student' else 'privileged'}), "
                                               f"{cname}, seed episode {i}")
        to_h264(tmp, out / f"{tag}.mp4")
        print(tag, meta["outcome"], len(recs), flush=True)


if __name__ == "__main__":
    main()
