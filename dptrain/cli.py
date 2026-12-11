"""Command line entry points."""
import argparse
import json
import sys

import numpy as np

from . import grads as grads_mod
from . import noise as noise_mod
from .account import Accountant
from .data import Dataset, synthetic
from .engine import Engine, EngineConfig, InjectedFailure
from .process_engine import ProcessEngine, ProcConfig, ProcessError
from .state import load as load_checkpoint


def _dataset(args):
    if args.data and args.data != "synthetic":
        return Dataset.load(args.data)
    return synthetic(n=args.n, dim=args.dim, classes=args.classes, seed=args.seed + 1)


def _engine(args):
    data = _dataset(args)
    params = grads_mod.init_params(data.classes, data.dim, seed=args.seed)
    cfg = EngineConfig(
        steps=args.steps,
        batch=args.batch,
        chunk_size=args.chunks,
        workers=args.workers,
        mode=args.mode,
        sigma=args.sigma,
        clip=args.clip,
        lr=args.lr,
        beta=args.beta,
        delta=args.delta,
        seed=args.seed,
        clip_w=args.clip_w,
        clip_b=args.clip_b,
        sigma_w=args.sigma_w,
        sigma_b=args.sigma_b,
        release_convention=args.release_convention,
    )
    engine = Engine(data, params.flat(), cfg)
    if args.load:
        state = engine.load(args.load)
        print(json.dumps({"loaded": args.load, "step": state["step"],
                          "spent_epsilon": state["spent_epsilon"]}), file=sys.stderr)
    return engine


def cmd_train_ipc(args):
    data = _dataset(args)
    params = grads_mod.init_params(data.classes, data.dim, seed=args.seed).flat()
    cfg = ProcConfig(batch=args.batch, workers=args.workers, sigma=args.sigma,
                     clip=args.clip, lr=args.lr, beta=args.beta, delta=args.delta,
                     seed=args.seed, timeout=args.timeout,
                     clip_w=args.clip_w, clip_b=args.clip_b,
                     sigma_w=args.sigma_w, sigma_b=args.sigma_b,
                     release_convention=args.release_convention)
    eng = ProcessEngine(data, params, cfg)
    try:
        if args.load:
            eng.load(args.load, workers=args.load_workers or None)
        history = []
        for i in range(args.steps):
            if args.kill_at and i == args.kill_at[0]:
                eng.kill_worker(args.kill_at[1] % len(eng.workers))
            plan = eng.next_plan() if hasattr(eng, 'next_plan') else eng.sampler.plan(eng.step)
            try:
                out = eng.run_step(plan)
            except ProcessError as exc:
                print(json.dumps({"step": i, "failed": str(exc)}), file=sys.stderr)
                break
            row = {"step": out.step, "version": out.version, "batch": out.batch,
                   "loss": out.loss, "epsilon": out.epsilon, "attempts": out.attempts,
                   "restarts": out.restarts, "duplicates": out.duplicate_replies}
            history.append(row); print(json.dumps(row, sort_keys=True))
        if args.save:
            eng.save(args.save)
        if args.json:
            print(json.dumps({"step": eng.step, "attempted": eng.accountant.attempted,
                              "epsilon": eng.accountant.epsilon(),
                              "workers": len(eng.workers), "history": history}, sort_keys=True))
    finally:
        eng.close()
    return 0


def cmd_train(args):
    engine = _engine(args)
    history = []
    for i in range(args.steps):
        plan = engine.next_plan()
        try:
            result = engine.run_step(plan)
        except InjectedFailure as exc:
            print(json.dumps({"step": plan.step, "failed": str(exc)}), file=sys.stderr)
            continue
        row = {
            "step": result.step,
            "batch": result.batch,
            "loss": result.loss,
            "epsilon": result.epsilon,
            "params_norm": result.params_norm,
            "grad_norm": float(np.linalg.norm(result.grad)),
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True))
    if args.save:
        engine.save(args.save)
    if args.json:
        print(json.dumps({"report": engine.report(), "history": history}, sort_keys=True))
    return 0


def cmd_audit(args):
    state = load_checkpoint(args.checkpoint)
    report = {
        "checkpoint": args.checkpoint,
        "version": state["version"],
        "step": state["step"],
        "spent_epsilon": state["spent_epsilon"],
        "params_norm": float(np.linalg.norm(state["params"])),
        "delta": args.delta,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


def cmd_noise(args):
    n = noise_mod.noise_vector(args.seed, args.key, args.size)
    print(json.dumps({
        "seed": args.seed,
        "key": args.key,
        "size": args.size,
        "mean": float(np.mean(n)),
        "std": float(np.std(n)),
        "checksum": float(np.sum(n * np.arange(1, args.size + 1))),
    }, sort_keys=True))
    return 0


def cmd_generate(args):
    data = synthetic(n=args.n, dim=args.dim, classes=args.classes, seed=args.seed)
    data.save(args.out)
    print(json.dumps({"out": args.out, "n": len(data), "meta": data.meta}, sort_keys=True))
    return 0


def cmd_epsilon(args):
    acc = Accountant(delta=args.delta, sigma=args.sigma, q_default=args.q)
    acc.attempted = args.steps
    print(json.dumps(acc.report(), sort_keys=True))
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="dptrain", description="auditable DP training engine")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--steps", type=int, default=8)
    common.add_argument("--batch", type=int, default=64)
    common.add_argument("--chunks", type=int, default=0, help="physical micro-batch size; 0 = whole step")
    common.add_argument("--workers", type=int, default=1)
    common.add_argument("--mode", choices=["replica", "shard"], default="replica")
    common.add_argument("--sigma", type=float, default=0.1)
    common.add_argument("--clip", type=float, default=1.0)
    common.add_argument("--lr", type=float, default=0.5)
    common.add_argument("--beta", type=float, default=0.0)
    common.add_argument("--delta", type=float, default=1e-5)
    common.add_argument("--seed", type=int, default=7)
    common.add_argument("--n", type=int, default=512)
    common.add_argument("--dim", type=int, default=8)
    common.add_argument("--classes", type=int, default=16)
    common.add_argument("--data", default="synthetic")
    common.add_argument("--save", default="")
    common.add_argument("--load", default="")
    common.add_argument("--json", action="store_true")
    common.add_argument("--clip-w", type=float, default=None,
                        help="per-group clip bound for the weight matrix; enables per-group mode")
    common.add_argument("--clip-b", type=float, default=None,
                        help="per-group clip bound for the bias column")
    common.add_argument("--sigma-w", type=float, default=None,
                        help="noise multiplier for the weight group (defaults to --sigma)")
    common.add_argument("--sigma-b", type=float, default=None,
                        help="noise multiplier for the bias group (defaults to --sigma)")
    common.add_argument("--release-convention", choices=["rdp", "epsilon_sum"],
                        default="rdp", help="how per-group releases compose into total epsilon")

    t = sub.add_parser("train", parents=[common])
    t.set_defaults(func=cmd_train)

    ti = sub.add_parser("train-ipc", parents=[common])
    ti.add_argument("--timeout", type=float, default=5.0)
    ti.add_argument("--kill-at", type=int, nargs=2, default=None, metavar=("STEP", "WORKER"))
    ti.add_argument("--load-workers", type=int, default=0)
    ti.set_defaults(func=cmd_train_ipc)

    a = sub.add_parser("audit")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--delta", type=float, default=1e-5)
    a.set_defaults(func=cmd_audit)

    n = sub.add_parser("noise")
    n.add_argument("--seed", type=int, default=7)
    n.add_argument("--key", type=int, default=0)
    n.add_argument("--size", type=int, default=16)
    n.set_defaults(func=cmd_noise)

    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=512)
    g.add_argument("--dim", type=int, default=8)
    g.add_argument("--classes", type=int, default=16)
    g.add_argument("--seed", type=int, default=4)
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("epsilon")
    e.add_argument("--q", type=float, default=0.125)
    e.add_argument("--sigma", type=float, default=1.1)
    e.add_argument("--steps", type=int, default=10)
    e.add_argument("--delta", type=float, default=1e-5)
    e.set_defaults(func=cmd_epsilon)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
