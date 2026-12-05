"""End a frozen 1340 trajectory at exactly one million actual optimizer updates."""
import argparse
import math
from pathlib import Path
import signal
from unittest.mock import patch

TARGET = 1_000_000


class AlreadyComplete(Exception):
    """The restored state is the authenticated endpoint."""


def train(worker, args):
    run = worker.run
    interval = worker.extend.SCHEDULE["checkpoint_every"]
    if TARGET % interval or TARGET % worker.extend.SCHEDULE["eval_every"]:
        raise ValueError("The target must coincide with a saved checkpoint and full evaluation")
    restore = run.restore_checkpoint
    save = run.save_checkpoint
    update = run.previous.update

    def checked_restore(path, model, optimizer, rng, identity):
        progress = restore(path, model, optimizer, rng, identity)
        step = progress["step"]
        if type(step) is not int or step < 0 or step > TARGET or step % interval:
            raise ValueError(f"Invalid saved update for this continuation: {step}")
        if step == TARGET:
            receipt = worker.read(path.parent / "progress.json")
            if (receipt["step"] != TARGET or receipt.get("checkpoint_sha256") != run.base.sha(path)
                    or any(receipt.get(key) != value for key, value in identity.items())):
                raise ValueError("Million-step endpoint is missing its matching checkpoint receipt")
            raise AlreadyComplete
        return progress

    def checked_update(model, optimizer, rng, data, step, recipe, schedule):
        if step >= TARGET:
            raise RuntimeError("An optimizer update beyond the million-step endpoint was requested")
        return update(model, optimizer, rng, data, step, recipe, schedule)

    def capped_save(path, model, optimizer, rng, progress, identity):
        save(path, model, optimizer, rng, progress, identity)
        if progress["step"] == TARGET:
            # The frozen worker checks its own stop flag immediately after this
            # save and then writes its regular SHA-256 receipt before returning.
            signal.raise_signal(signal.SIGTERM)

    try:
        with patch.object(run, "restore_checkpoint", checked_restore), \
             patch.object(run.previous, "update", checked_update), \
             patch.object(run, "save_checkpoint", capped_save):
            worker.train(args)
    except AlreadyComplete:
        print(f"{args.arm} seed {args.seed} already has a verified {TARGET}-step endpoint", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("kronh", "muonh"))
    parser.add_argument("seed", type=int, choices=(1340,))
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--source-state", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("--minutes must be finite and positive")
    import long_seed
    train(long_seed, args)


if __name__ == "__main__":
    main()
