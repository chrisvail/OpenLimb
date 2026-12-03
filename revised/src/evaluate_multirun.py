"""Run evaluate_model on every job of a hydra multirun.

Usage: python src/eval_multirun.py [multirun/<date>/<time>] [--dry-run]
Defaults to the latest multirun.
"""
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

EVAL_SCRIPT = Path(__file__).parent / "evaluate_model.py"
MULTIRUN_DIR = Path(__file__).parent.parent / "multirun"
# Training overrides that evaluation also needs
KEEP = ("model.", "surrogate_arch", "experiment")


def build_command(job):
    choices = OmegaConf.load(job / ".hydra" / "hydra.yaml").hydra.runtime.choices
    overrides = OmegaConf.load(job / ".hydra" / "overrides.yaml")
    model_cfg = OmegaConf.load(job / ".hydra" / "config.yaml").model
    dropout = model_cfg.get("measurement_dropout")
    ckpt = (job / "checkpoints" / "last.ckpt").resolve()
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    # null makes evaluate_model skip the dropped measurements section
    if OmegaConf.is_dict(dropout):
        # Hydra override syntax doesn't accept python's quoted dict keys
        dropout = "{" + ",".join(f"{k}:{'null' if v is None else v}" for k, v in dropout.items()) + "}"
    dropout = dropout or "null"

    return [sys.executable, str(EVAL_SCRIPT),
            f"model={choices['model']}",
            f"data={choices['data']}",
            *[o for o in overrides if o.lstrip("+~").startswith(KEEP)],
            f"++model.measurement_dropout={dropout}",
            f"model_checkpoint='{ckpt}'"]


def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    # <date>/<time> folder names sort chronologically
    root = Path(args[0]) if args else max(p.parent for p in MULTIRUN_DIR.glob("*/*/multirun.yaml"))
    print(f"Multirun: {root.resolve()}")
    jobs = sorted((p for p in root.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    # Build everything first so a missing file fails before any evaluation starts
    commands = [build_command(job) for job in jobs]

    failed = []
    for job, cmd in zip(jobs, commands):
        print(f"\n=== job {job.name} ===\n{' '.join(cmd[2:])}", flush=True)
        if "--dry-run" not in sys.argv and subprocess.run(cmd, check=False).returncode != 0:
            failed.append(job.name)

    print(f"\n{len(jobs)} jobs, failed: {failed or 'none'}")


if __name__ == "__main__":
    main()