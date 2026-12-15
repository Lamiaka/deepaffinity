"""Train DeepAffinity on preprocessed shards.  (da-train configs/x.yaml [key=value ...])

Checkpoints stay local (train.output_dir); metrics go to the tracker (MLflow).
"""

from __future__ import annotations

import math
import random
import sys
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from .. import registry
from ..config import load_config
from ..device import pick_device
from ..features import LabelSpace
from ..features.encoding import tokenizer_fingerprint
from ..features.tokenizer import build_tokenizer, text_format
from ..lineage import build_lineage, config_yaml, summary_tags
from ..modeling import build_model, save_bundle
from ..preprocess.layout import Layout
from ..preprocess.manifest import config_hash, read_manifest
from ..tracking import flatten, log_inputs, setup_mlflow, str_tags
from .batching import fixed_batches, padding_efficiency, token_budget_batches
from .dataset import ShardDataset, collate
from .gpu_metrics import apple_gpu_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


RESUME_FILE = "resume.pt"


def _resume_hash(cfg) -> str:
    """Hash of what determines the training maths. Ignores train.resume (the restart adds it)
    and WHERE things live (data.root, model.backbone folder, output dirs, tracking, registry),
    so a run can resume on another machine, e.g. a restarted cloud job on a fresh disk."""
    c = OmegaConf.to_container(cfg, resolve=True)
    c["train"].pop("resume", None)
    c["train"].pop("output_dir", None)
    c.get("data", {}).pop("root", None)
    c.get("model", {}).pop("backbone", None)
    for section in ("eval", "tracking", "registry"):
        c.pop(section, None)
    return config_hash(c)


def save_resume_state(path: Path, model, opt, sched, step, epoch, pos, run, cfg) -> None:
    """Everything needed to continue exactly here: weights, optimizer, LR schedule, position in
    the seeded data order, RNG and the MLflow run. One file, overwritten (written to a temp
    file first, so a crash mid-write keeps the previous state)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "step": step,
            "epoch": epoch,
            "pos": pos,
            "run_id": run.info.run_id,
            "config_hash": _resume_hash(cfg),
            "rng": {
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
                "numpy": np.random.get_state(),
            },
        },
        tmp,
    )
    tmp.replace(path)


def load_resume_state(cfg, path: Path, model, opt, sched) -> dict | None:
    """train.resume=true: continue from train.output_dir/resume.pt if it exists."""
    if not path.exists():
        print(f"train.resume: no {path}, starting from scratch")
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config_hash"] != _resume_hash(cfg):
        raise SystemExit(
            f"{path} was written with a different config (hash {state['config_hash']}); "
            "resume needs the same config and overrides, or delete the file to start over"
        )
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    torch.set_rng_state(state["rng"]["torch"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    return state


def check_compatible(manifest: dict, tok, fmt, aspects) -> None:
    """Refuse shards built with a different tokenizer, text format or aspect order."""
    problems = []
    if manifest["tokenizer_fingerprint"] != tokenizer_fingerprint(tok):
        problems.append("tokenizer")
    if manifest["text_format"] != fmt.to_dict():
        problems.append(f"text format {manifest['text_format']} vs {fmt.to_dict()}")
    if manifest["aspects"] != list(aspects):
        problems.append("aspect order")
    if problems:
        raise ValueError(
            "training shards do not match the model config: "
            + ", ".join(problems)
            + ". Re-run da-preprocess-train."
        )


def train(cfg) -> Path:
    set_seed(cfg.seed)
    device = pick_device(cfg.train.device)
    layout = Layout.from_cfg(cfg)
    manifest = read_manifest(layout.train)
    labels = LabelSpace.load(layout.labels)
    tok = build_tokenizer(cfg.model)
    fmt = text_format(cfg.model)
    check_compatible(manifest, tok, fmt, labels.aspect_names)

    ds = ShardDataset(layout.shards, len(labels.aspect_names))
    model = build_model(cfg.model, tok, labels).to(device)
    mb = cfg.train.micro_batch_size
    batch_tokens = cfg.train.get("batch_tokens")
    lengths = np.fromiter((len(x) for x in ds.cols["input_ids"]), dtype=np.int64, count=len(ds))
    if batch_tokens and int(batch_tokens) < fmt.max_length:
        print(
            f"WARNING: train.batch_tokens={batch_tokens} < model.max_length={fmt.max_length}: "
            "histories longer than the budget are trained alone (one per micro-batch)"
        )

    def epoch_batches(epoch: int) -> list[list[int]]:
        """Row indices of every micro-batch of one epoch, in a seeded order."""
        seed = cfg.seed * 100_003 + epoch
        if batch_tokens:
            return token_budget_batches(lengths, int(batch_tokens), seed)
        return fixed_batches(len(ds), mb, seed)

    def epoch_loader(epoch: int, skip: int = 0) -> DataLoader:
        """Micro-batches of one epoch, minus the first `skip` (resume)."""
        return DataLoader(
            ds,
            batch_sampler=epoch_batches(epoch)[skip:],
            collate_fn=partial(collate, pad_id=tok.pad_token_id),
        )

    plan0 = epoch_batches(0)
    batching = {
        "train.micro_batches_per_epoch": len(plan0),
        "train.rows_per_micro_batch_mean": round(len(ds) / max(1, len(plan0)), 2),
        "train.padding_efficiency": round(padding_efficiency(lengths, plan0), 4),
    }
    print(
        "batching: "
        + ("token budget " + str(batch_tokens) if batch_tokens else f"{mb} rows")
        + f", {batching}"
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    total = cfg.train.max_steps
    if cfg.train.get("epochs"):  # overrides max_steps: N passes over every training history
        total = math.ceil(cfg.train.epochs * len(plan0) / cfg.train.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, warmup=cfg.train.warmup_steps, total=total)
    )
    accum = cfg.train.grad_accum
    save_every = cfg.train.save_every
    if save_every == "epoch":  # one bundle per pass (steps in the first epoch's plan)
        save_every = math.ceil(len(plan0) / accum)
    use_bf16 = cfg.train.get("bf16", False) and device.type in ("cuda", "mps")
    out_dir = Path(cfg.train.output_dir)
    state_path = out_dir / RESUME_FILE
    resume = (
        load_resume_state(cfg, state_path, model, opt, sched) if cfg.train.get("resume") else None
    )
    if resume:
        print(f"resuming {state_path} at step {resume['step']} (MLflow run {resume['run_id']})")

    setup_mlflow(cfg)
    # log_system_metrics: CPU / memory / disk every 10 s as system/* metrics (GPU: NVIDIA only);
    # apple_gpu_metrics adds GPU utilisation + memory on Apple silicon (MPS)
    with (
        mlflow.start_run(
            run_id=resume["run_id"] if resume else None,
            run_name=None if resume else cfg.run_name,
            log_system_metrics=True,
        ) as run,
        apple_gpu_metrics(run.info.run_id, device),
    ):
        # lineage: code + resolved config + data hashes, on the run and inside every bundle
        lineage = build_lineage(
            cfg, layout, "train", ["common", "train"], mlflow_run_id=run.info.run_id
        )
        cfg_text = config_yaml(cfg)
        if not resume:  # a resumed run already has its params, tags and lineage
            mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
            mlflow.log_params(
                {
                    "data.train_manifest_created": manifest["created"],
                    "data.n_train_users": len(ds),
                    "train.total_steps": total,
                    **batching,
                    "device": device.type,
                }
            )
            log_inputs(lineage, "training")  # run's Datasets field: the shards it trained on
            mlflow.set_tags(
                str_tags(
                    {
                        **summary_tags(lineage),
                        "data.name": cfg.data.name,
                        "data.version": cfg.data.version,
                        "data.normalizer": cfg.data.get("normalizer", "v1"),
                        "data.split_mode": cfg.data.get("split", {}).get("mode", "temporal"),
                        "stage": "train",
                    }
                )
            )
            mlflow.log_dict(lineage, "lineage/lineage.json")
            mlflow.log_text(cfg_text, "lineage/config.yaml")
            for stage in ("common", "train"):
                mlflow.log_artifact(str(layout.root / stage / "manifest.json"), f"lineage/{stage}")

        def save(path: Path, step_: int) -> None:
            save_bundle(
                path,
                model,
                tok,
                labels,
                fmt,
                lineage={**lineage, "step": step_},
                config_text=cfg_text,
            )

        step, epoch, pos = (resume["step"], resume["epoch"], resume["pos"]) if resume else (0, 0, 0)
        it = iter(epoch_loader(epoch, pos))
        resume_every = int(cfg.train.get("resume_every") or 0)
        model.train()
        pbar = tqdm(
            total=total, initial=step, desc="train", disable=not cfg.train.get("progress", True)
        )
        while step < total:
            opt.zero_grad(set_to_none=True)
            running = 0.0
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    epoch, pos = epoch + 1, 0
                    it = iter(epoch_loader(epoch))
                    batch = next(it)
                pos += 1
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = model(**batch)["loss"] / accum
                loss.backward()
                running += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            opt.step()
            sched.step()
            step += 1
            pbar.update(1)
            if step % cfg.train.log_every == 0:
                mlflow.log_metrics(
                    {"train/loss": running, "train/lr": sched.get_last_lr()[0]}, step=step
                )
            if save_every and step % save_every == 0:
                save(out_dir / f"step-{step}", step)
            if resume_every and step % resume_every == 0 and step < total:
                save_resume_state(state_path, model, opt, sched, step, epoch, pos, run, cfg)
        pbar.close()
        final = out_dir / "final"
        save(final, step)
        state_path.unlink(missing_ok=True)  # finished: nothing to resume
        if registry.enabled(cfg):
            try:
                info = registry.register_bundle(cfg, final)
                print(f"registered {info['name']} version {info['version']}")
            except Exception as e:  # never lose a finished training run to a registry hiccup
                print(f"WARNING: model registration failed ({e!r}); the bundle is at {final}")
    return final


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    print(train(load_config(argv[0], argv[1:])))


if __name__ == "__main__":
    main()
