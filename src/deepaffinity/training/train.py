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
from ..preprocess.manifest import read_manifest
from ..tracking import flatten, log_inputs, setup_mlflow, str_tags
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
    dl = DataLoader(
        ds,
        batch_size=cfg.train.micro_batch_size,
        shuffle=True,
        collate_fn=partial(collate, pad_id=tok.pad_token_id),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    total = cfg.train.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, warmup=cfg.train.warmup_steps, total=total)
    )
    accum = cfg.train.grad_accum
    use_bf16 = cfg.train.get("bf16", False) and device.type in ("cuda", "mps")

    setup_mlflow(cfg)
    # log_system_metrics: CPU / memory / disk every 10 s as system/* metrics (GPU: NVIDIA only);
    # apple_gpu_metrics adds GPU utilisation + memory on Apple silicon (MPS)
    with (
        mlflow.start_run(run_name=cfg.run_name, log_system_metrics=True) as run,
        apple_gpu_metrics(run.info.run_id, device),
    ):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.log_params(
            {
                "data.train_manifest_created": manifest["created"],
                "data.n_train_users": len(ds),
                "device": device.type,
            }
        )
        # lineage: code + resolved config + data hashes, on the run and inside every bundle
        lineage = build_lineage(
            cfg, layout, "train", ["common", "train"], mlflow_run_id=run.info.run_id
        )
        log_inputs(lineage, "training")  # run's Datasets field: the shards it trained on
        cfg_text = config_yaml(cfg)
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
        out_dir = Path(cfg.train.output_dir)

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

        step, it = 0, iter(dl)
        model.train()
        pbar = tqdm(total=total, desc="train", disable=not cfg.train.get("progress", True))
        while step < total:
            opt.zero_grad(set_to_none=True)
            running = 0.0
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dl)
                    batch = next(it)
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
            if cfg.train.save_every and step % cfg.train.save_every == 0:
                save(out_dir / f"step-{step}", step)
        pbar.close()
        final = out_dir / "final"
        save(final, step)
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
