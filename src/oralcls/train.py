"""Train every model of a config, one model per GPU at a time.

    python -m oralcls.train --config configs/train/baseline.yaml --trial --max-hours 3
    python -m oralcls.train --config configs/train/baseline.yaml

`--trial` trains one very short model of every run. It stops with an error if something is wrong, or
if the full training would take longer than `--max-hours`.

The full training writes to `outputs/<experiment>/`: `predictions.csv` with one row per scored photo
and model, `loss.csv` and `info.json`. The number of images a model trains on is fixed in the
config, and it is scored once, at the end, so nothing is chosen by looking at the scored photos.
Runs with the option `changes` also write `changed/<kind>.csv`, with the same photos made worse.
Runs with the option `extra` also write `extra.csv`, with held-out photos of another collection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import platform
import subprocess
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from oralcls.config import load_config
from oralcls.constants import LABEL_TO_INDEX, MALIGNANT_INDICES, NOT_CANCER, NUM_CLASSES
from oralcls.data.changes import CHANGES
from oralcls.data.dataset import PhotoDataset, scoring_loader, to_input, training_loader
from oralcls.data.index import check_files
from oralcls.data.transforms import eval_transform, train_transform, v1_transform
from oralcls.jobs import Job, add_extra, extra_files, job_files, list_jobs, load_extra
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.models.pretrained import PretrainedClassifier, learning_rate_groups, load_body
from oralcls.models.small_cnn import SmallCNN
from oralcls.utils.seed import seed_everything

AUGMENT = {"live": train_transform, "v1": v1_transform}


@dataclass(frozen=True)
class Result:
    """What one trained model leaves behind."""

    job: Job
    predictions: pd.DataFrame
    losses: list[float]  # one per step
    images_per_second: float
    seconds: float  # the whole job, with loading and scoring
    changed: pd.DataFrame | None = None  # like `predictions`, with the name of the change as run
    extra: pd.DataFrame | None = None  # for the held-out photos of the other collection


# --- one model --------------------------------------------------------------------------------


def learning_rate(step: int, steps: int, warmup: float) -> float:
    """Share of the highest learning rate: a short climb, then a cosine that falls to zero."""
    climb = max(1, round(warmup * steps))
    if step < climb:
        return (step + 1) / climb
    return 0.5 * (1 + math.cos(math.pi * (step - climb) / max(1, steps - climb)))


def run_options(job: Job, config: dict) -> dict:
    """The `train` settings of the config, with those that the run sets for itself on top."""
    return {**config["train"], **config["runs"][job.run]}


def make_model(options: dict, config: dict) -> torch.nn.Module:
    """The pretrained network that the run names, or else the small CNN."""
    if "network" not in options:
        return SmallCNN(**config["model"])
    return PretrainedClassifier(
        options["network"],
        options["image_size"],
        dropout=options["dropout"],
        drop_path=options["drop_path"],
        pretrained=options.get("pretrained", True),
    )


def weight_groups(model: torch.nn.Module, options: dict) -> list[dict]:
    """The weights of a model with their highest learning rates."""
    if isinstance(model, PretrainedClassifier):
        return learning_rate_groups(
            model, options["lr"], options["head_lr"], options["first_layer"]
        )
    return [{"params": list(model.parameters()), "lr": options["lr"]}]


def loss_with_not_cancer(
    scores: torch.Tensor, labels: torch.Tensor, label_smoothing: float = 0.0
) -> torch.Tensor:
    """Cross-entropy that also understands the label `NOT_CANCER`.

    For such a photo, every class without cancer is right: only what they get together counts. For
    the other labels this is the usual cross-entropy.
    """
    # Which classes (columns) are right for every label (rows).
    right = torch.eye(len(LABEL_TO_INDEX), NUM_CLASSES, dtype=torch.bool, device=scores.device)
    right[LABEL_TO_INDEX[NOT_CANCER]] = True
    right[LABEL_TO_INDEX[NOT_CANCER], list(MALIGNANT_INDICES)] = False
    logs = scores.float().log_softmax(dim=1)
    together = logs.masked_fill(~right[labels], -torch.inf).logsumexp(dim=1)
    return -((1 - label_smoothing) * together + label_smoothing * logs.mean(dim=1)).mean()


def fit(
    model: torch.nn.Module, loader: DataLoader, options: dict, device: torch.device
) -> tuple[list[float], float]:
    """Train on all the loader gives. Returns the loss of every step, and images per second."""
    optimizer = torch.optim.AdamW(
        weight_groups(model, options), weight_decay=options["weight_decay"]
    )
    smoothing = options.get("label_smoothing", 0.0)
    loss_of = loss_with_not_cancer if options.get("extra") else torch.nn.functional.cross_entropy
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(learning_rate, steps=len(loader), warmup=options["warmup"])
    )
    half_precision = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=half_precision)
    losses, clock = [], []
    model.train()
    for images, labels in loader:
        images, labels = to_input(images, device), labels.to(device, non_blocking=True)
        with torch.autocast(device.type, torch.float16, enabled=half_precision):
            loss = loss_of(model(images), labels, label_smoothing=smoothing)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.detach())
        clock.append(time.perf_counter())
    # The first steps also start the loading processes, so they don't count for the speed.
    start = len(clock) // 5
    seconds = max(clock[-1] - clock[start], 1e-9)
    speed = (len(clock) - 1 - start) * loader.batch_size / seconds
    return torch.stack(losses).tolist(), speed


@torch.inference_mode()
def predict(
    model: torch.nn.Module, loader: DataLoader, device: torch.device, mirror: bool = False
) -> np.ndarray:
    """Class probabilities, one row per photo. `mirror` averages with those of its mirror image."""
    model.eval()
    chances = []
    for images, _ in loader:
        images = to_input(images, device)
        views = [images, images.flip(3)] if mirror else [images]
        chances.append(torch.stack([model(x).softmax(dim=1) for x in views]).mean(dim=0).cpu())
    return torch.cat(chances).numpy()


def train_model(
    files: pd.DataFrame, options: dict, config: dict, seed: int, device: str
) -> tuple[torch.nn.Module, list[float], float]:
    """Train one model on these files. Returns it, its losses and the images per second."""
    seed_everything(seed, deterministic=True)
    augment = AUGMENT[options["augment"]](options["image_size"], normalize=False)
    loader = training_loader(
        PhotoDataset(config["data"]["root"], files, augment),
        files,
        n_images=options["images"],
        balanced=options.get("balanced", False),
        seed=seed,
        batch_size=options["batch_size"],
        num_workers=options["workers"],
    )
    model = make_model(options, config).to(device, memory_format=torch.channels_last)
    losses, speed = fit(model, loader, options, torch.device(device))
    return model, losses, speed


def train_job(job: Job, config: dict, device: str) -> Result:
    """Train one model and score it once."""
    start = time.perf_counter()
    options = run_options(job, config)
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    train_files, scored_files = job_files(job, config, splits)
    if options.get("extra"):
        learned, held_out = extra_files(job, load_extra(config))
        train_files = add_extra(train_files, learned)
    seed = config["seed"] + 100 * job.repeat + job.fold
    model, losses, speed = train_model(train_files, options, config, seed, device)

    prepare = eval_transform(options["image_size"], normalize=False)

    def score(dataset: PhotoDataset, about: pd.DataFrame, run: str) -> pd.DataFrame:
        """One row per photo: the job, the columns of `about` and the probabilities."""
        loader = scoring_loader(dataset, batch_size=options["batch_size"])
        chances = predict(model, loader, torch.device(device), options.get("mirror", False))
        table = about.reset_index(drop=True)
        table[list(PROBABILITY_COLUMNS)] = chances
        for name, value in (("fold", job.fold), ("repeat", job.repeat), ("run", run)):
            table.insert(0, name, value)
        return table

    photos = PhotoDataset(config["data"]["root"], scored_files, prepare)
    about = scored_files[["path", "label"]]
    predictions, changed, extra = score(photos, about, job.run), None, None
    if options.get("changes"):
        tables = []
        for name, change in CHANGES.items():
            worse = copy.copy(photos)
            worse.images = [change(image) for image in photos.images]
            tables.append(score(worse, about, name))
        changed = pd.concat(tables)
    if options.get("extra"):
        copies = held_out.assign(path=held_out["scoring_path"])
        photos = PhotoDataset(config["extra"]["folder"], copies, prepare)
        extra = score(photos, held_out[["file", "kind"]], job.run)
    return Result(job, predictions, losses, speed, time.perf_counter() - start, changed, extra)


# --- all models -------------------------------------------------------------------------------

_device = "cpu"  # of this process, set by `_claim_device`


def _claim_device(free_devices) -> None:
    """Runs once in every training process: take one device and keep it."""
    global _device
    _device = free_devices.get()
    if _device.startswith("cuda"):
        torch.cuda.set_device(_device)


def _train_on_claimed_device(job: Job, config: dict) -> Result:
    return train_job(job, config, _device)


def train_all(jobs: Sequence[Job], config: dict, devices: Sequence[str]) -> Iterator[Result]:
    """Train one model at a time on every device. Results come in the order they finish."""
    if len(devices) == 1:
        for job in jobs:
            yield train_job(job, config, devices[0])
        return
    context = multiprocessing.get_context("spawn")
    free_devices = context.Queue()
    for device in devices:
        free_devices.put(device)
    with ProcessPoolExecutor(len(devices), context, _claim_device, (free_devices,)) as pool:
        waiting = [pool.submit(_train_on_claimed_device, job, config) for job in jobs]
        try:
            for done in as_completed(waiting):
                yield done.result()
        finally:  # after an error, don't start the models that are left
            for job in waiting:
                job.cancel()


def check_result(result: Result, must_learn: bool) -> None:
    """Raise an error if a short training did not behave."""
    losses = np.array(result.losses)
    chances = result.predictions[list(PROBABILITY_COLUMNS)].to_numpy()
    if not (np.isfinite(losses).all() and np.isfinite(chances).all()):
        raise RuntimeError(f"{result.job}: the loss or the predictions are not numbers")
    tenth = math.ceil(len(losses) / 10)
    first, last = losses[:tenth].mean(), losses[-tenth:].mean()
    if must_learn and last >= first:
        raise RuntimeError(f"{result.job}: the loss did not go down ({first:.2f} to {last:.2f})")


def trial(jobs: Sequence[Job], config: dict, devices: Sequence[str]) -> float:
    """Train one very short model of every run and check it. Returns the hours for all jobs."""
    first = {job.run: job for job in reversed(jobs)}
    images = config["train"]["trial_images"]
    short = {**config, "runs": {k: {**run, "images": images} for k, run in config["runs"].items()}}
    hours = 0.0
    for result in train_all(list(first.values()), short, devices):
        run = result.job.run
        check_result(result, must_learn=not config["runs"][run].get("shuffle_labels"))
        around = max(0.0, result.seconds - images / result.images_per_second)
        planned = run_options(result.job, config)["images"]
        full = around + planned / result.images_per_second
        models = sum(job.run == run for job in jobs)
        hours += models * full / len(devices) / 3600
        print(
            f"  {run}: OK, {result.images_per_second:.0f} images a second, "
            f"{models} models of {full / 60:.1f} minutes",
            flush=True,
        )
    return hours


def save(results: Sequence[Result], order: Sequence[Job], out: Path) -> None:
    """Write the predictions and the loss curves of the models that are ready."""
    ready = sorted(results, key=lambda r: order.index(r.job))
    predictions = pd.concat([r.predictions for r in ready])
    predictions.to_csv(
        out / "predictions.csv", index=False, float_format="%.5f", lineterminator="\n"
    )
    if tables := [r.changed for r in ready if r.changed is not None]:
        (out / "changed").mkdir(exist_ok=True)
        changed = pd.concat(tables)
        for kind, part in changed.groupby(changed["run"].str.split("_").str[0]):
            part.to_csv(
                out / "changed" / f"{kind}.csv",
                index=False,
                float_format="%.4f",
                lineterminator="\n",
            )
    if tables := [r.extra for r in ready if r.extra is not None]:
        pd.concat(tables).to_csv(
            out / "extra.csv", index=False, float_format="%.5f", lineterminator="\n"
        )
    curves = [
        {"run": r.job.run, "repeat": r.job.repeat, "fold": r.job.fold, "part": i + 1, "loss": part}
        for r in ready
        for i, part in enumerate(np.mean(p) for p in np.array_split(r.losses, 20))
    ]
    pd.DataFrame(curves).to_csv(
        out / "loss.csv", index=False, float_format="%.4f", lineterminator="\n"
    )


def download_networks(jobs: Sequence[Job], config: dict) -> None:
    """Get the pretrained networks once, so that the training processes find them on the disk."""
    options = [run_options(job, config) for job in jobs]
    wanted = {
        (o["network"], o["image_size"])
        for o in options
        if "network" in o and o.get("pretrained", True)
    }
    for network, image_size in sorted(wanted):
        load_body(network, image_size)
        print(f"{network} is ready", flush=True)


def describe(config: dict, devices: Sequence[str]) -> dict:
    """What is needed to repeat the training: code version, libraries, hardware and settings."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {
        "commit": commit.stdout.strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": version("timm"),
        "devices": [torch.cuda.get_device_name(d) if d != "cpu" else "cpu" for d in devices],
        "config": config,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train every model of a config.")
    parser.add_argument("--config", default="configs/train/baseline.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--run", action="append", help="only this run; can be used several times")
    parser.add_argument("--device", action="append", help="default: every GPU, or the CPU")
    parser.add_argument("--trial", action="store_true", help="only check and estimate the time")
    parser.add_argument("--max-hours", type=float, default=math.inf, help="limit for --trial")
    parser.add_argument("overrides", nargs="*", help="settings to change, e.g. train.images=1000")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    config["data"]["root"] = args.data_root or config["data"]["root"]
    jobs = list_jobs(config, args.run)
    gpus = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    devices = args.device or gpus or ["cpu"]
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    check_files(config["data"]["root"], splits)
    print(f"All {len(splits)} photos are the ones that the folds were made for.")
    download_networks(jobs, config)
    print(f"{len(jobs)} models on {', '.join(devices)}", flush=True)

    if args.trial:
        hours = trial(jobs, config, devices)
        print(f"The full training will take about {hours:.1f} hours.")
        if hours > args.max_hours:
            print(f"TRIAL FAILED: that is more than the {args.max_hours:g} hours allowed.")
            return 1
        print("TRIAL OK")
        return 0

    out = Path(config["output_dir"]) / config["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    start, results = time.perf_counter(), []
    for result in train_all(jobs, config, devices):
        results.append(result)
        save(results, jobs, out)
        job, minutes = result.job, (time.perf_counter() - start) / 60
        print(
            f"[{len(results)}/{len(jobs)}] {job.run}, repeat {job.repeat}, fold {job.fold}: "
            f"loss {np.mean(result.losses[-100:]):.2f}, {minutes:.0f} minutes so far",
            flush=True,
        )
    info = describe(config, devices) | {"minutes": round((time.perf_counter() - start) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
