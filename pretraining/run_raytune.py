#!/usr/bin/env python3
"""
Ray Tune launcher for multi-backbone SSL HP search.

Usage:
    python run_raytune.py --backbone wavlm --config ../configs/wavlm.yaml
    python run_raytune.py --backbone patchtst --config ../configs/patchtst.yaml
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from ray.tune.search.hebo import HEBOSearch
from ray.air.integrations.wandb import WandbLoggerCallback

from pretraining.train_ssl_benchmarks import ssl_trial_trainable


class SafeWandbLoggerCallback(WandbLoggerCallback):
    """Wrapper that handles multinode race conditions gracefully.

    In multinode Ray clusters, trials on worker nodes may not properly register
    with the WandB callback on the head node, causing KeyError when logging
    trial completion/error. This wrapper catches those errors.
    """

    def log_trial_end(self, trial, failed: bool = False):
        try:
            super().log_trial_end(trial, failed=failed)
        except KeyError as e:
            print(f"[SafeWandbLoggerCallback] Ignoring KeyError for trial {trial}: {e}")
        except Exception as e:
            print(f"[SafeWandbLoggerCallback] Error logging trial end: {e}")


def build_search_space(config: dict) -> dict:
    """Convert YAML search space spec to Ray Tune distributions."""
    search_space = config.get("search_space", {})
    ray_space = {}

    for param_name, spec in search_space.items():
        dist_type = spec["type"]
        if dist_type == "loguniform":
            ray_space[param_name] = tune.loguniform(spec["low"], spec["high"])
        elif dist_type == "uniform":
            ray_space[param_name] = tune.uniform(spec["low"], spec["high"])
        elif dist_type == "choice":
            ray_space[param_name] = tune.choice(spec["values"])
        elif dist_type == "randint":
            ray_space[param_name] = tune.randint(spec["low"], spec["high"])
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

    return ray_space


def main():
    parser = argparse.ArgumentParser(description="Ray Tune HP search for backbone benchmark")
    parser.add_argument("--backbone", required=True,
                        choices=["wav2vec2", "wavlm", "wavlm_native", "data2vec", "data2vec_native", "patchtst", "moment", "ttm", "whisper", "whisper_distill", "whisper_distpred"])
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--base_config", type=str, default=str(PROJECT_ROOT / "configs" / "base.yaml"))
    parser.add_argument("--num_samples", type=int, default=None, help="Override num trials")
    parser.add_argument("--compact_data_path", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--search_alg", type=str, default="optuna",
                        choices=["optuna", "hebo"],
                        help="Search algorithm: optuna (TPE) or hebo (GP-based)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume previous Ray Tune run from storage_path (AUTO mode)")
    args = parser.parse_args()

    # Load configs
    with open(args.base_config) as f:
        base_config = yaml.safe_load(f)
    with open(args.config) as f:
        backbone_config = yaml.safe_load(f)

    # Merge: backbone overrides base
    merged = {**base_config, **backbone_config}

    # CLI overrides
    merged["backbone"] = args.backbone
    if args.compact_data_path:
        merged["compact_data_path"] = args.compact_data_path
    if args.num_samples:
        merged["tune_num_samples"] = args.num_samples

    # Build Ray Tune search space
    ray_search_space = build_search_space(merged)

    # Fixed params (passed to every trial)
    fixed_params = {k: v for k, v in merged.items() if k != "search_space"}
    trial_config = {**fixed_params, **ray_search_space}

    # Ray Tune setup
    num_samples = int(merged.get("tune_num_samples", 200))
    gpus_per_trial = float(merged.get("tune_gpus_per_trial", 1))
    cpus_per_trial = int(merged.get("tune_cpus_per_trial", 8))

    # Metric config — defaults to loss_per_mask/min for backwards compat
    tune_metric = str(merged.get("tune_metric", "loss_per_mask"))
    tune_metric_mode = str(merged.get("tune_metric_mode", "min"))

    results_dir = args.results_dir or os.environ.get(
        "RAY_RESULTS_DIR",
        os.path.join(
            os.environ.get("RESULTS_DIR",
                           os.path.expanduser("~/ray_results")),
            "benchmarks",
        ),
    )

    ssl_epochs = int(merged.get("ssl_epochs", 10))
    scheduler = ASHAScheduler(
        metric=tune_metric,
        mode=tune_metric_mode,
        max_t=ssl_epochs,
        grace_period=3,
        reduction_factor=3,
    )

    if args.search_alg == "hebo":
        search_alg = HEBOSearch(metric=tune_metric, mode=tune_metric_mode)
        print(f"Search algorithm: HEBO (heteroscedastic GP + Sobol seeding)")
    else:
        search_alg = OptunaSearch(metric=tune_metric, mode=tune_metric_mode)
        print(f"Search algorithm: Optuna (TPE)")

    # WandB configuration
    wandb_project = os.environ.get("WANDB_PROJECT", merged.get("wandb_project", os.path.expandvars("${WANDB_PROJECT}")))
    wandb_entity = os.environ.get("WANDB_ENTITY", merged.get("wandb_entity", "${WANDB_ENTITY}"))
    wandb_api_key = os.environ.get("WANDB_API_KEY", "")
    run_name = f"benchmark_{args.backbone}_{args.search_alg}"

    # Init Ray — use RAY_TMPDIR for temp dir (avoids /tmp disk full on compute nodes)
    ray_temp_dir = os.environ.get("RAY_TMPDIR", "/tmp/ray")
    os.makedirs(ray_temp_dir, exist_ok=True)
    ray.init(ignore_reinit_error=True, _temp_dir=ray_temp_dir)

    print(f"\n{'='*60}")
    print(f"  Benchmark — HP Tuning")
    print(f"  Backbone: {args.backbone}")
    print(f"  Metric: {tune_metric} ({tune_metric_mode})")
    print(f"  Trials: {num_samples}")
    print(f"  GPUs/trial: {gpus_per_trial}")
    print(f"  SSL epochs: {ssl_epochs}")
    print(f"  Results: {results_dir}")
    print(f"  WandB: {wandb_entity}/{wandb_project}")
    print(f"{'='*60}\n")

    # Build callbacks
    callbacks = []
    if wandb_api_key:
        callbacks.append(SafeWandbLoggerCallback(
            project=wandb_project,
            entity=wandb_entity,
            api_key=wandb_api_key,
            group=run_name,
            log_config=True,
            save_checkpoints=False,
        ))
        print(f"WandB logging enabled: {wandb_entity}/{wandb_project} (group={run_name})")
    else:
        print("WandB logging disabled (no WANDB_API_KEY set)")

    analysis = tune.run(
        ssl_trial_trainable,
        config=trial_config,
        num_samples=num_samples,
        resources_per_trial={"gpu": gpus_per_trial, "cpu": cpus_per_trial},
        scheduler=scheduler,
        search_alg=search_alg,
        storage_path=results_dir,
        name=run_name,
        resume="AUTO" if args.resume else False,
        verbose=1,
        fail_fast=False,
        callbacks=callbacks,
    )

    # Print best result
    best_trial = analysis.get_best_trial(tune_metric, tune_metric_mode, "last")
    if best_trial:
        best = best_trial.last_result
        best_config = best_trial.config
        print(f"\n{'='*60}")
        print(f"  Best trial for {args.backbone}:")
        print(f"  {tune_metric} = {best.get(tune_metric, 'N/A')}")
        print(f"  val_loss = {best.get('val_loss', 'N/A')}")
        print(f"  loss_per_mask = {best.get('loss_per_mask', 'N/A')}")
        print(f"  Config: {best_config}")
        print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print(f"  No successful trials for {args.backbone}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
