"""
Voxelizer Pipeline — Hyperparameter Tuning + Training.

Phase 1 (Tuning):
    If ``custom_dir/best_params.json`` does not exist, run Ray Tune to
    search across all 5 model architectures and their hyperparameters.

Phase 2 (Training):
    Load the best config and train the winning model, then save weights.
"""

import os
import json
import pickle
import torch
from ray import tune
from ray.tune.schedulers import ASHAScheduler

from models import MODEL_DICT

os.environ["RAY_DEDUP_LOGS"] = "0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "synthetic_data.pkl")


# ======================================================================
# Helpers
# ======================================================================

def load_data(path=DATA_PATH):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def get_model(config):
    model_cls = MODEL_DICT[config["model_type"]]
    return model_cls(config)


def train_one_epoch(model, optimizer, data):
    """
    Run a single training step using the model's own loss function.
    Handles the full dataset as one batch (fine for small / synthetic data).
    """
    model.train()
    optimizer.zero_grad()

    z = torch.tensor(data["z"])
    V = torch.tensor(data["V"])
    y = torch.tensor(data["y"])

    loss = model.compute_loss(z, V, y)
    loss.backward()
    optimizer.step()
    return loss.item()


# ======================================================================
# Ray Tune trainable
# ======================================================================

def trainable_function(config):
    data = load_data()

    config["latent_dim"] = data["z"].shape[1]
    config["voxel_dim"] = data["V"].shape[1]

    model = get_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    for epoch in range(config.get("tune_epochs", 10)):
        loss = train_one_epoch(model, optimizer, data)
        tune.report({"loss": loss})


# ======================================================================
# Phase 1 — Tuning
# ======================================================================

def run_tuning(params_path):
    print("=" * 60)
    print("Phase 1: Hyperparameter Tuning (Ray Tune)")
    print("=" * 60)

    search_space = {
        # shared
        "lr": tune.loguniform(1e-4, 1e-2),
        "model_type": tune.choice(["nsf", "diffusion", "hybrid", "ebm", "regression"]),
        # NSF‑specific
        "num_flow_layers": tune.choice([4, 6, 8]),
        "num_bins": tune.choice([4, 8, 16]),
        # Diffusion‑specific
        "T": tune.choice([50, 100]),
        "num_blocks": tune.choice([3, 4]),
        # Hybrid‑specific
        "n_components": tune.choice([3, 5, 8]),
        # EBM‑specific
        "langevin_steps": tune.choice([30, 60]),
        "langevin_lr": tune.loguniform(1e-3, 1e-1),
        # General
        "hidden_dim": tune.choice([128, 256]),
        "context_dim": tune.choice([64, 128]),
        "tune_epochs": 5,
    }

    scheduler = ASHAScheduler(
        metric="loss", mode="min", max_t=5, grace_period=1,
    )

    tuner = tune.Tuner(
        tune.with_resources(trainable_function, resources={"cpu": 1}),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=10,
        ),
    )
    results = tuner.fit()
    best_result = results.get_best_result("loss", "min")
    best_config = best_result.config

    # Remove non‑serialisable / internal keys
    best_config.pop("tune_epochs", None)

    print("\nBest hyperparameters found:")
    print(json.dumps(best_config, indent=2))

    os.makedirs(os.path.dirname(params_path), exist_ok=True)
    with open(params_path, "w") as f:
        json.dump(best_config, f, indent=2)

    print(f"Saved best parameters to {params_path}\n")


# ======================================================================
# Phase 2 — Training
# ======================================================================

def run_trainer(params_path, train_epochs=1):
    print("=" * 60)
    print("Phase 2: Final Training")
    print("=" * 60)

    with open(params_path, "r") as f:
        best_config = json.load(f)

    print(f"Model type : {best_config['model_type']}")
    print(f"Config     : {json.dumps(best_config, indent=2)}")

    data = load_data()
    best_config["latent_dim"] = data["z"].shape[1]
    best_config["voxel_dim"] = data["V"].shape[1]

    model = get_model(best_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=best_config["lr"])

    print(f"\nTraining for {train_epochs} epoch(s) ...")
    for epoch in range(train_epochs):
        loss = train_one_epoch(model, optimizer, data)
        print(f"  Epoch {epoch}: loss = {loss:.6f}")

    out_path = os.path.join(BASE_DIR, "final_model_weights.pth")
    torch.save(model.state_dict(), out_path)
    print(f"\nSaved model weights → {out_path}")

    # Quick sanity: draw samples
    model.eval()
    z = torch.tensor(data["z"][:2])
    V = torch.tensor(data["V"][:2])
    with torch.no_grad():
        samples = model.sample(z, V, n_samples=5)
    print(f"Sample shape: {samples.shape}  (expected [2, 5, 3])")
    print(f"Sample range: [{samples.min().item():.4f}, {samples.max().item():.4f}]")


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    CUSTOM_DIR = os.path.join(BASE_DIR, "custom_dir")
    BEST_PARAMS_FILE = os.path.join(CUSTOM_DIR, "best_params.json")

    if not os.path.exists(BEST_PARAMS_FILE):
        run_tuning(BEST_PARAMS_FILE)

    if os.path.exists(BEST_PARAMS_FILE):
        run_trainer(BEST_PARAMS_FILE, train_epochs=1)
