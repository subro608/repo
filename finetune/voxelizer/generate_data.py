"""
Generate synthetic data for the 3‑D Bayesian Localization problem.

The pickled output contains:
    z  — latent vectors    (N, D)
    V  — voxel probs       (N, G³)   flattened
    y  — true coordinates  (N, 3)    in [0, 1]³

Usage:
    python generate_data.py                 # default: 50 samples, grid=8
    python generate_data.py --num 1000 --grid 32
"""

import argparse
import numpy as np
import pickle


def generate_synthetic_data(num_samples=50, latent_dim=64, voxel_grid_size=8):
    """
    Generate a small synthetic dataset for quick pipeline verification.

    Parameters
    ----------
    num_samples    : int  — number of samples
    latent_dim     : int  — dimensionality of z
    voxel_grid_size: int  — edge length of the voxel cube (V will be G³)
    """
    np.random.seed(42)

    # Latent prior
    z = np.random.randn(num_samples, latent_dim).astype(np.float32)

    # True 3‑D coordinates in [0, 1]
    y = np.random.rand(num_samples, 3).astype(np.float32)

    # Dummy voxel spatial likelihood (normalised random)
    voxel_dim = voxel_grid_size ** 3
    V = np.random.rand(num_samples, voxel_dim).astype(np.float32)
    V = V / V.sum(axis=1, keepdims=True)

    data = {"z": z, "V": V, "y": y}

    print("Generated shapes:")
    for k, v in data.items():
        print(f"  {k}: {v.shape}")

    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic data")
    parser.add_argument("--num", type=int, default=50,
                        help="Number of samples (default 50)")
    parser.add_argument("--latent_dim", type=int, default=64,
                        help="Latent vector dimension (default 64)")
    parser.add_argument("--grid", type=int, default=8,
                        help="Voxel grid edge size (default 8 → V dim = 512)")
    parser.add_argument("--output", type=str, default="synthetic_data.pkl",
                        help="Output pickle file path")
    args = parser.parse_args()

    print(f"Generating {args.num} samples  (latent_dim={args.latent_dim}, "
          f"grid={args.grid}, voxel_dim={args.grid**3}) ...")
    data = generate_synthetic_data(
        num_samples=args.num,
        latent_dim=args.latent_dim,
        voxel_grid_size=args.grid,
    )

    with open(args.output, "wb") as f:
        pickle.dump(data, f)

    print(f"Saved → {args.output}")
