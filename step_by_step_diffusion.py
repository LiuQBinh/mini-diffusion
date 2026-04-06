#!/usr/bin/env python3
"""
Educational step-by-step forward and reverse diffusion (NumPy + Matplotlib).

Default clean image x_0 is one MNIST digit (--source mnist); use --source synthetic for a
procedural RGB image.

Forward (Markov):  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(beta_t) * eps_t
Reverse (oracle):  sample x_{t-1} ~ q(x_{t-1} | x_t, x_0), the true posterior when x_0 is known.
                   The chain walks back toward x_0 (stochastic; mean matches the posterior).

In trained DDPM, x_0 is unknown at sampling time; a network epsilon_theta(x_t, t) replaces
this oracle. This script only demonstrates the closed-form Gaussian steps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    """Linear beta schedule beta_1..beta_T (DDPM-style)."""
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)


def load_mnist_x0(mnist_root: Path, index: int, size: int) -> np.ndarray:
    """One MNIST digit, resized to (size, size), values in [-1, 1], shape (H, W, 3)."""
    from torchvision import datasets, transforms

    ds = datasets.MNIST(
        root=str(mnist_root),
        train=True,
        download=True,
        transform=transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
            ]
        ),
    )
    idx = index % len(ds)
    x, label = ds[idx]
    arr = x.numpy().squeeze(0)
    arr = arr * 2.0 - 1.0
    img = np.stack([arr, arr, arr], axis=-1)
    print(f"MNIST: index={idx} label={label} data_root={mnist_root.resolve()}")
    return img.astype(np.float64)


def make_demo_image(size: int, seed: int) -> np.ndarray:
    """Procedural smooth RGB image with values in [-1, 1]."""
    rng = np.random.default_rng(seed)
    r = np.linspace(-1, 1, size)
    gx, gy = np.meshgrid(r, r)
    layer_r = np.sin(rng.uniform(0.5, 2.0) * np.pi * gx + rng.uniform(0, 2 * np.pi))
    layer_g = np.cos(rng.uniform(0.5, 2.0) * np.pi * gy + rng.uniform(0, 2 * np.pi))
    layer_b = np.sin(np.pi * (gx + gy) * rng.uniform(0.4, 1.2))
    img = np.stack([layer_r, layer_g, layer_b], axis=-1)
    n_blobs = int(rng.integers(2, 5))
    for _ in range(n_blobs):
        cx, cy = float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))
        sigma = float(rng.uniform(0.15, 0.4))
        w = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sigma**2))
        img = img + w[..., np.newaxis] * rng.uniform(-1.0, 1.0, size=3)
    mx = np.abs(img).max()
    if mx > 1e-8:
        img = img / mx
    return np.clip(img, -1.0, 1.0)


def to_display(x: np.ndarray) -> np.ndarray:
    """Map from [-1, 1] to [0, 1] for imshow."""
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


def forward_markov_chain(
    x0: np.ndarray,
    betas: np.ndarray,
    alphas: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Single Markov trajectory: x_0 -> x_1 -> ... -> x_T (T+1 states)."""
    xs = [x0.copy()]
    x = x0.astype(np.float64)
    for t in range(len(betas)):
        eps = rng.standard_normal(x.shape)
        x = np.sqrt(alphas[t]) * x + np.sqrt(betas[t]) * eps
        xs.append(x.copy())
    return xs


def posterior_coefs(
    betas: np.ndarray,
    alphas: np.ndarray,
    alphas_cumprod: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients for DDPM posterior q(x_{t-1} | x_t, x_0); indexing matches common PyTorch code."""
    ab = alphas_cumprod
    ab_prev = np.concatenate((np.ones(1, dtype=np.float64), ab[:-1]))
    denom = 1.0 - ab
    coef_x0 = betas * np.sqrt(ab_prev) / denom
    coef_xt = (1.0 - ab_prev) * np.sqrt(alphas) / denom
    var = betas * (1.0 - ab_prev) / np.maximum(denom, 1e-20)
    return coef_x0, coef_xt, var


def reverse_oracle_chain(
    x0: np.ndarray,
    x_noisy: np.ndarray,
    betas: np.ndarray,
    alphas: np.ndarray,
    alphas_cumprod: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """
    Start from the final noisy state of the forward chain and sample backward
    from q(x_{t-1} | x_t, x_0). Requires ground-truth x_0 (oracle).
    """
    t_max = len(betas) - 1
    coef_x0, coef_xt, post_var = posterior_coefs(betas, alphas, alphas_cumprod)
    xs = [x_noisy.copy()]
    x = x_noisy.astype(np.float64)
    for t in range(t_max, -1, -1):
        mean = coef_x0[t] * x0 + coef_xt[t] * x
        if t > 0:
            x = mean + np.sqrt(post_var[t]) * rng.standard_normal(x.shape)
        else:
            x = mean
        xs.append(x.copy())
    return xs


def run(
    out_dir: Path,
    size: int,
    timesteps: int,
    seed: int,
    source: str,
    mnist_root: Path,
    mnist_index: int,
    closed_form_panels: int,
    closed_form_t_min: int,
    closed_form_t_max: int,
) -> None:
    rng = np.random.default_rng(seed)
    if source == "mnist":
        x0 = load_mnist_x0(mnist_root, mnist_index, size)
    else:
        x0 = make_demo_image(size, seed=seed)

    betas = linear_beta_schedule(timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)

    # --- Forward: one Markov trajectory; subsample indices for the grid ---
    fwd = forward_markov_chain(x0, betas, alphas, rng)
    n_states = len(fwd)
    max_panels = 12
    idxs = np.unique(np.linspace(0, n_states - 1, num=min(max_panels, n_states), dtype=int))

    # --- Reverse oracle: start from the same final noisy state as the forward chain ---
    x_T = fwd[-1]
    rev = reverse_oracle_chain(x0, x_T, betas, alphas, alphas_cumprod, rng)
    err = float(np.mean((rev[-1] - x0) ** 2))
    print(f"Oracle reverse MSE vs x_0 (final state): {err:.6f}")

    # --- Figure 1: forward grid (top) and reverse oracle grid (bottom) ---
    fig, axes = plt.subplots(2, len(idxs), figsize=(2.2 * len(idxs), 5.2), squeeze=False)

    for col, j in enumerate(idxs):
        axes[0, col].imshow(to_display(fwd[j]))
        axes[0, col].set_title(f"forward t={j}", fontsize=9)
        axes[0, col].axis("off")

    # Subsample reverse chain indices to match the number of columns
    rev_len = len(rev)
    rev_idxs = np.unique(np.linspace(0, rev_len - 1, num=len(idxs), dtype=int))
    for col in range(len(idxs)):
        j = rev_idxs[col] if col < len(rev_idxs) else rev_len - 1
        axes[1, col].imshow(to_display(rev[j]))
        axes[1, col].set_title(f"reverse (oracle) step {j}", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle(
        "Top: forward Markov chain (noise added each step). "
        "Bottom: reverse via q(x_{t-1}|x_t, x_0) with known x_0 (oracle; not a neural net).",
        fontsize=10,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "forward_and_reverse_steps.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")

    # --- Figure 2: closed-form q(x_t|x_0) with one fixed epsilon; t in [t_min, t_max] ---
    eps_fixed = rng.standard_normal(x0.shape)
    t_hi = timesteps - 1
    tmin = max(0, min(closed_form_t_min, t_hi))
    tmax = t_hi if closed_form_t_max < 0 else max(0, min(closed_form_t_max, t_hi))
    if tmin > tmax:
        raise SystemExit(
            f"Invalid closed-form t range: t_min={tmin} t_max={tmax} (timesteps={timesteps})"
        )
    n_p = max(2, closed_form_panels)
    t_show = np.unique(np.linspace(tmin, tmax, num=n_p, dtype=int))
    fig2, ax2 = plt.subplots(1, len(t_show), figsize=(2.0 * len(t_show), 2.8), squeeze=False)
    ax2 = ax2.ravel()
    for i, t in enumerate(t_show):
        ab = alphas_cumprod[t]
        xt = np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * eps_fixed
        ax2[i].imshow(to_display(xt))
        ax2[i].set_title(rf"$t={t}$" + "\n" + rf"$\bar{{\alpha}}={ab:.3f}$", fontsize=8)
        ax2[i].axis("off")
    fig2.suptitle(
        r"Closed form $q(x_t|x_0)$ with one fixed $\epsilon$: "
        r"$x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\epsilon$",
        fontsize=10,
    )
    fig2.tight_layout()
    p2 = out_dir / "closed_form_forward.png"
    fig2.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Wrote {p2}")


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize forward and reverse diffusion step by step.")
    p.add_argument("--out", type=str, default="./out", help="Output directory for PNGs.")
    p.add_argument("--size", type=int, default=48, help="Square image side length.")
    p.add_argument(
        "--timesteps",
        type=int,
        default=200,
        help="Number of forward noise steps T (larger T => larger t indices, more noise at last step).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--closed-form-panels",
        type=int,
        default=8,
        help="How many panels in closed_form_forward.png.",
    )
    p.add_argument(
        "--closed-form-t-min",
        type=int,
        default=0,
        help="Smallest t index shown in closed-form figure (0 = least noise).",
    )
    p.add_argument(
        "--closed-form-t-max",
        type=int,
        default=-1,
        help="Largest t index shown (-1 means T-1, i.e. include the noisiest step).",
    )
    p.add_argument(
        "--source",
        type=str,
        choices=("mnist", "synthetic"),
        default="mnist",
        help="Default: mnist (one digit, train split). Use synthetic for procedural RGB only.",
    )
    p.add_argument(
        "--mnist-root",
        type=str,
        default="./data/mnist",
        help="Where MNIST is stored or downloaded (default source).",
    )
    p.add_argument(
        "--mnist-index",
        type=int,
        default=0,
        help="Which training image to use (0 .. 59999).",
    )
    args = p.parse_args()
    run(
        Path(args.out),
        size=args.size,
        timesteps=args.timesteps,
        seed=args.seed,
        source=args.source,
        mnist_root=Path(args.mnist_root),
        mnist_index=args.mnist_index,
        closed_form_panels=args.closed_form_panels,
        closed_form_t_min=args.closed_form_t_min,
        closed_form_t_max=args.closed_form_t_max,
    )


if __name__ == "__main__":
    main()
