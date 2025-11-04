# Stochastic SIR: NumPy vs THRML (with optional jax-metal backend)
# -------------------------------------------------
# Poisson-increment SIR simulated two ways:
#   (1) NumPy RNG
#   (2) THRML Gibbs sampler over unary categorical factors
#
# Optional JAX backend selection via --platform {auto,cpu,metal,gpu}.
# On Apple Silicon, install `jax-metal` and run with --platform metal.
#
# Run:
#   python sir_thrml_demo.py --n-sims 200 --steps 200 --platform auto
#
# Author: generated for demo purposes

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

# Globals for JAX/THRML context
jax = None
jnp = None
gammaln = None
Block = None
BlockGibbsSpec = None
sample_states = None
SamplingSchedule = None
CategoricalNode = None
CategoricalEBMFactor = None
CategoricalGibbsConditional = None
FactorSamplingProgram = None


def sir_numpy(
    N: int,
    S0: int,
    I0: int,
    R0: int,
    beta: float,
    gamma: float,
    dt: float,
    steps: int,
    n_sims: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy simulator for Poisson SIR increments."""
    rng = np.random.default_rng(seed)
    S = np.zeros((n_sims, steps + 1), dtype=np.int32)
    I = np.zeros((n_sims, steps + 1), dtype=np.int32)
    R = np.zeros((n_sims, steps + 1), dtype=np.int32)

    S[:, 0] = S0
    I[:, 0] = I0
    R[:, 0] = R0

    for t in range(steps):
        St = S[:, t].astype(np.int64)
        It = I[:, t].astype(np.int64)

        lam_x = beta * (St * It) / N * dt
        lam_y = gamma * It * dt

        X = rng.poisson(lam_x)
        Y = rng.poisson(lam_y)

        # Respect bounds
        X = np.minimum(X, St)
        Y = np.minimum(Y, It)

        S[:, t + 1] = St - X
        I[:, t + 1] = It + X - Y
        R[:, t + 1] = R[:, t] + Y

    return S, I, R


def plot_comparison(time, I_np, I_tm, S_np, S_tm, R_np, R_tm, out_prefix=None):
    """Generate comparison figures."""
    # 1) Single-trajectory overlay
    fig1 = plt.figure(figsize=(8, 5))
    ax = fig1.gca()
    idx = 0  # first trajectory
    ax.plot(time, S_np[idx], label="S (NumPy)", linestyle="-")
    ax.plot(time, I_np[idx], label="I (NumPy)", linestyle="-")
    ax.plot(time, R_np[idx], label="R (NumPy)", linestyle="-")
    ax.plot(time, S_tm[idx], label="S (THRML)", linestyle="--")
    ax.plot(time, I_tm[idx], label="I (THRML)", linestyle="--")
    ax.plot(time, R_tm[idx], label="R (THRML)", linestyle="--")
    ax.set_xlabel("time")
    ax.set_ylabel("population")
    ax.set_title("Single trajectory")
    ax.legend(loc="best")
    fig1.tight_layout()

    # 2) Ensemble mean and 95% interval for I(t)
    def band(x):
        return np.mean(x, axis=0), np.quantile(x, 0.025, axis=0), np.quantile(x, 0.975, axis=0)

    mean_np, lo_np, hi_np = band(I_np)
    mean_tm, lo_tm, hi_tm = band(I_tm)

    fig2 = plt.figure(figsize=(8, 5))
    ax2 = fig2.gca()
    ax2.fill_between(time, lo_np, hi_np, alpha=0.25, label="NumPy 95%")
    ax2.plot(time, mean_np, label="NumPy mean", linewidth=2)
    ax2.fill_between(time, lo_tm, hi_tm, alpha=0.25, label="THRML 95%")
    ax2.plot(time, mean_tm, label="THRML mean", linewidth=2, linestyle="--")
    ax2.set_title("Ensemble I(t) bands")
    ax2.set_xlabel("time")
    ax2.set_ylabel("infectious")
    ax2.legend(loc="best")
    fig2.tight_layout()

    # 3) Histogram of final epidemic size (R at final time)
    fig3 = plt.figure(figsize=(8, 5))
    ax3 = fig3.gca()
    ax3.hist(R_np[:, -1], bins=30, alpha=0.6, label="NumPy")
    ax3.hist(R_tm[:, -1], bins=30, alpha=0.6, label="THRML", histtype="step")
    ax3.set_title("Final size distribution")
    ax3.set_xlabel("R(T)")
    ax3.set_ylabel("count")
    ax3.legend(loc="best")
    fig3.tight_layout()

    if out_prefix:
        fig1.savefig(f"{out_prefix}_traj.png", dpi=150)
        fig2.savefig(f"{out_prefix}_bands.png", dpi=150)
        fig3.savefig(f"{out_prefix}_finalsize.png", dpi=150)

    plt.show()


# --- Moved THRML helper functions to module level ---
def _log_poisson_pmf_vec(k, lam):
    """Vectorized log Poisson PMF for integer grid k >= 0; supports lam==0. Requires jnp, gammaln."""
    global jnp, gammaln
    lam = jnp.asarray(lam)
    loglam = jnp.where(lam > 0, jnp.log(lam), -jnp.inf)
    return jnp.where(
        lam > 0,
        k * loglam - gammaln(k + 1.0) - lam,
        jnp.where(k == 0, 0.0, -jnp.inf),
    )

def _thrml_sample_poisson_truncated(lam, k_max, key):
    """
    Use THRML's categorical Gibbs sampler to draw K ~ Poisson(lam), truncated at k_max.
    Implemented as a unary categorical node with energy E(k) = -log Poisson_pmf(k; lam).
    Requires jax, jnp, Block, BlockGibbsSpec, sample_states, SamplingSchedule, CategoricalNode, CategoricalEBMFactor, CategoricalGibbsConditional, FactorSamplingProgram.
    """
    global jax, jnp, Block, BlockGibbsSpec, sample_states, SamplingSchedule, CategoricalNode, CategoricalEBMFactor, CategoricalGibbsConditional, FactorSamplingProgram
    K = int(k_max)
    if K < 0:
        raise ValueError("k_max must be nonnegative")
    categories = jnp.arange(K + 1, dtype=jnp.int32)
    logp = _log_poisson_pmf_vec(categories, lam)
    energies = (logp).astype(jnp.float32)[jnp.newaxis, :]  
    node = CategoricalNode()
    blk = Block([node])
    spec = BlockGibbsSpec([blk], [])
    unary_factor = CategoricalEBMFactor([blk], energies)
    sampler = [CategoricalGibbsConditional(K + 1)]
    prog = FactorSamplingProgram(spec, sampler, [unary_factor], [])
    # randomized init to avoid sticking at 0
    init_state = [jax.random.randint(key, (1, ), 0, K + 1, dtype=jnp.uint8)]
    schedule = SamplingSchedule(n_warmup=1, n_samples=1, steps_per_sample=1)
    out = sample_states(key, prog, schedule, init_state, [], [blk])
    from jax import device_get
    a = np.asarray(device_get(out[0])).reshape(-1)
    return int(a[0].item())

def sir_thrml(
    N: int,
    S0: int,
    I0: int,
    R0: int,
    beta: float,
    gamma: float,
    dt: float,
    steps: int,
    n_sims: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulator that delegates all random sampling to THRML via unary categorical factors. Requires JAX/THRML globals set."""
    global jax
    S = np.zeros((n_sims, steps + 1), dtype=np.int32)
    I = np.zeros((n_sims, steps + 1), dtype=np.int32)
    R = np.zeros((n_sims, steps + 1), dtype=np.int32)

    S[:, 0] = S0
    I[:, 0] = I0
    R[:, 0] = R0

    base_key = jax.random.key(seed)

    for sim in range(n_sims):
        key = jax.random.fold_in(base_key, sim)
        St = int(S0)
        It = int(I0)
        Rt = int(R0)

        for t in range(steps):
            key, kx, ky = jax.random.split(key, 3)

            lam_x = float(beta * (St * It) / N * dt)
            lam_y = float(gamma * It * dt)

            # Draw events using THRML; truncate to available susceptibles/infectious
            X = _thrml_sample_poisson_truncated(lam_x, St, kx)
            Y = _thrml_sample_poisson_truncated(lam_y, It, ky)

            # Deterministic updates
            St_next = St - X
            It_next = It + X - Y
            Rt_next = Rt + Y

            S[sim, t + 1] = St_next
            I[sim, t + 1] = It_next
            R[sim, t + 1] = Rt_next

            St, It, Rt = St_next, It_next, Rt_next

    return S, I, R



def main():
    parser = argparse.ArgumentParser(description="Stochastic SIR: NumPy vs THRML")
    parser.add_argument("--N", type=int, default=1000, help="Population size")
    parser.add_argument("--I0", type=int, default=1, help="Initial infectious")
    parser.add_argument("--R0", type=int, default=0, help="Initial recovered")
    parser.add_argument("--beta", type=float, default=3.0, help="Infection rate beta")
    parser.add_argument("--gamma", type=float, default=1.0, help="Recovery rate gamma")
    parser.add_argument("--dt", type=float, default=0.1, help="Time step")
    parser.add_argument("--steps", type=int, default=200, help="Number of time steps")
    parser.add_argument("--n-sims", type=int, default=200, help="Number of trajectories")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-prefix", type=str, default="", help="If set, save figures with this prefix")
    parser.add_argument(
        "--platform",
        type=str,
        default="cpu", # METAL is slower on my machine than CPU...
        choices=["auto", "cpu", "gpu", "METAL"],
        help="JAX platform selection. Use 'METAL' on Apple Silicon with jax-metal installed.",
    )

    args = parser.parse_args()

    # Configure JAX platform before importing jax/thrml.
    platform = args.platform
    # Normalize 'metal' (any case) to 'METAL' for JAX
    if platform.lower() == "metal":
        platform = "METAL"
    os.environ["JAX_PLATFORMS"] = platform

    # Now import jax and thrml, set globals
    global jax, jnp, gammaln, Block, BlockGibbsSpec, sample_states, SamplingSchedule, CategoricalNode, CategoricalEBMFactor, CategoricalGibbsConditional, FactorSamplingProgram
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln
    from thrml.block_management import Block
    from thrml.block_sampling import BlockGibbsSpec, sample_states, SamplingSchedule
    from thrml.pgm import CategoricalNode
    from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional
    from thrml.factor import FactorSamplingProgram

    # Assign to globals for use in moved functions
    globals().update(locals())

    # Report backend/device
    try:
        backend = jax.default_backend()
    except Exception:
        backend = "unknown"
    print(f"JAX default backend: {backend}")
    try:
        devs = [f"{d.platform}:{d.device_kind}" if hasattr(d, 'device_kind') else f"{d.platform}" for d in jax.devices()]
        print(f"JAX devices: {devs}")
    except Exception:
        pass

    S0 = args.N - args.I0 - args.R0
    if S0 < 0:
        print("Error: I0 + R0 cannot exceed N.", file=sys.stderr)
        sys.exit(1)

    time = np.arange(args.steps + 1) * args.dt

    # NumPy simulator
    S_np, I_np, R_np = sir_numpy(
        N=args.N,
        S0=S0,
        I0=args.I0,
        R0=args.R0,
        beta=args.beta,
        gamma=args.gamma,
        dt=args.dt,
        steps=args.steps,
        n_sims=args.n_sims,
        seed=args.seed,
    )

    # THRML simulator
    S_tm, I_tm, R_tm = sir_thrml(
        N=args.N,
        S0=S0,
        I0=args.I0,
        R0=args.R0,
        beta=args.beta,
        gamma=args.gamma,
        dt=args.dt,
        steps=args.steps,
        n_sims=args.n_sims,
        seed=args.seed + 1,  # different stream
    )

    # Simple numeric comparison
    mean_diff_I = np.max(np.abs(np.mean(I_np, axis=0) - np.mean(I_tm, axis=0)))
    var_diff_I = np.max(np.abs(np.var(I_np, axis=0) - np.var(I_tm, axis=0)))

    print(f"Max absolute difference in mean I(t) across time: {mean_diff_I:.3f}")
    print(f"Max absolute difference in var  I(t) across time: {var_diff_I:.3f}")

    out_prefix = args.save_prefix if args.save_prefix else None
    plot_comparison(time, I_np, I_tm, S_np, S_tm, R_np, R_tm, out_prefix)


if __name__ == "__main__":
    main()
