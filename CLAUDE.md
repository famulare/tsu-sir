# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a stochastic SIR (Susceptible-Infectious-Recovered) epidemiological modeling demo that compares two implementations:

1. **NumPy implementation** (`sir_numpy`): Standard stochastic SIR using NumPy's Poisson random number generation
2. **THRML implementation** (`sir_thrml`): Uses THRML's block Gibbs sampler with unary categorical factors to sample from the same Poisson distributions

Both implementations use the Poisson event formulation of SIR with conjugate Gamma priors. The core mathematical model samples infection events X_t ~ Poisson(β * S_t * I_t / N * dt) and recovery events Y_t ~ Poisson(γ * I_t * dt), then updates compartments deterministically.

## Architecture

### Core Files
- `sir_thrml_demo.py`: Main demonstration script with both implementations and plotting
- `profile_sir_thrml.py`: Performance profiling script for the THRML implementation
- `requirements.txt`: Dependencies including THRML, JAX, NumPy, matplotlib

### Key Functions
- `sir_numpy()` at sir_thrml_demo.py:53: Vectorized NumPy implementation
- `sir_thrml()` at sir_thrml_demo.py:191: THRML-based implementation using categorical factors
- `_thrml_sample_poisson_truncated()` at sir_thrml_demo.py:164: Core THRML sampling function
- `plot_comparison()` at sir_thrml_demo.py:96: Generates comparison visualizations

### THRML Architecture
The THRML implementation represents each Poisson draw as a unary categorical node with energy E(k) = -log(Poisson_pmf(k; λ)). THRML's block Gibbs sampler then draws from the resulting categorical distribution, which matches the desired truncated Poisson law.

## Common Commands

### Setup
```bash
python -m pip install -r requirements.txt
```

### Running Simulations
```bash
# Basic run with default parameters
python sir_thrml_demo.py --n-sims 20 --steps 200 --platform cpu

# On Apple Silicon with jax-metal (optional, may be slower)
python sir_thrml_demo.py --n-sims 20 --steps 200 --platform METAL

# Custom parameters
python sir_thrml_demo.py --N 1000 --I0 1 --R0 0 --beta 3.0 --gamma 1.0 --dt 0.1 --steps 200 --n-sims 200 --seed 42
```

### Performance Analysis
```bash
# Profile THRML performance
python profile_sir_thrml.py
```

### Key Parameters
- `--N`: Population size (default 1000)
- `--I0`, `--R0`: Initial infectious/recovered counts
- `--beta`, `--gamma`: SIR model parameters  
- `--dt`: Time step size (default 0.1)
- `--steps`: Number of simulation steps (default 200)
- `--n-sims`: Number of trajectory simulations (default 200)
- `--platform`: JAX backend (`auto`, `cpu`, `gpu`, `METAL`)
- `--save-prefix`: Save plots with given prefix

## JAX Platform Configuration

The code supports multiple JAX backends via the `--platform` argument. JAX platform selection is handled by setting `os.environ["JAX_PLATFORMS"]` before importing JAX. On Apple Silicon, `jax-metal` can be installed for GPU acceleration, though CPU may perform better for this workload.

## Expected Outputs

The demo generates three comparison plots:
1. Single trajectory overlay (S, I, R for both implementations)
2. Ensemble mean and 95% confidence bands for I(t)
3. Final epidemic size (R_final) histogram comparison

The implementations should show stochastic equivalence up to Monte Carlo noise, demonstrating that THRML's categorical sampling correctly reproduces the Poisson SIR dynamics.