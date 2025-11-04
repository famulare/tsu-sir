import cProfile
import pstats
import os

# Initialize JAX platform
os.environ["JAX_PLATFORMS"] = "cpu"

# Import JAX/THRML and set up globals
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
from thrml.block_management import Block
from thrml.block_sampling import BlockGibbsSpec, sample_states, SamplingSchedule
from thrml.pgm import CategoricalNode
from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional
from thrml.factor import FactorSamplingProgram

# Set globals 
import sir_thrml_demo
sir_thrml_demo.jax = jax
sir_thrml_demo.jnp = jnp
sir_thrml_demo.gammaln = gammaln
sir_thrml_demo.Block = Block
sir_thrml_demo.BlockGibbsSpec = BlockGibbsSpec
sir_thrml_demo.sample_states = sample_states
sir_thrml_demo.SamplingSchedule = SamplingSchedule
sir_thrml_demo.CategoricalNode = CategoricalNode
sir_thrml_demo.CategoricalEBMFactor = CategoricalEBMFactor
sir_thrml_demo.CategoricalGibbsConditional = CategoricalGibbsConditional
sir_thrml_demo.FactorSamplingProgram = FactorSamplingProgram

from sir_thrml_demo import sir_thrml

# Example parameters (should match your main script's defaults or your use case)
N = 1000
S0 = 999
I0 = 1
R0 = 0
beta = 3.0
gamma = 1.0
dt = 0.1
steps = 200
n_sims = 1  # Use a small number for profiling
seed = 42

def profile_sir_thrml():
    profiler = cProfile.Profile()
    profiler.enable()
    sir_thrml(N, S0, I0, R0, beta, gamma, dt, steps, n_sims, seed)
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumtime').print_stats(30)

if __name__ == "__main__":
    profile_sir_thrml()
