"""Iterative SQD with perturbative core."""
from collections.abc import Callable
import math
import logging
from typing import Any, Optional
import numpy as np
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
from jax.experimental import io_callback
from jax.sharding import get_abstract_mesh, PartitionSpec as P
from flax import nnx
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import SQDOptions, run_sqd


def make_pt_core(
    num_bits: int,
    max_excitations: int,
    add_padding: bool = True,
    packed: bool = True
):
    """Return all bit combinations for the given number of total bits and maximum excitations.

    Algorithm:
    - Iteratively add bits
    - At iteration k, create an array of all combinations of k bits and another array of indices
      of the rightmost raised bit (endpoints)
    - In iteration k+1, expand the k-bit array according to the endpoints. For rows with endpoint m,
      raise bits m+1 to N-1.
    """
    if add_padding:
        eye = np.packbits(np.eye(num_bits + 1, dtype=np.uint8), axis=1)[1:]
    else:
        eye = np.packbits(np.eye(num_bits, dtype=np.uint8), axis=1)
    nbytes = eye.shape[1]
    cum_combs = np.cumsum([math.comb(num_bits, iq) for iq in range(max_excitations + 1)])
    all_states = np.zeros((cum_combs[-1], nbytes), dtype=np.uint8)

    states = np.zeros((1, nbytes), dtype=np.uint8)
    endpoints = np.array([-1])

    for nbits in range(1, max_excitations + 1):
        size = np.sum(num_bits - 1 - endpoints)
        states_e = np.empty((size, nbytes), dtype=np.uint8)
        endpoints_e = np.empty(size, dtype=np.int32)
        idx = 0
        for startpoint in range(nbits - 1, num_bits):
            rows = np.nonzero(endpoints == startpoint - 1)[0]
            nrows = rows.shape[0]
            size = nrows * (num_bits - startpoint)
            states_e[idx:idx + size] = (states[rows, None] + eye[startpoint:]).reshape((-1, nbytes))
            endpoints_e[idx:idx + size] = np.tile(np.arange(startpoint, num_bits), nrows)
            idx += size

        states = states_e
        endpoints = endpoints_e
        all_states[cum_combs[nbits - 1]:cum_combs[nbits]] = states

    if not packed:
        all_states = np.unpackbits(all_states, axis=1)[:, :num_bits]

    return all_states


@nnx.jit(static_argnames=['num_gen'])
def generate_recovery(generators, num_gen, args):
    """Generate states with a stack of CRBMs from batched syndrome and plaquette data."""
    @nnx.vmap
    @nnx.scan(in_axes=(nnx.Carry, 0, 0), out_axes=(nnx.Carry, 0))
    def generate_fn(generator, syndrome_batch, plaq_batch):
        flips = generator.sample(syndrome_batch, num_gen)
        states = plaq_batch[None, :, :] ^ flips
        # Pad with an extra bit for sqd
        states = jnp.pad(states, [(0, 0), (0, 0), (1, 0)])
        return generator, states

    syndrome_data, plaq_data = args
    shape = (np.prod(plaq_data.shape[:3]) * num_gen, plaq_data.shape[3] + 1)
    gen_states = generate_fn(generators, syndrome_data, plaq_data)[1].reshape(shape)
    return jnp.packbits(gen_states, axis=1)


class ProductStateSampler(nnx.Module):
    """Simulated sampling of a product state Rx(theta)^n|0>."""
    def __init__(self, num_qubits: int, angle: float, *, rngs: nnx.Rngs):
        self.threshold = nnx.Param(
            jnp.concatenate([
                jnp.array([0.]),
                jnp.full((num_qubits,), 0.5 - 0.5 * jnp.cos(angle))
            ])
        )
        self.rngs = rngs

    def sample(self, size: int) -> jax.Array:
        shape = (size,) + self.threshold.shape
        uvalues = jax.random.uniform(self.rngs.sample(), shape)
        return jnp.asarray(uvalues < self.threshold, dtype=np.uint8)


@nnx.jit(static_argnames=['num_gen'])
def generate_random(generators, num_gen, args):
    """Generate states with a stack of ProductStateSamplers."""
    @nnx.vmap
    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def generate_fn(generator, batch):
        states = generator.sample(batch.shape[0] * num_gen)
        return generator, states

    shape_struct = args[0]
    shape = (np.prod(shape_struct.shape) * num_gen, generators.threshold.shape[-1])
    gen_states = generate_fn(generators, shape_struct)[1].reshape(shape)
    return jnp.packbits(gen_states, axis=1)


def best_n_states(probs, states_u, n, pt_max=None):
    counts = jnp.sum(jnp.bitwise_count(states_u), axis=1)
    if pt_max is not None:
        probs = jnp.where(counts > pt_max, probs, 0.)
    sorted_probs, indices = jax.lax.top_k(probs, k=n)
    return sorted_probs, states_u[indices]


@nnx.jit(static_argnames=['return_best'])
def compose_and_diagonalize(
    hamiltonian: PauliSumXZ,
    gen_states: NDArray,
    pt_core: NDArray,
    carryover: NDArray,
    return_best: int = 0
):
    states_list = [gen_states, pt_core, carryover]
    if (not (mesh := get_abstract_mesh()).empty
            and (resid := sum(arr.shape[0] for arr in states_list) % mesh.size) != 0):
        states_list.append(jnp.zeros((mesh.size - resid, gen_states.shape[-1]), dtype=np.uint8))
    states_p = jnp.concatenate(states_list, axis=0)
    options = SQDOptions(shard_bundle=0)
    eigval, eigvec, states_u, subspace_dim = run_sqd(hamiltonian, states_p, states_p.shape[0],
                                                     options=options)
    if return_best == 0:
        return eigval, subspace_dim
    if return_best == -1:
        return eigval, eigvec, states_u, subspace_dim

    probs = jnp.square(eigvec)
    pt_max = jnp.max(jnp.sum(jnp.bitwise_count(pt_core), axis=1))

    if mesh.size > 1:
        if return_best < probs.shape[0] // mesh.size:
            probs, states_u = jax.shard_map(
                best_n_states,
                in_specs=(P(mesh.axis_names), P(mesh.axis_names, None), P(None), P(None)),
                out_specs=(P(mesh.axis_names), P(mesh.axis_names, None))
            )(probs, states_u, return_best, pt_max)
    
        probs = jax.reshard(probs, P(None))
        states_u = jax.reshard(states_u, P(None, None))

    states = best_n_states(probs, states_u, return_best)[1]
    return eigval, subspace_dim, states


@nnx.jit(
    static_argnames=[
        'generator_fn',
        'num_gen',
        'extension',
        'return_states'
    ]
)
def single_sqd(
    hamiltonian: PauliSumXZ,
    generator_fn: Callable,
    generators: nnx.Module,
    generator_args: tuple[Any, ...],
    num_gen: int,
    pt_core: NDArray,
    extension: Optional[Callable] = None,
    carryover: Optional[tuple] = None,
    return_states: bool = False
):
    gen_states = generator_fn(generators, num_gen, generator_args)
    if extension is not None:
        gen_states = extension(gen_states)
    if carryover is None:
        carryover = jnp.empty_like(pt_core, shape=(0, pt_core.shape[1]))
    return compose_and_diagonalize(hamiltonian, gen_states, pt_core, carryover,
                                   return_best=-1 if return_states else 0)


@nnx.jit(
    static_argnames=[
        'generator_fn',
        'num_gen',
        'carryover_size',
        'num_iter',
        'extension',
        'callback',
        'log_level'
    ]
)
def iterative_sqd(
    hamiltonian: PauliSumXZ,
    generator_fn: Callable,
    generators: nnx.Module,
    generator_args: tuple[Any, ...],
    num_gen: int,
    pt_core: NDArray,
    carryover_size: int,
    num_iter: int,
    tol: float,
    extension: Optional[Callable] = None,
    init: Optional[tuple] = None,
    callback: Optional[Callable] = None,
    log_level: int = logging.INFO
):
    def cond_fn(val):
        iteration, (energies, _) = val[:2]
        not_converged = (energies.at[iteration - 2].get(mode='fill', wrap_negative_indices=False,
                                                        fill_value=jnp.inf)
                         - energies.at[iteration - 1].get(mode='fill', wrap_negative_indices=False,
                                                          fill_value=-jnp.inf)) > tol
        return jnp.logical_and(iteration < num_iter, not_converged)

    def run_and_record(_iteration, _history, _carryover, _generators, return_states=True):
        gen_states = generator_fn(_generators, num_gen, generator_args)
        if extension is not None:
            gen_states = extension(gen_states)
        result = compose_and_diagonalize(hamiltonian, gen_states, pt_core, _carryover,
                                         return_best=_carryover.shape[0] if return_states else 0)
        eigval, subspace_dim = result[:2]
        if log_level <= logging.INFO:
            jax.debug.print('Iteration {}: energy {}', _iteration, eigval)
        _history = (_history[0].at[_iteration].set(eigval),
                    _history[1].at[_iteration].set(subspace_dim))

        if return_states and callback is not None:
            io_callback(callback, None, _iteration, result, _history, _generators)

        if return_states:
            return _history, result[2]
        return _history
        
    def body_fn(val):
        _iteration, _history, _carryover, _generators = val
        _history, _carryover = run_and_record(_iteration, _history, _carryover, _generators)
        return (_iteration + 1, _history, _carryover, _generators)

    if init is None:
        init = (
            0,
            (jnp.empty(num_iter + 1, dtype=np.float64), jnp.empty(num_iter + 1, dtype=np.int32)),
            jnp.zeros((carryover_size, pt_core.shape[-1]), dtype=np.uint8),
        )
    init += (generators,)
    iteration, history, selected_states, generators = nnx.while_loop(cond_fn, body_fn, init)

    if log_level <= logging.INFO:
        jax.debug.print('Converged: {} == {} or {} - {} <= {}',
                        iteration, num_iter,
                        history[0].at[iteration - 2].get(mode='fill', wrap_negative_indices=False,
                                                         fill_value=jnp.inf),
                        history[0].at[iteration - 1].get(mode='fill', wrap_negative_indices=False,
                                                         fill_value=-jnp.inf),
                        tol)

    history = run_and_record(iteration, history, selected_states, generators, return_states=False)
    return iteration + 1, history
