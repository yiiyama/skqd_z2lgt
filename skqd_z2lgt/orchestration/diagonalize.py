# pylint: disable=no-member
"""SKQD with configuration recovery."""

import logging
import math
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import format_eigvec

from skqd_z2lgt.orchestration.common import make_dual_lattice, make_lattice
from skqd_z2lgt.orchestration.io import (
    initialize_skqd_snapshot,
    load_reco,
    load_skqd_snapshot,
    save_skqd_eigvec,
    save_skqd_result,
    save_skqd_snapshot,
)
from skqd_z2lgt.orchestration.parameters import Parameters
from skqd_z2lgt.orchestration.train_generator import load_model, new_model
from skqd_z2lgt.recovery.crbm import ConditionalRBM
from skqd_z2lgt.recovery.extensions import vertical_reflection
from skqd_z2lgt.truncation_sqd import (
    ProductStateSampler,
    iterative_sqd,
    make_generator_fn,
    make_pt_core,
    make_sampled_input,
    single_sqd,
)

try:
    from mpi4py import MPI
except (ImportError, RuntimeError):
    MPI = None


def input_shape(parameters: Parameters) -> tuple[int, int, int]:
    """Per-device input shape (dataset and batch dimensions)."""
    num_datasets = len(parameters.circuit.dts) * len(parameters.circuit.sampled_steps)
    shots = parameters.runtime.shots_exp
    if (mesh := get_abstract_mesh()).empty:
        device_total = shots
    else:
        device_total = np.ceil(shots / mesh.size).astype(int)

    batch_size = parameters.crbm.gen_batch_size
    batches_per_device = int(np.ceil(device_total / batch_size).astype(int))
    return (num_datasets, batches_per_device, batch_size)


def prepare_data(parameters: Parameters) -> tuple[jax.Array, jax.Array]:
    """Pad and reshape the data to be batch-processable and return as stacks."""
    if (mesh := get_abstract_mesh()).empty:
        num_local_devices = 1
    else:
        num_local_devices = len(jax.local_devices())

    batches_per_device, batch_size = input_shape(parameters)[1:]
    batches_per_process = batches_per_device * num_local_devices
    process_total = batches_per_process * batch_size
    pid = jax.process_index()
    idx = slice(process_total * pid, process_total * (pid + 1))

    exp_data = load_reco(parameters, etype="exp", idx=idx)
    syndrome_data, plaq_data = make_sampled_input(exp_data, batches_per_process, batch_size)
    if not mesh.empty:
        pspec = P(None, mesh.axis_names, None, None)
        syndrome_data = jax.make_array_from_process_local_data(pspec, syndrome_data)
        plaq_data = jax.make_array_from_process_local_data(pspec, plaq_data)

    return syndrome_data, plaq_data


def prepare_crbm_models(parameters: Parameters) -> ConditionalRBM:
    """Return stacked (as pytrees) CRBM models."""
    crbm_models = []
    for idt in range(len(parameters.circuit.dts)):
        for step in parameters.circuit.sampled_steps:
            crbm_models.append(load_model(parameters, idt, step))

    return stack_modules(crbm_models)


def new_local_generator(parameters, idt, step):
    plaq_ref = load_reco(parameters, etype="ref", idt=idt, step=step)[1]
    model = new_model(parameters, idt, step, num_h=1)
    for pname in ["weights_vu", "weights_hu", "weights_hv", "bias_h"]:
        params = getattr(model, pname)
        params.set_value(jnp.zeros_like(params.get_value()))
    mean_activation = np.mean(plaq_ref, axis=0)
    model.bias_v.set_value(-jnp.log(1.0 / mean_activation - 1.0))
    model.therm_steps = 0
    return model


def prepare_local_generators(parameters: Parameters) -> ConditionalRBM:
    """Return stacked (as pytrees) RandomExcitation generators."""
    crbm_models = []
    for idt in range(len(parameters.circuit.dts)):
        for step in parameters.circuit.sampled_steps:
            crbm_models.append(new_local_generator(parameters, idt, step))

    return stack_modules(crbm_models)


def prepare_random_generator(parameters: Parameters) -> ProductStateSampler:
    """Return stacked (as pytrees) RandomExcitation generators."""
    lattice = make_lattice(parameters)
    num_qubits = lattice.num_active_plaquettes
    rngs = nnx.Rngs(sample=parameters.crbm.seed_sample)
    angle = -2.0 * parameters.lgt.plaquette_energy * parameters.circuit.dts[0]
    return stack_modules([ProductStateSampler(num_qubits, angle, rngs=rngs)])


def stack_modules(modules: list[nnx.Module]):
    """Stack the nnx Modules over axis 0, or tile and shard the stacked modules."""
    if (mesh := get_abstract_mesh()).empty:
        return jax.tree.map(lambda *xs: jnp.stack(xs), *modules)

    # Tile the stacked modules before sharding
    stacked_module = jax.tree.map(
        lambda *xs: jnp.tile(jnp.stack(xs), (mesh.size,) + (1,) * len(xs[0].shape)), *modules
    )
    # Split the rngs of each module so that each shard gets a different seed
    stacked_module.rngs = jax.tree.map(
        lambda *xs: jnp.stack(xs, axis=1).reshape(-1),
        *[module.rngs.split(mesh.size) for module in modules],
    )
    return jax.device_put(stacked_module, P(mesh.axis_names))


def load_snapshot(parameters: Parameters, mode: str, generators: ConditionalRBM):
    if MPI and jax.process_index() != 0:
        MPI.COMM_WORLD.bcast(None, root=0)
    iteration, history, carryover, counts = load_skqd_snapshot(parameters, mode)
    # If max_iterations has been updated, resize the arrays and re-initialize the snapshot file
    if jax.process_index() == 0:
        maxiter = parameters.skqd.max_iterations
        if maxiter > 0 and history[0].shape[0] != maxiter + 1:
            history = tuple(np.resize(rec, maxiter + 1) for rec in history)
            initialize_skqd_snapshot(parameters, mode)
            save_skqd_snapshot(parameters, mode, iteration, history, carryover, counts)
        if MPI and MPI.COMM_WORLD.Get_size() != 1:
            MPI.COMM_WORLD.bcast("ready", root=0)

    if not get_abstract_mesh().empty:
        counts = jax.reshard(counts, P(None))
    generators.rngs.sample.count.set_value(counts)

    return (iteration + 1, history, carryover)


def diagonalize_in_mode(
    parameters: Parameters,
    mode: str,  # 'cr', 'lo', or 'cl'
    resume: bool = False,
    profile: Optional[str] = None,
    save_eigvec: bool = False,
    logger: Optional[logging.Logger] = None,
) -> float:
    """Project and diagonalize the Hamiltonian with CRBM or local configuration recovery."""
    logger = logger or logging.getLogger(__name__)
    skparams = parameters.skqd

    info(logger, "Setting up the Hamiltonian")
    dual_lattice = make_dual_lattice(parameters)
    hamiltonian = PauliSumXZ.from_paulisum(
        dual_lattice.make_hamiltonian(parameters.lgt.plaquette_energy), add_padding=True
    )
    info(logger, "Generating the PT core (<=%d excitations)", skparams.pt_core_max)
    pt_core = make_pt_core(hamiltonian.num_qubits, skparams.pt_core_max)

    if mode == "cr":
        info(logger, "Loading and stacking CRBM models")
        generators = prepare_crbm_models(parameters)
        generator_args = prepare_data(parameters)
    elif mode == "lo":
        info(logger, "Using the mean of reference circuit data as single-plaquette probability")
        generators = prepare_local_generators(parameters)
        generator_args = prepare_data(parameters)
    elif mode == "cl":
        info(logger, "Sampling from product states")
        generators = prepare_random_generator(parameters)
        generator_args = ()

    extension_fns = []
    for fname in parameters.skqd.extensions:
        # Potentially set up a dict with factory functions
        if fname == "vertical_reflection":
            extension_fns.append(vertical_reflection(dual_lattice))

    generator_fn = make_generator_fn(
        type(generators), input_shape(parameters), skparams.num_gen, extension_fns
    )

    if not (mesh := get_abstract_mesh()).empty:
        axes = mesh.axis_names

        if skparams.carryover % mesh.size != 0:
            raise ValueError("Carryover size is not divisible by the number of devices")

        if (r := pt_core.shape[0] % mesh.size) != 0:
            pt_core = np.pad(pt_core, [(mesh.size - r, 0), (0, 0)], constant_values=255)
        pt_core = jax.device_put(pt_core, P(axes, None))

        in_specs = (P(axes),)  # generators are sharded along the first axis
        if type(generators) is ConditionalRBM:
            p_data = P(None, axes, None, None)
            in_specs += (p_data, p_data)

        generator_fn = nnx.shard_map(
            generator_fn, mesh=mesh, in_specs=in_specs, out_specs=P(axes, None)
        )

    carryover = None
    if resume:
        info(logger, "Loading snapshot")
        niter, history, carryover = load_snapshot(parameters, mode, generators)

    if skparams.max_iterations == 0:
        info(logger, "Running single SKQD instance")
        if profile:
            jax.profiler.start_trace(profile)
        result = single_sqd(
            hamiltonian,
            generator_fn,
            generators,
            generator_args,
            pt_core,
            carryover=carryover,
            return_eigvec=save_eigvec,
        )
        if profile:
            jax.profiler.stop_trace()

        eigval, subspace_dim = result[:2]
        if save_eigvec:
            eigvec, states_u = result[2:]
            eigvec, basis_states = format_eigvec(
                eigvec, states_u, hamiltonian.num_qubits, subspace_dim
            )
            save_skqd_eigvec(parameters, mode, eigval, basis_states, hamiltonian.num_qubits, eigvec)
        else:
            save_skqd_result(parameters, mode, eigval[None], subspace_dim[None])

        info(
            logger,
            "Diagonalization completed. Energy %f, subspace dim %d",
            eigval,
            np.sum(subspace_dim),
        )
        return float(eigval)

    if resume:
        init = (niter, history, carryover)
    else:
        initialize_skqd_snapshot(parameters, mode)
        init = None

    def callback(iteration, result, history, gen_counts):
        save_skqd_snapshot(parameters, mode, iteration, history, result[2], gen_counts)

    info(
        logger,
        "Starting SKQD iterations. Max iterations %d, convergence tolerance %.1e",
        skparams.max_iterations,
        skparams.energy_convergence,
    )

    if profile:
        jax.profiler.start_trace(profile)
    niter, result = iterative_sqd(
        hamiltonian,
        generator_fn,
        generators,
        generator_args,
        pt_core,
        skparams.pt_core_max,
        skparams.carryover,
        skparams.max_iterations,
        skparams.energy_convergence,
        init=init,
        callback=callback,
        return_eigvec=save_eigvec,
    )
    if profile:
        jax.profiler.stop_trace()

    if save_eigvec:
        history, (subspace_dim, eigvec, states_u) = result
        eigvec, basis_states = format_eigvec(eigvec, states_u, hamiltonian.num_qubits, subspace_dim)
        save_skqd_eigvec(
            parameters, mode, history[0][niter - 1], basis_states, hamiltonian.num_qubits, eigvec
        )
    else:
        history = result

    energies = history[0][:niter]
    subspace_dims = history[1][:niter]
    save_skqd_result(parameters, mode, energies, subspace_dims)

    info(
        logger,
        "Diagonalization completed after %d iterations. Final energy %f, subspace dim %d",
        niter,
        energies[-1],
        subspace_dims[-1],
    )
    return float(energies[-1])


def get_expected_footprint(parameters: Parameters):
    """Compute the expected device RAM usage in bytes."""
    gen_size = (
        len(parameters.circuit.dts)
        * len(parameters.circuit.sampled_steps)
        * parameters.runtime.shots_exp
        * parameters.skqd.num_gen
    )
    for fname in parameters.skqd.extensions:
        if fname == "vertical_reflection":
            gen_size *= 2
    num_p = make_lattice(parameters).num_active_plaquettes
    pt_core_size = sum(math.comb(num_p, i) for i in range(parameters.skqd.pt_core_max + 1))
    # Size of the SQD subspace N
    subspace_size = gen_size + parameters.skqd.carryover + pt_core_size
    # 4 bytes per index, N indices per X signature, num_p + 1 X signatures
    xcache_size = 4 * subspace_size * (num_p + 1)
    # 8 bytes per entry, N entries per materialization, 9+ materializations (depends on sharding)
    vectors_size = 8 * subspace_size * 18
    # ⌈(nq+1)/8⌉ bytes per state, N+pt_core states
    states_size = np.ceil((num_p + 1) / 8).astype(int) * (subspace_size + pt_core_size)
    return xcache_size + vectors_size + states_size


def info(logger, msg, *args):
    if jax.process_index() == 0:
        logger.info(msg, *args)


if __name__ == "__main__":
    import argparse
    import os
    import sys
    import time

    from skqd_z2lgt.distributed import direct_sharding
    from skqd_z2lgt.orchestration.open_output import open_output

    parser = argparse.ArgumentParser()
    parser.add_argument("pkgpath")
    parser.add_argument("mode")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--niter", type=int)
    parser.add_argument("--eigvec", action="store_true")
    parser.add_argument("--mpi", nargs="?", const=True)
    parser.add_argument("--gpus", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--profile")
    parser.add_argument("--log-level", default="INFO")
    options = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, options.log_level.upper()),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
    if jobid := os.getenv("PBS_JOBID"):
        print(f"PBS JOBID {jobid} started at {time.asctime()}")

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    jax.config.update("jax_enable_x64", True)

    direct_sharding(options.mpi, options.gpus)
    parameters = open_output(options.pkgpath)
    if options.niter is not None:
        parameters.skqd.max_iterations = options.niter

    diagonalize_in_mode(
        parameters,
        options.mode,
        resume=options.resume,
        profile=options.profile,
        save_eigvec=options.eigvec,
    )
