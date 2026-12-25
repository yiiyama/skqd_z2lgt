import os
import sys
from pathlib import Path
import logging
import time
import numpy as np
import h5py
import jax
import jax.numpy as jnp
from jax.sharding import get_abstract_mesh
from jax.sharding import PartitionSpec as P
from rqutils.paulis.symplectic import PauliSumXZ
from skqd_z2lgt.truncation_sqd import make_pt_core, compose_subspace, diagonalize_in_subspace
from skqd_z2lgt.recovery.extensions import vertical_reflection
from skqd_z2lgt.distributed import direct_sharding
from skqd_z2lgt.orchestration.common import make_dual_lattice


@jax.jit
def preprocess_bitstrings(cipsi_dims):
    cipsi_dims = (cipsi_dims[:, None] >> jnp.arange(0, 64, 8, dtype=np.uint64)[::-1]) & 255
    cipsi_dims = jnp.unpackbits(cipsi_dims.astype(np.uint8), axis=1)[:, ::-1]
    cipsi_dims = jnp.packbits(jnp.pad(cipsi_dims, [(0, 0), (1, 0)]), axis=1)
    return cipsi_dims


def main(parameters, cipsi_path, tag='', logger=None):
    logger = logger or logging.getLogger(__name__)

    def loginfo(msg, *args):
        if jax.process_index() == 0:
            logger.info(msg, *args)

    loginfo("Loading CIPSI support")
    cipsi_dims = np.load(cipsi_path)

    dual_lattice = make_dual_lattice(parameters)
    extension = vertical_reflection(dual_lattice)
    hamiltonian = PauliSumXZ.from_paulisum(
        dual_lattice.make_hamiltonian(parameters.lgt.plaquette_energy),
        add_padding=True
    )
    loginfo('Generating the PT core (<=%d excitations)', parameters.skqd.pt_core_max)
    pt_core = make_pt_core(hamiltonian.num_qubits, parameters.skqd.pt_core_max)

    if (mesh := get_abstract_mesh()).empty:
        cipsi_dims = preprocess_bitstrings(cipsi_dims)
        cipsi_dims = extension(cipsi_dims)
    else:
        pspec = P(mesh.axis_names, None)
        ndim_total = cipsi_dims.shape[0]
        ndim_device = np.ceil(ndim_total / mesh.size).astype(int)
        num_local_devices = len(mesh.local_devices)
        ndim_process = ndim_device * num_local_devices
        pid = jax.process_index()
        process_dims = cipsi_dims[ndim_process * pid : ndim_process * (pid + 1)]
        cipsi_dims = jax.make_array_from_process_local_data(pspec, process_dims)
        cipsi_dims = jax.shard_map(
            preprocess_bitstrings, in_specs=(pspec,), out_specs=pspec
        )(cipsi_dims)
        cipsi_dims = jax.shard_map(extension, in_specs=(pspec,), out_specs=pspec)(cipsi_dims)

        if (r := pt_core.shape[0] % mesh.size) != 0:
            pt_core = np.pad(pt_core, [(mesh.size - r, 0), (0, 0)], constant_values=255)
        pt_core = jax.make_array_from_process_local_data(pspec, pt_core, global_shape=pt_core.shape)

    loginfo("Composing the subspace and diagonalizing")
    subspace = compose_subspace(cipsi_dims, pt_core)
    eigval, subspace_dim = diagonalize_in_subspace(hamiltonian, subspace)

    suffix = '' if not tag else f'_{tag}'
    with h5py.File(Path(parameters.pkgpath) / f'augmented_cipsi{suffix}.h5', 'w') as out:
        out.create_dataset('eigval', data=eigval)
        out.create_dataset("subspace_dim", data=subspace_dim)


if __name__ == '__main__':
    from skqd_z2lgt.orchestration.open_output import open_output
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('pkgpath')
    parser.add_argument('cipsi_path')
    parser.add_argument('--tag')
    parser.add_argument('--mpi', nargs='?', const=True)
    parser.add_argument('--gpus', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--log-level', default='INFO')
    options = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, options.log_level.upper()),
        format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stdout
    )
    if (jobid := os.getenv('PBS_JOBID')):
        print(f'PBS JOBID {jobid} started at {time.asctime()}')

    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    jax.config.update('jax_enable_x64', True)

    direct_sharding(options.mpi, options.gpus)
    
    parameters = open_output(options.pkgpath)
    main(parameters, options.cipsi_path, options.tag)
