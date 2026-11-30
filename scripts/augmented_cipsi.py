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
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import SQDOptions, run_sqd
from skqd_z2lgt.truncation_sqd import make_pt_core
from skqd_z2lgt.recovery.extensions import vertical_reflection
from skqd_z2lgt.distributed import direct_sharding
from skqd_z2lgt.orchestration.common import make_dual_lattice


@jax.jit(static_argnames=['extension'])
def compose_and_diagonalize(hamiltonian, cipsi_dims, pt_core, extension):
    cipsi_dims = extension(cipsi_dims)
    states_list = [cipsi_dims, pt_core]
    if (not (mesh := get_abstract_mesh()).empty
            and (resid := sum(arr.shape[0] for arr in states_list) % mesh.size) != 0):
        states_list.append(jnp.zeros((mesh.size - resid, cipsi_dims.shape[-1]), dtype=np.uint8))
    states_p = jnp.concatenate(states_list, axis=0)
    options = SQDOptions(shard_bundle=0, return_eigvec=False)
    eigval, = run_sqd(hamiltonian, states_p, states_p.shape[0], options=options)
    return eigval


def main(parameters, cipsi_dims, tag='', logger=None):
    logger = logger or logging.getLogger(__name__)

    def loginfo(msg, *args):
        if jax.process_index() == 0:
            logger.info(msg, *args)

    dual_lattice = make_dual_lattice(parameters)
    hamiltonian = PauliSumXZ.from_paulisum(
        dual_lattice.make_hamiltonian(parameters.lgt.plaquette_energy),
        add_padding=True
    )
    loginfo('Generating the PT core (<=%d excitations)', parameters.skqd.pt_core_max)
    pt_core = make_pt_core(hamiltonian.num_qubits, parameters.skqd.pt_core_max)
    extension = vertical_reflection(dual_lattice)    
    eigval = compose_and_diagonalize(hamiltonian, cipsi_dims, pt_core, extension)

    suffix = '' if not tag else f'_{tag}'
    with h5py.File(Path(parameters.pkgpath) / f'augmented_cipsi{suffix}.h5', 'w') as out:
        out.create_dataset('eigval', data=eigval)


if __name__ == '__main__':
    from skqd_z2lgt.orchestration.open_output import open_output
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('pkgpath')
    parser.add_argument('cipsi_path')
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

    cipsi_dims = np.load(options.cipsi_path)
    cipsi_dims = (cipsi_dims[:, None] >> np.arange(0, 64, 8, dtype=np.uint64)[::-1]) & 255
    cipsi_dims = np.unpackbits(cipsi_dims.astype(np.uint8), axis=1)[:, ::-1]
    cipsi_dims = np.packbits(np.pad(cipsi_dims, [(0, 0), (1, 0)]), axis=1)
    
    parameters = open_output(options.pkgpath)
    main(parameters, cipsi_dims)
