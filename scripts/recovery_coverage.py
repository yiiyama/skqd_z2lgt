import os
import logging
from pathlib import Path
import numpy as np
import h5py
import jax
import jax.numpy as jnp
from flax import nnx
from skqd_z2lgt.orchestration.open_output import open_output
from skqd_z2lgt.orchestration.io import load_reco
from skqd_z2lgt.orchestration.train_generator import load_model
from skqd_z2lgt.orchestration.diagonalize import new_local_generator
LOG = logging.getLogger(__name__)


@jax.jit
def to_indices_dupl(bits):
    shifts = 1 << jnp.arange(bits.shape[-1], dtype=np.int64)[::-1]
    return jnp.sum(bits * shifts, axis=-1)


def to_indices(bits):
    return np.array(jnp.unique(to_indices_dupl(bits)))


@nnx.jit(static_argnames=['batch_size'])
def coverage(probs, indices, batch_size=1):
    @nnx.scan(out_axes=nnx.Carry)
    def accumulate_batch(carry, batch):
        _probs, total = carry
        covered = _probs.at[batch].get(mode='fill', wrap_negative_indices=False, fill_value=0.)
        return _probs, total + jnp.sum(covered)

    batched = indices.reshape((-1, batch_size))
    return accumulate_batch((probs, 0.), batched)[1]


@jax.jit(static_argnames=['shots', 'num_exp'])
def get_coverages_ideal(probs, key, shots, num_exp):
    @nnx.scan(in_axes=nnx.Carry, length=num_exp)
    def experiment(_key):
        _key, subkey = jax.random.split(_key)
        indices = jax.random.choice(_key, probs.shape[0], shape=(shots,), p=probs)
        indices = jnp.unique(indices, size=shots, fill_value=-1)
        return subkey, coverage(probs, indices)
    
    return experiment(key)


@nnx.jit(static_argnames=['batch_size', 'num_gen', 'num_exp'])
def get_coverages_crbm(probs, syndrome, plaq, crbm_model, batch_size, num_gen, num_exp):
    """Compute the coverage of probs by samples generated with crbm_model using vtx_data.
    
    Args:
        probs: Shape (2 ** N,)
        syndrome: Shape (num_batches, batch_size, num_vtx)
        plaq: Shape (num_batches, batch_size, num_plaq)
        crbm_model: CRBM model.
        batch_size: Batch size to split the syndrome and plaq arrays into.
        num_gen: Number of samples to generate per vtx datum.
        num_exp: Number of repeated experiments.

    Returns:
        The coverage values; shape (num_exp,)
    """
    syndrome = syndrome.reshape((-1, batch_size, syndrome.shape[1]))
    plaq = plaq.reshape((-1, batch_size, plaq.shape[1]))

    @nnx.scan(in_axes=(nnx.Carry, 0, 0))
    def generate_fn(_crbm_model, syn_batch, plaq_batch):
        flips = _crbm_model.sample(syn_batch, size=num_gen)
        shape = (plaq_batch.shape[0] * num_gen, plaq_batch.shape[1])
        return _crbm_model, (plaq_batch[None, :, :] ^ flips).reshape(shape)
    
    @nnx.scan(in_axes=nnx.Carry, length=num_exp)
    def experiment(_crbm_model):
        gen_states = generate_fn(_crbm_model, syndrome, plaq)[1]
        gen_states = gen_states.reshape((-1, plaq.shape[-1]))
        indices = to_indices_dupl(gen_states)
        indices = jnp.unique(indices, size=indices.shape[0], fill_value=-1)
        return _crbm_model, coverage(probs, indices)
    
    return experiment(crbm_model)[1]


def main(pkgpath, seed=1234, num_gen=None, num_exp=100, tag=''):
    parameters = open_output(pkgpath)
    num_gen = num_gen or parameters.skqd.num_gen

    suffix = '' if not tag else f'_{tag}'
    out_path = Path(pkgpath) / f'recovery_coverage{suffix}.h5'
    num_step = len(parameters.circuit.sampled_steps)
    gen_batch_size = parameters.crbm.gen_batch_size

    with h5py.File(out_path, 'a') as out_file:
        if 'raw' not in out_file:
            out_file.create_dataset('raw', shape=(num_step,), dtype=np.float64)
        for key in ['ideal', 'local', 'crbm']:
            if key not in out_file:
                out_file.create_dataset(key, shape=(num_step, num_exp), dtype=np.float64)

    rand_key = jax.random.key(seed)

    for istep, step in enumerate(parameters.circuit.sampled_steps):
        LOG.info('Step %d: Loading trotter_probs..', step)
        path = Path(parameters.pkgpath) / f'trotter_idt0_s{step}.h5'
        with h5py.File(str(path), 'r') as source:
            trotter_probs = source['probs'][()]

        syndrome, plaq = load_reco(parameters, 'exp', 0, step)
        
        LOG.info('Raw')
        indices = to_indices(plaq)
        coverage = np.sum(trotter_probs[indices])
        with h5py.File(out_path, 'a') as out_file:
            out_file['raw'][istep] = coverage

        LOG.info('Ideal')
        rand_key, coverages = get_coverages_ideal(trotter_probs, rand_key, plaq.shape[0], num_exp)
        with h5py.File(out_path, 'a') as out_file:
            out_file['ideal'][istep] = coverages
    
        LOG.info('CRBM')
        model = load_model(parameters, 0, step)
        coverages = get_coverages_crbm(trotter_probs, syndrome, plaq, model, gen_batch_size,
                                       num_gen, num_exp)
        with h5py.File(out_path, 'a') as out_file:
            out_file['crbm'][istep] = coverages

        LOG.info('Local')
        model = new_local_generator(parameters, 0, step)
        coverages = get_coverages_crbm(trotter_probs, syndrome, plaq, model, gen_batch_size,
                                       num_gen, num_exp)
        with h5py.File(out_path, 'a') as out_file:
            out_file['local'][istep] = coverages


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('pkgpath')
    parser.add_argument('--nexp', type=int)
    parser.add_argument('--ngen', type=int)
    parser.add_argument('--tag')
    parser.add_argument('--gpu')
    options = parser.parse_args()

    if options.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = options.gpu
    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.99'
    jax.config.update('jax_enable_x64', True)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()

    main(options.pkgpath, num_gen=options.ngen, num_exp=options.nexp, tag=options.tag)
