import logging
import time
import numpy as np
import h5py
import jax
import jax.numpy as jnp
from rqutils.ground_locg import ground_locg
from skqd_z2lgt.ising_hamiltonian import make_apply_h_from_coeffs
from skqd_z2lgt.square_ising import make_primal_graph, get_hamiltonian_coeffs
from skqd_z2lgt.distributed import qubit_sharding, save_multiprocess_array
from skqd_z2lgt.distributions import histogram, gaussian_kde


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("nx", type=int)
    parser.add_argument("ny", type=int)
    parser.add_argument("--charges", nargs=2)
    parser.add_argument("--mu")
    parser.add_argument("--out", default="square_lattice_ising.h5")
    parser.add_argument("--kde", action="store_true")
    parser.add_argument("--save-eigvec", action="store_true")
    parser.add_argument("--gpus")
    parser.add_argument("--mpi", nargs="?", const=True)
    options = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    logging.basicConfig(level=logging.INFO)
    LOG = logging.getLogger()

    def loginfo(msg, *args):
        if jax.process_index() == 0:
            LOG.info(msg, *args)

    NKDE = 100
    NHIST = 400

    def make_bins(npmod=np):
        return npmod.geomspace(1.0e-20, 1.0, NHIST + 1)

    if options.mu:
        if "," in options.mu:
            mu_low, mu_high, nmu = options.mu.split(",")
            mus = np.linspace(float(mu_low), float(mu_high), int(nmu))
        else:
            mus = np.array([float(options.mu)])
    else:
        mus = np.linspace(1.5, 4.5, 21)

    sharding = qubit_sharding(options.mpi, options.gpus)

    # Number of plaquettes
    nx = options.nx
    ny = options.ny
    nplaq = nx * ny

    primal_graph = make_primal_graph(nx, ny, options.charges)
    z_coeffs, zz_coeffs = get_hamiltonian_coeffs(primal_graph)
    apply_h = make_apply_h_from_coeffs(nplaq, z_coeffs, zz_coeffs)

    if jax.process_index() == 0:
        with h5py.File(options.out, "w") as out:
            out.create_dataset("mus", data=mus)
            out.create_dataset("eigvals", shape=mus.shape, dtype=np.float64)
            out.create_dataset("histograms", shape=mus.shape + (nplaq + 1, NHIST), dtype=np.uint32)
            out.create_dataset("bins", data=make_bins())
            out.create_dataset("ptots", shape=mus.shape + (nplaq + 1,), dtype=np.float64)
            if options.kde:
                out.create_dataset("pkdes", shape=mus.shape + (nplaq + 1, NKDE), dtype=np.float64)
                out.create_dataset("kde_coords", shape=mus.shape + (nplaq + 1, NKDE),
                                   dtype=np.float64)
            if options.save_eigvec:
                out.create_dataset("eigvecs", shape=mus.shape + (2 ** nplaq,), dtype=np.float64)

    @jax.jit
    def get_ground_state(mu, weights):
        eigval, eigvec = ground_locg(apply_h, 0, args=(mu,), vspace=(2 ** nplaq, np.float64))[:2]
        probs = jnp.square(eigvec)
        histograms = jnp.zeros((nplaq + 1, NHIST), dtype=np.uint32)
        ptots = jnp.empty(nplaq + 1)
        if options.kde:
            pkdes = jnp.empty((nplaq + 1, NKDE))
            kde_coords = jnp.empty_like(pkdes)

        bins = make_bins(jnp)

        # Handle special cases of minimum and maximum plaquette multiplicities
        for sidx, pidx in [(0, 0), (nplaq, 2 ** nplaq - 1)]:
            bin_index = jnp.searchsorted(bins, probs[pidx], side="right")
            histograms = histograms.at[sidx, bin_index].set(1)
            ptots = ptots.at[sidx].set(probs[pidx])
            if options.kde:
                pkdes = pkdes.at[sidx].set(1. / NKDE)
                kde_coords = kde_coords.at[sidx].set(probs[pidx])

        for weight in range(1, nplaq):
            mask = weights == weight
            hist = histogram(probs, bins, mask=mask).astype(jnp.uint32)
            histograms = histograms.at[weight].set(hist)
            ptots = ptots.at[weight].set(jnp.sum(probs * mask))
            if options.kde:
                coords, kde = gaussian_kde(probs, NKDE, scale="geom", mask=mask, batch_size=2)
                pkdes = pkdes.at[weight].set(kde)
                kde_coords = kde_coords.at[weight].set(coords)

        result = (eigval, histograms, ptots)
        if options.kde:
            result += (pkdes, kde_coords)
        if options.save_eigvec:
            result += (eigvec,)
        return result

    if sharding:
        local_device = list(sharding.addressable_devices)[0]
        indices = sharding.addressable_devices_indices_map((2 ** nplaq,))[local_device][0]
        local_weights = np.bitwise_count(
            np.arange(indices.start, indices.stop, dtype=np.int64)
        ).astype(np.uint8)
        weights = jax.make_array_from_process_local_data(sharding, local_weights)
    else:
        weights = np.bitwise_count(np.arange(2 ** nplaq))

    for imu, mu in enumerate(mus):
        loginfo("Starting mu=%.2f", mu)
        start = time.time()
        result = get_ground_state(mu, weights)
        eigval, histograms, ptots = result[:3]
        if options.kde:
            pkdes, kde_coords = result[3:5]
        if options.save_eigvec:
            eigvec = result[-1]
        loginfo("Done in %.2f seconds. eigval=%.3f", time.time() - start, eigval)
        if jax.process_index() == 0:
            with h5py.File(options.out, "a") as out:
                out["eigvals"][imu] = eigval
                out["histograms"][imu] = histograms
                out["ptots"][imu] = ptots
                if options.kde:
                    out["pkdes"][imu] = pkdes
                    out["kde_coords"][imu] = kde_coords

        if options.save_eigvec:
            if options.mpi:
                save_multiprocess_array(options.out, "eigvecs", eigvec, outer_index=(imu,))
            else:
                with h5py.File(options.out, "a") as out:
                    out["eigvecs"][imu] = eigvec
