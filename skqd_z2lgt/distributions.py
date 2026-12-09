"""Functions for analyzing sharded one-dimensional data."""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


@jax.jit
def histogram(
    data: jax.Array,
    bins: jax.Array,
    weights: jax.Array | None = None,
    mask: jax.Array | None = None,
):
    """Make a histogram of a 1D (possibly sharded) array.

    TODO: weights for sharded path

    Args:
        data: 1D array of shape (n,), with any sharding.
        bins: Bin edges of shape (m + 1,).
        batch_size: Number of bins processed at once. Must divide len(bins) - 1 evenly.

    Returns:
        Histogram data of shape (m,).
    """
    if (sharding := jax.typeof(data).sharding).mesh.empty:
        if mask is not None:
            data = jnp.where(mask, data, jnp.inf)
        return jnp.histogram(data, bins, weights=weights)[0]

    @jax.shard_map(in_specs=(sharding.spec, P(), sharding.spec), out_specs=P())
    def histogram_local(block, _bins, mask_block):
        bin_indices = jnp.searchsorted(_bins, block, side="right")
        if mask is not None:
            bin_indices *= mask_block
        hist_data = jnp.bincount(bin_indices, length=_bins.shape[0] + 1)
        return jax.lax.psum(hist_data[1:-1], sharding.spec[0])

    if mask is None:
        # Passing data as a dummy argument
        return histogram_local(data, bins, data)
    return histogram_local(data, bins, mask)


@jax.jit(static_argnames=["num_point", "scale", "batch_size"])
def gaussian_kde(
    data: jax.Array,
    num_point: int,
    scale: str = "linear",
    mask: jax.Array | None = None,
    batch_size: int = 16,
):
    """Return a Gaussian kernel density estimator of a 1D (possibly sharded) array.

    The estimator is evaluated at num_point points evenly spaced between min(data) and max(data),
    with the bandwidth determined by Scott's rule (same as scipy.stats.gaussian_kde):
    h = std(data, ddof=1) * n^{-1/5}.

    All reductions over the data axis are plain jnp operations, so with a sharded input XLA
    computes per-shard partial results and combines them with all-reduce; the data are never
    gathered onto one device. The evaluation points are processed in batches of batch_size to
    bound the intermediate memory at batch_size * (local shard size).

    Args:
        data: 1D array of shape (n,), with any sharding.
        num_point: Number of evaluation points.
        batch_size: Number of evaluation points processed at once.

    Returns:
        Tuple (points, density) of arrays of shape (num_point,). The density is replicated.
    """
    if mask is None:
        n = data.shape[0]
        dmin, dmax = jnp.min(data), jnp.max(data)
        mean = jnp.mean(data)
        std = jnp.sqrt(jnp.sum(jnp.square(data - mean)) / (n - 1))
    else:
        n = jnp.sum(mask)
        dmin = jnp.min(jnp.where(mask, data, jnp.inf))
        dmax = jnp.max(jnp.where(mask, data, -jnp.inf))
        mean = jnp.sum(data * mask) / n
        std = jnp.sqrt(jnp.sum(jnp.square(data - mean) * mask) / (n - 1))

    bandwidth = std * n ** (-1.0 / 5.0)

    def eval_point(x):
        z = (x - data) / bandwidth
        if mask is None:
            return jnp.sum(jnp.exp(-0.5 * jnp.square(z)))
        return jnp.sum(jnp.exp(-0.5 * jnp.square(z)) * mask)

    if scale == "linear":
        points = jnp.linspace(dmin, dmax, num_point)
    elif scale == "geom":
        points = jnp.geomspace(dmin, dmax, num_point)
    else:
        raise ValueError("Invalid scale name")
    kernel_sum = jax.lax.map(eval_point, points, batch_size=min(batch_size, num_point))
    density = kernel_sum / (n * bandwidth * jnp.sqrt(2.0 * jnp.pi))
    return points, density
