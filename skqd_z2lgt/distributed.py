"""Subroutines to set up multi-GPU / multi-host mesh and shardings."""

import logging
import os
import string

import h5py
import jax
import numpy as np
from jax.experimental.mesh_utils import create_hybrid_device_mesh
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

LOG = logging.getLogger(__name__)


def parse_gpus(gpus: str | list | None, astype=str):
    if astype is str and isinstance(gpus, list):
        return ",".join(f"{d}" for d in gpus)
    if astype is list and isinstance(gpus, str):
        return list(map(int, gpus.split(",")))
    return gpus


def distributed_initialize(mpi: bool | str = False, gpus: str | list[int] | None = None):
    """Call distributed.initialize() or set CUDA_VISIBLE_DEVICES."""
    if mpi:
        from mpi4py import MPI

        if mpi == "local":
            comm = MPI.COMM_WORLD
            # Split the communicator by shared memory / node
            local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
            # Get the local rank of the process within its node
            local_rank = local_comm.Get_rank()
            # Free the local communicator resources
            local_comm.Free()
            if gpus:
                gpus = parse_gpus(gpus, astype=list)
                local_device_ids = [gpus[local_rank % len(gpus)]]
            else:
                # We assume one process per GPU is created
                local_device_ids = [local_rank]
            jax.distributed.initialize(
                "localhost:10000",
                comm.Get_size(),
                comm.Get_rank(),
                local_device_ids=local_device_ids,
            )
            LOG.info("Process %d uses GPU %d", jax.process_index(), local_device_ids[0])
        else:
            jax.distributed.initialize(
                cluster_detection_method="mpi4py", local_device_ids=parse_gpus(gpus, astype=list)
            )

        if jax.process_index() == 0:
            LOG.info("All device slices: %s", [d.slice_index for d in jax.devices()])

    elif gpus:
        LOG.info("Parallelizing over %s", gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = parse_gpus(gpus)


def direct_sharding(mpi: bool | str = False, gpus: str | list = None, set_mesh: bool = True):
    """Return a NamedSharding over a mesh with shape (NGPU,)."""
    distributed_initialize(mpi, gpus)

    if (ndev := jax.device_count()) == 1:
        return None

    axis_names = ("x", "y")

    if mpi:
        unique_slices = set(getattr(d, "slice_index", 0) for d in jax.devices())
        num_slices = len(unique_slices)
        ndev_per_slice = ndev // num_slices
        inner_mesh_shape = (1, ndev_per_slice)
        outer_mesh_shape = (num_slices, 1)
        if jax.process_index() == 0:
            LOG.info(
                "Inner mesh shape: %s, outer mesh shape: %s", inner_mesh_shape, outer_mesh_shape
            )
        mesh = Mesh(
            create_hybrid_device_mesh(inner_mesh_shape, outer_mesh_shape),
            axis_names=axis_names,
            axis_types=(AxisType.Explicit,) * 2,
        )
    else:
        mesh = jax.make_mesh((ndev, 1), axis_names, axis_types=(AxisType.Explicit,) * 2)
    if set_mesh:
        jax.set_mesh(mesh)
    return NamedSharding(mesh, PartitionSpec(axis_names))


def qubit_sharding(mpi: bool | str = False, gpus: str | list = None, set_mesh: bool = True):
    """Return a NamedSharding over a mesh with shape (2,)*(log2 NGPU)."""
    distributed_initialize(mpi, gpus)

    if (ndev := jax.device_count()) == 1:
        return None

    nax = np.log2(ndev).astype(int)
    if 2**nax != ndev:
        raise ValueError("Invalid ndev")
    axis_names = tuple(string.ascii_lowercase[:nax])
    if mpi:
        unique_slices = set(getattr(d, "slice_index", 0) for d in jax.devices())
        num_slices = len(unique_slices)
        ndev_per_slice = ndev // num_slices
        nax_per_slice = np.log2(ndev_per_slice).astype(int)
        if 2**nax_per_slice != ndev_per_slice:
            raise ValueError("Invalid ndev_per_slice")
        inner_mesh_shape = (1,) * (nax - nax_per_slice) + (2,) * nax_per_slice
        outer_mesh_shape = (2,) * (nax - nax_per_slice) + (1,) * nax_per_slice
        if jax.process_index() == 0:
            LOG.info(
                "Inner mesh shape: %s, outer mesh shape: %s", inner_mesh_shape, outer_mesh_shape
            )
        mesh = Mesh(
            create_hybrid_device_mesh(inner_mesh_shape, outer_mesh_shape),
            axis_names=axis_names,
            axis_types=(AxisType.Explicit,) * nax,
        )
    else:
        mesh = jax.make_mesh((2,) * nax, axis_names, axis_types=(AxisType.Explicit,) * nax)
    if set_mesh:
        jax.set_mesh(mesh)
    return NamedSharding(mesh, PartitionSpec(axis_names))


def save_distributed_array(
    out_path: str,
    dataset_name: str,
    array: jax.Array,
    lengths: jax.Array | None = None,
    outer_index: tuple[int, ...] = (),
):
    """Save a multi-device array to HDF5 directly from each process.

    When lengths is provided, the array is assumed to be sharded across axis 0.
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD

    if (proc_id := jax.process_index()) != 0:
        comm.recv(source=proc_id - 1, tag=11)

    if lengths is None:
        len_total = array.shape[0]
    else:
        endpoints = np.pad(np.cumsum(lengths), (1, 0))
        len_total = endpoints[-1]
        shard_idx_start = jax.device_count() // jax.process_count() * proc_id

    with h5py.File(out_path, "a", libver="latest") as out:
        if proc_id == 0 and dataset_name not in out:
            out.create_dataset(
                dataset_name, shape=(len_total,) + array.shape[1:], dtype=array.dtype
            )
        for ishard, shard in enumerate(array.addressable_shards):
            if lengths is None:
                index = outer_index + shard.index
                data = shard.data
            else:
                shard_idx = shard_idx_start + ishard
                index = outer_index + (slice(endpoints[shard_idx], endpoints[shard_idx + 1]),)
                data = shard.data[: lengths[shard_idx]]

            out[dataset_name][index] = data

    if proc_id < jax.process_count() - 1:
        comm.send(1, dest=proc_id + 1, tag=11)
    if jax.process_count() > 1:
        # Block until the last process broadcasts
        comm.bcast(1, root=jax.process_count() - 1)
