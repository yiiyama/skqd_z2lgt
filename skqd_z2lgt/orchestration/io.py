"""Input / output operations."""

import logging
import os
from pathlib import Path
from typing import Optional

import h5py
import jax
import numpy as np
from numpy.typing import NDArray
from qiskit.primitives import BitArray
from scipy.sparse import csr_array

from skqd_z2lgt.distributed import save_distributed_array
from skqd_z2lgt.orchestration.common import make_lattice
from skqd_z2lgt.orchestration.parameters import Parameters
from skqd_z2lgt.utils import read_bits, save_bits

RecoData = tuple[np.ndarray, np.ndarray]  # (syndrome, plaquette data)


def load_dmrg(parameters: Parameters, logger: Optional[logging.Logger] = None) -> float:
    path = Path(parameters.pkgpath) / "dmrg.h5"
    if os.path.exists(path):
        logger.info("DMRG result already exists in the output file.")
        with h5py.File(path, "r", libver="latest") as source:
            return source["energy"][()]


def save_dmrg(
    parameters: Parameters,
    energy: float,
    # mps_states: np.ndarray,
    # mps_probs: np.ndarray,
    logger: Optional[logging.Logger] = None,
):
    path = Path(parameters.pkgpath) / "dmrg.h5"
    with h5py.File(path, "w", libver="latest") as out:
        out.create_dataset("energy", data=energy)
        # out.create_dataset('mps_states', data=states)
        # out.create_dataset('mps_probs', data=probs)


def save_raw(
    parameters: Parameters,
    bit_array: BitArray,
    etype: str,
    idt: int,
    step: int,
    logger: Optional[logging.Logger] = None,
):
    """Save the sampled bitstrings to files."""
    logger = logger or logging.getLogger(__name__)
    logger.info("Saving raw link data %s_dt%d_k%d", etype, idt, step)
    dirpath = Path(parameters.pkgpath) / "data" / "raw"
    os.makedirs(dirpath, exist_ok=True)

    path = dirpath / f"{etype}_dt{idt}_k{step}.h5"
    with h5py.File(path, "w", libver="latest") as out:
        out.attrs["delta_t"] = parameters.circuit.dts[idt]
        dataset = out.create_dataset("link", data=bit_array.array)
        dataset.attrs["num_bits"] = bit_array.num_bits


def load_raw(
    parameters: Parameters,
    etype: Optional[str] = None,
    idt: Optional[int] = None,
    step: Optional[int] = None,
) -> (
    tuple[list[list[BitArray]], list[list[BitArray]]]
    | list[list[BitArray]]
    | list[BitArray]
    | BitArray
):
    """Load the sampled bitstrings from files."""

    def read_bit_array(et, itm, st):
        filename = Path(parameters.pkgpath) / "data" / "raw" / f"{et}_dt{itm}_k{st}.h5"
        with h5py.File(filename, "r", libver="latest") as source:
            dataset = source["link"]
            return BitArray(dataset[()], int(dataset.attrs["num_bits"]))

    def read_dt_arrays(et, itm):
        return [read_bit_array(et, itm, st) for st in parameters.circuit.sampled_steps]

    def read_et_arrays(et):
        return [read_dt_arrays(et, itm) for itm in range(len(parameters.circuit.dts))]

    if etype is None:
        return tuple(read_et_arrays(et) for et in ["exp", "ref"])
    if idt is None:
        return read_et_arrays(etype)
    if step is None:
        return read_dt_arrays(etype, idt)
    return read_bit_array(etype, idt, step)


def save_reco(
    parameters: Parameters,
    arrays: RecoData,
    etype: str,
    idt: int,
    step: int,
    logger: Optional[logging.Logger] = None,
):
    """Save syndrome and plaquette data to files."""
    logger = logger or logging.getLogger(__name__)
    logger.info("Saving reco data for etype=%s idt=%d step=%d", etype, idt, step)

    path = Path(parameters.pkgpath) / "data" / "reco" / f"{etype}_dt{idt}_k{step}.h5"
    os.makedirs(path.parent, exist_ok=True)
    with h5py.File(path, "w", libver="latest") as out:
        for name, array in zip(["syndrome", "plaq"], arrays):
            save_bits(out, name, array)


def check_reco(
    parameters: Parameters, etype: str, idt: int, step: int, logger: Optional[logging.Logger] = None
) -> bool:
    logger = logger or logging.getLogger(__name__)
    path = Path(parameters.pkgpath) / "data" / "reco" / f"{etype}_dt{idt}_k{step}.h5"
    if os.path.exists(path):
        logger.info("Reco data for etype=%s idt=%d step=%d already exists.", etype, idt, step)
        return True
    return False


def load_reco(
    parameters: Parameters,
    etype: Optional[str] = None,
    idt: Optional[int] = None,
    step: Optional[int] = None,
    idx: slice | NDArray | None = None,
) -> (
    tuple[list[list[RecoData]], list[list[RecoData]]]
    | list[list[RecoData]]
    | list[RecoData]
    | RecoData
):
    """Load syndrome and plaquette data from files."""

    def read_reco_data(et, itm, st):
        path = Path(parameters.pkgpath) / "data" / "reco" / f"{et}_dt{itm}_k{st}.h5"
        with h5py.File(path, "r", libver="latest") as source:
            return tuple(read_bits(source[name], idx=idx) for name in ["syndrome", "plaq"])

    def read_dt_data(et, itm):
        return [read_reco_data(et, itm, st) for st in parameters.circuit.sampled_steps]

    def read_et_data(et):
        return [read_dt_data(et, itm) for itm in range(len(parameters.circuit.dts))]

    if etype is None:
        return tuple(read_et_data(et) for et in ["exp", "ref"])
    if idt is None:
        return read_et_data(etype)
    if step is None:
        return read_dt_data(etype, idt)
    return read_reco_data(etype, idt, step)


def check_crbm_model(
    parameters: Parameters, idt: int, step: int, logger: Optional[logging.Logger] = None
) -> bool:
    """Check existence of a saved model without loading."""
    logger = logger or logging.getLogger(__name__)
    path = Path(parameters.pkgpath) / "crbm" / f"dt{idt}_k{step}.h5"
    if os.path.exists(path):
        logger.info(
            "CRBM model for dt=%f step=%d already exists.", parameters.circuit.dts[idt], step
        )
        return True
    return False


def load_crbm_train_records(
    parameters: Parameters,
    idt: int,
    step: int,
) -> dict[str, np.ndarray]:
    path = Path(parameters.pkgpath) / "crbm" / f"dt{idt}_k{step}.h5"
    with h5py.File(path, "r", libver="latest") as source:
        return {key: value[()] for key, value in source["records"].items()}


def check_skqd_result(
    parameters: Parameters, result_name: str, logger: Optional[logging.Logger] = None
) -> bool:
    logger = logger or logging.getLogger(__name__)
    path = Path(parameters.pkgpath) / f"{result_name}.h5"
    if os.path.exists(path):
        logger.info("SKQD result %s exists.", result_name)
        return True
    return False


def load_skqd_result(
    parameters: Parameters, mode: str
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Return the saved SKQD result."""
    path = Path(parameters.pkgpath) / f"skqd_{mode}.h5"
    with h5py.File(path, "r", libver="latest") as source:
        energies = source["energies"][()]
        subspace_dims = source["subspace_dims"][()]
    return energies, subspace_dims


def save_skqd_result(
    parameters: Parameters,
    mode: str,
    energies: np.ndarray,
    subspace_dims: np.ndarray,
):
    """Save the SKQD result to file."""
    if jax.process_index() != 0:
        return

    path = Path(parameters.pkgpath) / f"skqd_{mode}.h5"
    with h5py.File(path, "w", libver="latest") as out:
        out.create_dataset("energies", data=energies)
        out.create_dataset("subspace_dims", data=subspace_dims)


def load_skqd_eigvec(parameters: Parameters, mode: str, packed: bool = True):
    path = Path(parameters.pkgpath) / f"skqd_eigvec_{mode}.h5"
    with h5py.File(path, "r", libver="latest") as source:
        energy = source["energy"][()]
        subspace_dim = source["subspace_dim"][()]
        if packed:
            states = source["states_p"][:subspace_dim]
        else:
            states = read_bits(source["states_p"], offset=1)[:subspace_dim]
        eigvec = source["eigvec"][:subspace_dim]
    return energy, states, eigvec


def save_skqd_eigvec(
    parameters: Parameters,
    mode: str,
    energy: np.ndarray,
    subspace_dim: jax.Array,
    states_p: jax.Array,
    num_bits: int,
    eigvec: jax.Array,
    # ham_proj: Optional[np.ndarray] = None
    logger: logging.Logger | None = None,
):
    logger = logger or logging.getLogger(__name__)
    dim_total = np.sum(subspace_dim)
    path = Path(parameters.pkgpath) / f"skqd_eigvec_{mode}.h5"
    if jax.process_index() == 0:
        with h5py.File(path, "w", libver="latest") as out:
            out.create_dataset("energy", data=energy)
            dataset = out.create_dataset(
                "states_p", shape=(dim_total, states_p.shape[1]), dtype=states_p.dtype
            )
            dataset.attrs["num_bits"] = num_bits

    # subspace_dim is a vector if states_p and eigvec are sharded
    if subspace_dim.ndim == 1:
        logger.info(
            "Process %d/%d saving states and eigvec", jax.process_index(), jax.process_count()
        )
        save_distributed_array(path, "states_p", states_p, lengths=subspace_dim)
        save_distributed_array(path, "eigvec", eigvec, lengths=subspace_dim)
    else:
        with h5py.File(path, "a", libver="latest") as out:
            out["states_p"][:dim_total] = states_p[:dim_total]
            out.create_dataset("eigvec", data=eigvec[:dim_total])

    # if ham_proj is not None:
    #     group = out.create_group('ham_proj')
    #     group.create_dataset('data', data=ham_proj.data)
    #     group.create_dataset('indices', data=ham_proj.indices)
    #     group.create_dataset('indptr', data=ham_proj.indptr)


def initialize_skqd_snapshot(
    parameters: Parameters, mode: str, backup: bool = True, logger: Optional[logging.Logger] = None
):
    """Create the snapshot file."""
    if jax.process_index() != 0:
        return

    logger = logger or logging.getLogger(__name__)
    num_plaquettes = make_lattice(parameters).num_active_plaquettes
    num_bytes = np.ceil((num_plaquettes + 1) / 8).astype(int)
    num_generators = len(parameters.circuit.dts) * len(parameters.circuit.sampled_steps)

    path = Path(parameters.pkgpath) / f"skqd_{mode}_snapshot.h5"
    if backup and os.path.exists(path):
        with h5py.File(path, "r", libver="latest") as source:
            iteration = source["iteration"][()]
        backup_path = str(path).replace(".h5", f"_iter{iteration}.h5")
        os.rename(path, backup_path)
        logger.info("Snapshot file %s exists. Renamed to %s.", path, backup_path)

    with h5py.File(path, "w", libver="latest") as out:
        out.create_dataset("iteration", data=np.array(-1, dtype=np.int32))
        out.create_dataset(
            "energies", data=np.zeros((parameters.skqd.max_iterations + 1,), dtype=np.float64)
        )
        out.create_dataset(
            "subspace_dims", data=np.zeros((parameters.skqd.max_iterations + 1,), dtype=np.int32)
        )
        out.create_dataset(
            "carryover", data=np.zeros((parameters.skqd.carryover, num_bytes), dtype=np.uint8)
        )
        out.create_dataset("generator_counts", data=np.zeros((num_generators,), dtype=np.uint32))


def load_skqd_snapshot(parameters: Parameters, mode: str):
    path = Path(parameters.pkgpath) / f"skqd_{mode}_snapshot.h5"
    with h5py.File(path, "r", libver="latest") as source:
        iteration = source["iteration"][()]
        energies = source["energies"][:]
        subspace_dims = source["subspace_dims"][:]
        carryover = source["carryover"][:]
        generator_counts = source["generator_counts"][:]

    return iteration, (energies, subspace_dims), carryover, generator_counts


def check_skqd_snapshot(parameters: Parameters, mode: str):
    path = Path(parameters.pkgpath) / f"skqd_{mode}_snapshot.h5"
    if not os.path.exists(path):
        return None

    with h5py.File(path, "r", libver="latest") as source:
        return source["iteration"][()]


def save_skqd_snapshot(
    parameters: Parameters,
    mode: str,
    iteration: int,
    history: tuple[np.ndarray, ...],
    carryover: np.ndarray,
    generator_counts: np.ndarray,
):
    if jax.process_index() != 0:
        return

    path = Path(parameters.pkgpath) / f"skqd_{mode}_snapshot.h5"
    with h5py.File(path, "a", libver="latest") as out:
        out["iteration"][()] = iteration
        out["energies"][:] = history[0]
        out["subspace_dims"][:] = history[1]
        out["carryover"][:] = carryover
        out["generator_counts"][:] = generator_counts


def load_projected_hamiltonian(source: h5py.Group):
    """Construct a CSR array from saved Hamiltonian data."""
    subgroup = source["ham_proj"]
    data = subgroup["data"][()]
    indices = subgroup["indices"][()]
    indptr = subgroup["indptr"][()]
    shape = (indptr.shape[0] - 1,) * 2
    return csr_array((data, indices, indptr), shape=shape)
