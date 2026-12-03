# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Sample-based Krylov quantum diagonalization (SKQD) of pure 2D Z2 lattice gauge theory on a
triangular lattice mapped onto IBM heavy-hex devices. Quantum sampling runs on IBM Quantum; the
classical stages (error correction, CRBM training, subspace diagonalization) run on HPC (e.g.
Miyabi, Wisteria) through Prefect + `qcsc-prefect`.

## Environment and commands

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -e .                  # add '.[gpu-cuda12]' for CuPy (dmrg_gpu)

skqd-z2lgt params.yaml               # run full Prefect workflow (or pass an existing pkgpath dir)
skqd-z2lgt params.yaml --overwrite   # replace parameters.json saved in pkgpath

pytest tests/test_dmrg_gpu.py                    # only test suite; runs on CPU
pytest tests/test_dmrg_gpu.py::test_mpo_matches_dense
```

pytest isn't in the dependency list, so install it separately if it's missing.

Sibling packages that this code depends on heavily (both are in the additional working directories):
- `heavyhex-qft` (`../heavyhex-qft`): `TriangularZ2Lattice`, `PlaquetteDual`. It's installed as a
  non-editable copy in `.venv`, so local edits there don't show up until you reinstall it.
- `rqutils` (`../rqutils`): editable install. Provides `PauliSumXZ` and other Pauli utilities.
- `qcsc-prefect` (`../qcsc-prefect`): Prefect blocks/executor (`run_job_from_blocks`, `HPCProfileBlock`, `QiskitRuntimeConfig`).

README.md covers Prefect block setup (CommandBlock, ExecutionProfileBlock, HPCProfileBlock,
QiskitRuntimeConfig) and minimal parameter yaml.

## Workflow architecture (`skqd_z2lgt/orchestration/`)

`main.py` defines the Prefect flow `skqd_z2lgt`, which runs these stages in order:

1. `dmrg` (optional, only when `parameters.dmrg` is set): classical reference energy, written to `dmrg.h5`.
2. `sample_quantum`: builds Trotter circuits (`sample_quantum.get_trotter_circuits`) for every
   `(etype ∈ {exp, ref}, dt index, Trotter step)` and submits them in a Runtime `Batch`. Output:
   `data/raw/{etype}_dt{i}_k{step}.h5`. The chosen layout is written back into `parameters.json`.
3. `preprocess`: decodes link-state errors into syndromes and plaquette states with pymatching
   (`error_correction.decode_all`). Output: `data/reco/*.h5`.
4. `train_generators`: one conditional RBM per `(dt, step)`, trained on the `ref` data
   (`recovery/crbm.py`, `train_generator.py`). Output: `crbm/dt{i}_k{step}.h5`.
5. `diagonalize`: iterative SQD with configuration recovery (`truncation_sqd.iterative_sqd`),
   JAX-sharded over GPUs/MPI (`distributed.py`). Output: `skqd_cr.h5`. The flow sizes the node
   count from `get_expected_footprint`, and the stage resumes from snapshots.

Key design points:
- Every heavy stage is a standalone script (`preprocess.py`, `train_generator.py`, `diagonalize.py`,
  `dmrg.py`) taking `pkgpath` as its first argument. The flow launches each one as an HPC job via
  `run_job_from_blocks`. You can run them directly for debugging, e.g.
  `python -m skqd_z2lgt.orchestration.diagonalize <pkgpath> cr --single --gpus 0`.
- `pkgpath` is the single source of state. `open_output` writes `parameters.json` there on first
  run and refuses later runs whose parameters differ (`compare_models`) unless you pass `--overwrite`.
- Tasks are Prefect assets (`file://` URIs under `pkgpath`) with a cache policy keyed on task name.
  `assert_assets` invalidates a cached task if any of its output files are missing, so you
  re-run a stage by deleting its outputs.
- All file I/O goes through `orchestration/io.py`. Lattice and Hamiltonian construction from
  parameters goes through `orchestration/common.py`.
- `parameters.py` defines the pydantic models (`lgt`, `dmrg`, `circuit`, `runtime`, `crbm`, `skqd`,
  plus Prefect block names) and documents every option.
  `lgt.lattice` is `"full_156q"`, an ASCII lattice string, an `(nrow, ncol)` tuple, or a JSON path.

## Physics conventions

- Primal model: one qubit per link, `H = -Σ Z_l - K Σ_p X X X`. Charge sectors are fixed by the
  minimum-weight base link state (`utils.minimum_weight_link_state`).
- SKQD diagonalizes the dual Ising model on plaquettes (`lattice.plaquette_dual(b).make_hamiltonian(K)`).
- `dmrg_gpu/` holds the NumPy/CuPy DMRG (dual, primal-penalty, and Gauss-law-symmetric primal),
  and it replaces the Julia/ITensors path in `ising_dmrg.py` and `_julia/`. Usage is in
  `skqd_z2lgt/dmrg_gpu/README.md` and the method is in `docs/dmrg_method.md`.
  CLI: `python scripts/run_dmrg_gpu.py yaml/dmrg_gpu_conf.yaml ...`.

## Other directories

- `scripts/`: standalone studies (exact diagonalization, Krylov, gaps, CIPSI, monopole/roughening
  studies, and so on), mostly argparse CLIs.
- `pbs/`, `wisteria/`: PBS/PJM job scripts with hardcoded cluster paths.
- `yaml/`: parameter files for specific runs and backends.
- `notebooks/`, `paper_base/`: analysis and paper figures.
- `skqd_z2lgt/not_used/`: dead code, so don't extend it. Untracked `*2.py` files (`sqd2.py`,
  `recovery/train2.py`) are work in progress.
