# A-Trust-Region-Activation-Relaxation-Technique-for-Saddle-Point-Searches-in-a-Model-Glas

# ART_final

A minimal, self-contained Julia ART (activation-relaxation technique) run for the binary Lennard-Jones system: 500 atoms, box L = 7.2994, energies in ε. It contains only what a run needs: no validation or post-processing.

## Background
This code was written for the master's thesis *A Trust-Region Activation-Relaxation Technique for Saddle-Point Searches in a Model Glas* (Yanik Jakob, ETH Zürich, 2026). The thesis explains the method, the settings and the results in detail.
Contact: [Yanik Jakob, yanikjakob@outlook.de].

## Terms used in the code
- **Attempt**: one independent saddle search from the starting minimum. A run consists of many attempts.
- **Kick**: the small random displacement of a few atoms that starts an attempt. Each attempt has its own random seed, which decides the kick, so a seed always reproduces the same attempt.
- **Lowest mode**: the eigenvector of the Hessian with the lowest eigenvalue λ1, i.e. the softest direction. It is estimated with the **Lanczos** method.
- **Phase 1 / phase 2**: before / after λ1 drops below `EIGENVALUE_THRESHOLD`. Phase 1 pushes the system out of the starting basin along the lowest mode; phase 2 converges onto the saddle point.
- **FIRE**: the energy minimiser used to relax the structure perpendicular to the lowest mode.
- **Hugo step / Newton step**: the two kinds of phase-2 step (`SEARCH_MODE = :hugo` or `:fortran`).
- **Fortran reference**: `art_woconewer.f90`, the original Fortran ART code this Julia version follows.

## Run
```bash
julia run_parallel_fortran.jl
```
It can be started from any folder (e.g. `julia path/to/ART_final/run_parallel_fortran.jl`): every path is relative to the code folder, so it should run on Linux, macOS and Windows.
Tested with Julia 1.12 on Linux. It needs only the standard libraries: Distributed, Dates, Printf, LinearAlgebra, DelimitedFiles, SparseArrays and Random.

## Files
| File | Role |
|---|---|
| `run_parallel_fortran.jl` | The driver: starts the workers, hands out attempts and writes the output |
| `experiment_settings.jl` | **All settings. This is the only file to edit.** |
| `art_core_fortran.jl` | The ART algorithm for a single attempt (`run_art_attempt_fortran`) |
| `potential.jl` | LJ forces and energy; loads the three files below |
| `lammps_and_document.jl`, `neighbor_pairs.jl`, `Hessian.jl` | Input reading and dump writing, neighbour list, Hessian |
| `config_small_relaxed.lammps` | The relaxed starting minimum |

## Main settings (`experiment_settings.jl`)
- `TARGET_ATTEMPTS`: the number of attempts. Set it to `nothing` to run until `TARGET_SUCCESSES` successes are reached instead.
- `LJ_EPSILON`, `LJ_SIGMA`, `LJ_CUTOFF`: the binary LJ potential (2×2 tables for atom types A, B; cutoff in σ).
- `RUN_SEED`: picks the set of kicks. Runs with different seeds never share a kick.
- `N_WORKERS`: the number of parallel processes.
- `MAX_ITERATIONS`: the iteration limit per attempt. The 40k-attempt set used 300.
- `SEARCH_MODE`, the `HUGO_*` settings, `EIGENVALUE_THRESHOLD` and `KICK_*`: the algorithm settings, documented inline in the file.

Phase 1 means the lowest eigenvalue λ1 ≥ `EIGENVALUE_THRESHOLD`; phase 2 means λ1 < `EIGENVALUE_THRESHOLD`. The threshold is signed (default −1.0).

## Output
Each run writes a new folder `runs/run_<yyyymmdd_HHMMSS>/` inside the code folder. It holds:
- `results.csv`: one row per attempt;
- `dumps/` and `trajectories/`: one dump and one trajectory file per attempt;
- `pairwise_rmsd.csv`: the structural RMSD between all pairs of successful saddles;
- a copy of the `experiment_settings.jl` the run used.


## Larger Systems
the neighbor list is calculated once at the start with cutoff=rc+1. This works well for smaller systems as memory is not a problem
For a larger system, this likely needs to be changed. Calculate the neighbor list every n iterations but use cutoff=rc+0.2. 
The Hessian build allocates 36 values per neighbor pair. For the intermediate system (13'500 atoms) that is roughly 1.4 GB of memory. 
