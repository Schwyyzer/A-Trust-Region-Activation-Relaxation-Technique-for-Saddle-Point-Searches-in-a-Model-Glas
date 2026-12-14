#=
Run many independent ART attempts in parallel (one attempt per worker process at a time).

  1. Read experiment_settings.jl and create the output folder (a copy of the settings goes there).
  2. Start the workers; load the potential and art_core_fortran.jl on all of them.
  3. On every worker: read the starting minimum and build one fixed neighbour list.
  4. Hand out attempts (one random seed each) until TARGET_ATTEMPTS attempts or
     TARGET_SUCCESSES successes; log every attempt to results.csv.
  5. Print a summary: diversity of the saddles found (pairwise RMSD) and their barriers.

Output per run: results.csv, dumps/ (final structure of each successful attempt),
trajectories/ (step length per iteration), pairwise_rmsd.csv, experiment_settings.jl.

Usage:  julia run_parallel_fortran.jl   (from any folder; paths are relative to this file)

Layout: this file is a script that runs from top to bottom, in the order of the steps
above. The few helper functions are defined directly before the step that uses them.
=#

using Distributed
using Dates
using Printf
using LinearAlgebra
using DelimitedFiles

# ============================================================
# Settings and output folder
# ============================================================
# Read the settings file as text, run it, and later save that same text into the output
# folder. This does the same as include(SETTINGS_PATH), but guarantees that the saved
# copy is exactly what this run used, even if the file is edited while the run goes on.
# Like include, it executes the settings file as Julia code, so that file is trusted input.
SETTINGS_PATH = joinpath(@__DIR__, "experiment_settings.jl")
SETTINGS_TEXT = read(SETTINGS_PATH, String)
include_string(Main, SETTINGS_TEXT, SETTINGS_PATH)

# one new folder per run inside this code folder, named by start time
OUTPUT_DIR = joinpath(@__DIR__, "runs", "run_$(Dates.format(now(), "yyyymmdd_HHMMSS"))")
DUMP_DIR = joinpath(OUTPUT_DIR, "dumps")
TRAJECTORY_DIR = joinpath(OUTPUT_DIR, "trajectories")
LOG_PATH = joinpath(OUTPUT_DIR, "results.csv")

mkpath(DUMP_DIR)
mkpath(TRAJECTORY_DIR)
write(joinpath(OUTPUT_DIR, "experiment_settings.jl"), SETTINGS_TEXT)

# ============================================================
# Worker setup
# ============================================================
if nprocs() == 1
    addprocs(N_WORKERS; exeflags=`--threads=1`)
end

# LJ parameters as constants on every process (fast access in the force loops).
# Constants cannot be redefined: a second run in the same Julia session must use the same values.
@everywhere begin
    if !isdefined(Main, :epsilon_table)
        const epsilon_table = $LJ_EPSILON
        const sigma_table = $LJ_SIGMA
        const rc = $LJ_CUTOFF
    elseif (epsilon_table, sigma_table, rc) != ($LJ_EPSILON, $LJ_SIGMA, $LJ_CUTOFF)
        error("LJ parameters differ from an earlier run in this Julia session; restart Julia")
    end
end

@everywhere begin
    include(joinpath($(@__DIR__), "potential.jl"))         # forces, energy, Hessian, neighbour list, file I/O
    include(joinpath($(@__DIR__), "art_core_fortran.jl"))  # run_art_attempt_fortran
    using LinearAlgebra
    BLAS.set_num_threads(1)         # parallelism comes from the worker processes
end

# copy the settings to every worker (lower-case names = keyword arguments of run_art_attempt_fortran)
@everywhere lammps_path = $LAMMPS_PATH
@everywhere max_iterations = $MAX_ITERATIONS
@everywhere eigenvalue_threshold = $EIGENVALUE_THRESHOLD
@everywhere delta_x_max = $DELTA_X_MAX
@everywhere delta_lm = $DELTA_LM
@everywhere force_tolerance = $FORCE_TOLERANCE
@everywhere zero_eigenvalue_threshold = $ZERO_EIGENVALUE_THRESHOLD
@everywhere max_zero_eigenvalue_threshold_number = $MAX_ZERO_EIGENVALUE_THRESHOLD_NUMBER
@everywhere max_consecutive_second_eig_negative = $MAX_CONSECUTIVE_SECOND_EIG_NEGATIVE
@everywhere kick_magnitude = $KICK_MAGNITUDE
@everywhere starting_fire_iterations = $STARTING_FIRE_ITERATIONS
@everywhere lanczos_iterations = $LANCZOS_ITERATIONS
@everywhere first_lanczos_iterations = $(isdefined(Main, :FIRST_LANCZOS_ITERATIONS) ? FIRST_LANCZOS_ITERATIONS : nothing)
@everywhere lanczos_start_vector = $(QuoteNode(isdefined(Main, :LANCZOS_START_VECTOR) ? LANCZOS_START_VECTOR : :kick))
@everywhere trust_region_eps = $TRUST_REGION_EPS
@everywhere kick_mode = $(QuoteNode(KICK_MODE))
@everywhere shear_gamma = $(isdefined(Main, :SHEAR_GAMMA) ? Float64(SHEAR_GAMMA) : 0.1)
@everywhere shear_n_atoms = $(isdefined(Main, :SHEAR_N_ATOMS) ? SHEAR_N_ATOMS : 20)
@everywhere shear_sigma = $(isdefined(Main, :SHEAR_SIGMA) && SHEAR_SIGMA !== nothing ? Float64(SHEAR_SIGMA) : nothing)
@everywhere freeze_push_direction = $FREEZE_PUSH_DIRECTION
@everywhere newton_step_mode = $(QuoteNode(NEWTON_STEP_MODE))
@everywhere newton_fixed_step_fraction = $NEWTON_FIXED_STEP_FRACTION
@everywhere overshoot_angle_deg = $OVERSHOOT_ANGLE_DEG
@everywhere overshoot_shrink_factor = $OVERSHOOT_SHRINK_FACTOR
@everywhere search_mode = $(QuoteNode(SEARCH_MODE))
@everywhere hugo_gamma = $HUGO_GAMMA
@everywhere hugo_eps = $HUGO_EPS
@everywhere hugo_alpha_max = $HUGO_ALPHA_MAX
@everywhere hugo_equation = $HUGO_EQUATION
@everywhere hugo_fire_escalate = $HUGO_FIRE_ESCALATE
@everywhere hugo_fire_iterations = $HUGO_FIRE_ITERATIONS
@everywhere project_translation = $PROJECT_TRANSLATION
@everywhere push_step_mode = $(QuoteNode(PUSH_STEP_MODE))
@everywhere push_eps = $PUSH_EPS
@everywhere push_min = $PUSH_MIN
@everywhere push_max = $PUSH_MAX
# the FIRE_* settings as one group
@everywhere fire_parameters = $((
    delta_t = FIRE_DELTA_T,
    delta_t_max = FIRE_DELTA_T_MAX,
    mass = FIRE_MASS,
    n_min = FIRE_N_MIN,
    f_inc = FIRE_F_INC,
    f_dec = FIRE_F_DEC,
    alpha_start = FIRE_ALPHA_START,
    f_alpha = FIRE_F_ALPHA,
))
# per-worker setup: starting minimum, neighbour list, and the attempt function
@everywhere begin
    data = parse_lammps_data(lammps_path)
    positions0 = hcat(data["x"], data["y"], data["z"])
    box = (data["lx"], data["ly"], data["lz"])

    # Fixed neighbour list of the starting minimum: all pairs within rc + 1.0
    # (build_neighbor_pairs adds another 0.5). Never rebuilt, as in the Fortran
    # reference; forces, energy and Hessian ignore pairs beyond rc.
    pairs_static = build_neighbor_pairs(positions0, rc + 0.5, box)

    # :minimum_mode: start vector of the first Lanczos call = lowest non-translational
    # eigenvector of the starting minimum (exact diagonalization, once per worker)
    initial_lanczos_vector = if lanczos_start_vector == :kick
        nothing
    elseif lanczos_start_vector == :minimum_mode
        F0 = eigen(Symmetric(Matrix(build_hessian_fast(positions0, data, pairs_static))))
        keep = sortperm(abs.(F0.values))[4:end]          # drop the 3 translational zero modes
        j0 = keep[argmin(F0.values[keep])]
        Vector{Float64}(F0.vectors[:, j0])
    else
        error("LANCZOS_START_VECTOR must be :kick or :minimum_mode, got :$lanczos_start_vector")
    end

    # one attempt with all settings passed on
    function attempt_wrapper(seed::Int, dump_path::String, trajectory_path::String)
        run_art_attempt_fortran(
            seed, positions0, data, pairs_static, box;
            dump_file = dump_path,
            trajectory_file = trajectory_path,
            max_iterations = max_iterations,
            eigenvalue_threshold = eigenvalue_threshold,
            delta_x_max = delta_x_max,
            delta_lm = delta_lm,
            force_tolerance = force_tolerance,
            zero_eigenvalue_threshold = zero_eigenvalue_threshold,
            max_zero_eigenvalue_threshold_number = max_zero_eigenvalue_threshold_number,
            max_consecutive_second_eig_negative = max_consecutive_second_eig_negative,
            kick_magnitude = kick_magnitude,
            starting_fire_iterations = starting_fire_iterations,
            lanczos_iterations = lanczos_iterations,
            trust_region_eps = trust_region_eps,
            kick_mode = kick_mode,
            shear_gamma = shear_gamma,
            shear_n_atoms = shear_n_atoms,
            shear_sigma = shear_sigma,
            freeze_push_direction = freeze_push_direction,
            newton_step_mode = newton_step_mode,
            newton_fixed_step_fraction = newton_fixed_step_fraction,
            overshoot_angle_deg = overshoot_angle_deg,
            overshoot_shrink_factor = overshoot_shrink_factor,
            search_mode = search_mode,
            hugo_gamma = hugo_gamma,
            hugo_eps = hugo_eps,
            hugo_alpha_max = hugo_alpha_max,
            hugo_equation = hugo_equation,
            hugo_fire_escalate = hugo_fire_escalate,
            hugo_fire_iterations = hugo_fire_iterations,
            project_translation = project_translation,
            push_step_mode = push_step_mode,
            push_eps = push_eps,
            push_min = push_min,
            push_max = push_max,
            first_lanczos_iterations = first_lanczos_iterations,
            initial_lanczos_vector = initial_lanczos_vector,
            fire_parameters = fire_parameters,
        )
    end
end

println("natoms = $(data["natoms"]), box = $box, npairs(static skin list, rc=$rc) = $(size(pairs_static,1))")
println("workers = $(workers())  (each pinned to 1 thread; BLAS pinned to 1 thread)")
println("run_seed = $RUN_SEED (attempt seeds start at $(RUN_SEED * SEED_BLOCK + 1))")

# ============================================================
# Dispatch loop: keep every worker busy until the stopping criterion is met
# ============================================================
# Vector as "x;y;z" for results.csv; empty for nothing.
# `f(x) = ...` is Julia's one-line form of `function f(x) ... end`; both are ordinary functions.
vec3_field(v) = v === nothing ? "" : join(string.(round.(v, digits=6)), ";")

"""
    run_batch()

Run attempts on all workers until the stopping criterion of experiment_settings.jl is
met, writing one row of results.csv per finished attempt. Returns the successful
results, the number of guard aborts and the number of attempts.
"""
function run_batch()
    RUN_SEED >= 0 || error("RUN_SEED must be >= 0, got $RUN_SEED")
    seed_state = Ref(RUN_SEED * SEED_BLOCK + 1)   # seeds RUN_SEED*SEED_BLOCK + 1, + 2, ...
    next_seed() = (s = seed_state[]; seed_state[] += 1; s)

    # Start the next attempt on worker w.
    # Seeds cannot be handed out twice: next_seed() runs only here, on the main process,
    # and the dispatch loop below is a single task that calls dispatch! one at a time.
    # The workers only receive a seed; they never draw one.
    function dispatch!(w)
        s = next_seed()
        dump_path = joinpath(DUMP_DIR, "saddle_$(lpad(s, 6, '0')).dump")
        trajectory_path = joinpath(TRAJECTORY_DIR, "trajectory_$(lpad(s, 6, '0')).csv")
        return remotecall(attempt_wrapper, w, s, dump_path, trajectory_path)
    end

    # one running attempt per worker
    pending = Dict{Int,Future}()
    for w in workers()
        pending[w] = dispatch!(w)
    end

    successes = FortranAttemptResult[]
    guard_aborts = 0
    n_attempts = 0
    start_time = time()

    # results.csv: header now, one row per finished attempt
    log_io = open(LOG_PATH, "w")
    println(log_io,
        "seed,success,kicked_atom,shear_partner_atom,iterations,crit_eigenvalue,second_eigenvalue," *
        "converged,is_saddle,force_magnitude,mep_proximity,initial_energy,final_energy," *
        "degenerate_mode_aborted,second_eigenvalue_aborted,elapsed_time,dump_file,trajectory_file,error," *
        "kick_n_displaced,shear_normal,shear_direction"
    )
    flush(log_io)

    live_workers = Set(workers())

    # stop after TARGET_ATTEMPTS attempts, or (if that is nothing) after TARGET_SUCCESSES successes
    done() = TARGET_ATTEMPTS === nothing ? length(successes) >= TARGET_SUCCESSES : n_attempts >= TARGET_ATTEMPTS

    # poll the workers; collect finished attempts and give each worker a new one
    while !done() && !isempty(live_workers)
        for w in collect(keys(pending))
            fut = pending[w]
            if isready(fut)
                local res
                try
                    res = fetch(fut)
                catch e
                    println("worker $w appears to have died ($(sprint(showerror, e))); dropping it, continuing with the rest")
                    delete!(pending, w)
                    delete!(live_workers, w)
                    continue
                end
                n_attempts += 1

                err_field = res.error === nothing ? "" : replace(res.error, "\n" => " | ", "," => ";")
                dump_field = res.dump_file === nothing ? "" : res.dump_file
                trajectory_field = res.trajectory_file === nothing ? "" : res.trajectory_file
                shear_partner_field = res.shear_partner_atom === nothing ? "" : res.shear_partner_atom
                println(log_io,
                    "$(res.seed),$(res.success),$(res.kicked_atom),$shear_partner_field,$(res.iteration)," *
                    "$(res.crit_eigenvalue),$(res.second_eigenvalue),$(res.converged),$(res.is_saddle)," *
                    "$(res.force_magnitude),$(res.mep_proximity),$(res.initial_energy),$(res.final_energy)," *
                    "$(res.degenerate_mode_aborted),$(res.second_eigenvalue_aborted),$(res.elapsed_time)," *
                    "$dump_field,$trajectory_field,$err_field," *
                    "$(res.kick_n_displaced),$(vec3_field(res.shear_normal)),$(vec3_field(res.shear_direction))"
                )
                flush(log_io)

                if res.degenerate_mode_aborted || res.second_eigenvalue_aborted
                    guard_aborts += 1
                end

                progress() = TARGET_ATTEMPTS === nothing ?
                    "[$(length(successes))/$TARGET_SUCCESSES successes]" :
                    "[$n_attempts/$TARGET_ATTEMPTS attempts, $(length(successes)) successes]"

                # progress output: every success, and a status line every 20 attempts
                if res.success
                    push!(successes, res)
                    elapsed = round(time() - start_time, digits=1)
                    @printf(
                        "%s SUCCESS  seed=%-6d atom=%-5d E=%.6f  iters=%-4d  eig=%.5f  elapsed=%.1fs  attempts_so_far=%d\n",
                        progress(), res.seed, res.kicked_atom,
                        res.final_energy, res.iteration, res.crit_eigenvalue,
                        elapsed, n_attempts
                    )
                else
                    if n_attempts % 20 == 0
                        elapsed = round(time() - start_time, digits=1)
                        println("  ...$(progress()) so far, " *
                                "$guard_aborts guard aborts (degenerate-mode or second-eigenvalue), elapsed=$(elapsed)s")
                    end
                end

                if done()
                    break
                end

                pending[w] = dispatch!(w)
            end
        end
        # Short pause before checking the workers again. One attempt takes about 10-60 s
        # (around 20 s on average for the 500-atom system), so polling every 0.05 s costs
        # the main process almost nothing and leaves a finished worker idle for at most 0.05 s.
        sleep(0.05)
    end

    close(log_io)
    rmprocs(workers())   # also stops attempts still running

    return successes, guard_aborts, n_attempts
end

successes, guard_aborts, n_attempts = run_batch()

# ============================================================
# Summaries
# ============================================================
"""
    print_diversity_summary(successes, n_attempts, guard_aborts)

How different the saddles are: pairwise RMSD of their displacements from the start
(minimum image, centre of mass removed) and the number of distinct energies.
Writes the full RMSD matrix to pairwise_rmsd.csv.
"""
function print_diversity_summary(successes, n_attempts, guard_aborts)
    n = length(successes)
    println("\n=== Done: $n saddle points found after $n_attempts attempts " *
            "($guard_aborts guard aborts: degenerate-mode or second-eigenvalue) ===")
    println("full per-attempt log: $LOG_PATH")

    if n < 2
        println("fewer than 2 successes -- not enough to compare diversity.")
        return
    end

    box_vec = [data["lx"] data["ly"] data["lz"]]

    disps = Vector{Matrix{Float64}}(undef, n)
    for k in 1:n
        dr = successes[k].positions .- positions0
        dr .-= box_vec .* round.(dr ./ box_vec)
        dr .-= sum(dr, dims=1) ./ size(dr, 1)
        disps[k] = dr
    end

    rmsd = zeros(n, n)
    for a in 1:n, b in 1:n
        d = disps[a] .- disps[b]
        rmsd[a, b] = sqrt(sum(d .^ 2) / size(d, 1))
    end

    energies = [s.final_energy for s in successes]
    n_energy_clusters = length(unique(round.(energies, digits=4)))

    offdiag = [rmsd[a, b] for a in 1:n for b in 1:n if a != b]

    println("distinct final-energy clusters (rounded to 1e-4): $n_energy_clusters out of $n successes")
    println("pairwise structural RMSD (COM-removed, minimum-image):")
    println("  min  = ", minimum(offdiag))
    println("  max  = ", maximum(offdiag))
    println("  mean = ", sum(offdiag) / length(offdiag))

    rmsd_path = joinpath(OUTPUT_DIR, "pairwise_rmsd.csv")
    writedlm(rmsd_path, rmsd, ',')
    println("full pairwise RMSD matrix: $rmsd_path")
end

"""
    print_barrier_summary(successes)

Barrier E_saddle - E_start of every success, sorted, with min/max/mean.
"""
function print_barrier_summary(successes)
    n = length(successes)
    println("\n=== Barrier energies of all saddle points found ($n) ===")
    if n == 0
        println("no successes -- nothing to report.")
        return
    end

    barriers = [(s.seed, s.final_energy - s.initial_energy) for s in successes]
    sort!(barriers, by = x -> x[2])

    for (seed, barrier) in barriers
        @printf("  seed=%-6d barrier = %.6f\n", seed, barrier)
    end

    vals = [b for (_, b) in barriers]
    @printf("\nmin barrier  = %.6f\n", minimum(vals))
    @printf("max barrier  = %.6f\n", maximum(vals))
    @printf("mean barrier = %.6f\n", sum(vals) / n)
end

print_diversity_summary(successes, n_attempts, guard_aborts)
print_barrier_summary(successes)
