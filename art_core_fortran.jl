#=
One ART (activation-relaxation technique) saddle search, following the Fortran
reference art_woconewer.f90, plus optional variants selected in experiment_settings.jl.

One attempt:
  1. Kick: displace the starting minimum (one atom, an atom pair, or a local shear).
  2. Find the lowest Hessian eigenmode q with a short Lanczos run started from the kick.
  3. Loop until converged (max force component < force_tolerance), aborted or out of iterations:
       - FIRE relaxation perpendicular to q (forces along q removed)
       - rebuild the Hessian; update λ1, λ2 and q with Lanczos, warm-started from the previous q
       - orient q so that it points uphill (<F,q> <= 0)
       - abort checks (λ1 ≈ 0 too long; λ2 < 0 too long)
       - phase 1 (λ1 >= eigenvalue_threshold): push along q to leave the basin
         phase 2 (λ1 <  eigenvalue_threshold): step towards the saddle (Hugo or Newton step)
  4. Return the final structure, energies and eigenvalues; write a dump and the step lengths.

Vectors: positions/forces are natoms x 3 matrices; Lanczos works on flat 3N vectors
(x1 y1 z1 x2 ...), converted with flat_to_matrix / matrix_to_flat.
Requires potential.jl (forces, energy, Hessian, neighbour list) to be loaded first.
=#

using LinearAlgebra
using SparseArrays
using Random

"""Angle (radians) between two arrays of the same shape, treated as flat vectors."""
function angle_between(v1, v2)
    @assert size(v1) == size(v2)
    c = clamp(dot(v1, v2) / (norm(v1) * norm(v2)), -1.0, 1.0)   # guard against roundoff
    return acos(c)
end

# Result of one attempt (one row of results.csv).
# Guarded because Julia cannot redefine a struct when the file is included twice.
if !isdefined(@__MODULE__, :FortranAttemptResult)
    Base.@kwdef struct FortranAttemptResult
        success::Bool                     # finished without abort or error (converged or not)
        seed::Int
        kicked_atom::Int                  # kicked atom (centre atom for :shear_volume)
        kick_dir::Vector{Float64}         # unit kick direction
        shear_partner_atom::Union{Int,Nothing} = nothing            # :shear only
        shear_normal::Union{Vector{Float64},Nothing} = nothing      # :shear_volume only
        shear_direction::Union{Vector{Float64},Nothing} = nothing   # :shear_volume only
        kick_n_displaced::Int = 1                                    # atoms the kick displaced
        initial_energy::Float64           # energy of the starting minimum
        final_energy::Float64 = NaN       # energy of the final structure (saddle if converged)
        crit_eigenvalue::Float64 = NaN    # final λ1
        second_eigenvalue::Float64 = NaN  # final λ2
        force_magnitude::Float64 = NaN    # final max force component
        mep_proximity::Float64 = NaN      # min over iterations of |<F,q>|/|F|
        iteration::Int = 0                # iterations used
        converged::Bool = false           # force criterion reached
        is_saddle::Bool = false           # final λ1 < 0
        degenerate_mode_aborted::Bool = false     # aborted: λ1 ≈ 0 for too long
        second_eigenvalue_aborted::Bool = false   # aborted: λ2 < 0 for too long
        positions::Union{Matrix{Float64},Nothing} = nothing   # final structure
        dump_file::Union{String,Nothing} = nothing
        trajectory_file::Union{String,Nothing} = nothing
        elapsed_time::Float64 = NaN       # wall-clock seconds
        error::Union{String,Nothing} = nothing   # abort reason or exception text
    end
end

# If an older definition with fewer fields survives from an earlier run in the
# same Julia session, stop now instead of failing later.
if !(:trajectory_file in fieldnames(FortranAttemptResult)) || !(:elapsed_time in fieldnames(FortranAttemptResult)) ||
   !(:shear_partner_atom in fieldnames(FortranAttemptResult)) || !(:kick_n_displaced in fieldnames(FortranAttemptResult))
    error(
        "FortranAttemptResult is already defined in this Julia process from an earlier run, and is " *
        "missing fields this version of art_core_fortran.jl expects (trajectory_file/elapsed_time/" *
        "shear_partner_atom). Julia cannot hot-reload a changed struct definition into an already-" *
        "running process -- re-running or re-including this script in the SAME session/REPL (with " *
        "workers still alive) will not pick up the change. Fully exit Julia and start a fresh process " *
        "before running again."
    )
end

# flat 3N vector (x1 y1 z1 x2 ...) <-> natoms x 3 matrix
flat_to_matrix(v::AbstractVector) = permutedims(reshape(v, 3, :))
matrix_to_flat(M::AbstractMatrix) = vec(permutedims(M))

"""
    write_trajectory_csv(path, step_norms)

Write the length of the step taken in each iteration (norm of the 3N
displacement: push, Hugo or Newton step) as a CSV `iteration,step_norm`.
"""
function write_trajectory_csv(path, step_norms)
    open(path, "w") do io
        println(io, "iteration,step_norm")
        for (i, s) in enumerate(step_norms)
            println(io, "$i,$s")
        end
    end
end

"""
    nearest_atom(positions, box, i)

Index of the atom closest to atom `i` (minimum image); the partner of a `:shear` kick.
"""
function nearest_atom(positions, box, i)
    natoms = size(positions, 1)
    xi = positions[i, 1]; yi = positions[i, 2]; zi = positions[i, 3]
    best_j = 0
    best_r2 = Inf
    for j in 1:natoms
        j == i && continue
        dx = xi - positions[j, 1]
        dy = yi - positions[j, 2]
        dz = zi - positions[j, 3]
        dx -= box[1] * round(dx / box[1])
        dy -= box[2] * round(dy / box[2])
        dz -= box[3] * round(dz / box[3])
        r2 = dx*dx + dy*dy + dz*dz
        if r2 < best_r2
            best_r2 = r2
            best_j = j
        end
    end
    return best_j
end

"""
    shear_volume_displacement(positions, box, center, normal, direction, gamma, n_atoms, sigma)

Displacement of a local simple-shear kick (`kick_mode = :shear_volume`):

    u_i = gamma * w_i * (d_i . normal) * direction

with d_i the vector from atom `center` to atom i. This is the shear x -> x + gamma*y
in a frame where `normal` is y and `direction` is x: the two sides of the plane
through the centre move in opposite directions.
  - `n_atoms`: only the n_atoms atoms closest to the centre move; `nothing` = all.
  - `sigma`: Gaussian weight w_i = exp(-|d_i|²/(2 sigma²)); `nothing` = w_i = 1.
Returns the natoms x 3 displacement and the number of atoms displaced.

Note the two similar names: `natoms` is the number of atoms in the whole system,
`n_atoms` the size of the sheared region (SHEAR_N_ATOMS).
"""
function shear_volume_displacement(positions, box, center, normal, direction, gamma,
                                   n_atoms::Union{Int,Nothing}, sigma::Union{Float64,Nothing})
    natoms = size(positions, 1)   # all atoms in the system (not the region size n_atoms)

    # d[j, :] = vector from the centre atom to atom j (minimum image)
    d = zeros(natoms, 3)
    for j in 1:natoms, k in 1:3
        dx = positions[j, k] - positions[center, k]
        d[j, k] = dx - box[k] * round(dx / box[k])
    end
    r2 = vec(sum(d .^ 2, dims=2))   # squared distance of every atom from the centre

    # the region: the n_atoms atoms closest to the centre (centre included), or all atoms
    selected = n_atoms === nothing ? collect(1:natoms) : sortperm(r2)[1:min(n_atoms, natoms)]
    u = zeros(natoms, 3)
    for j in selected
        w = sigma === nothing ? 1.0 : exp(-r2[j] / (2 * sigma^2))
        h = d[j, 1] * normal[1] + d[j, 2] * normal[2] + d[j, 3] * normal[3]   # signed height above the plane
        u[j, :] .= gamma * w * h .* direction
    end
    return u, length(selected)
end

"""
    remove_translations!(v)

Remove the three rigid translations (all atoms moving equally in x, y or z; exact
zero modes of a periodic system) from the flat 3N vector `v`, in place: the mean
x, y and z component is subtracted from every atom.
"""
function remove_translations!(v::AbstractVector)
    for c in 1:3
        idx = c:3:length(v)
        m = sum(@view v[idx]) / length(idx)
        @views v[idx] .-= m
    end
    return v
end

"""
    lanczos_lowest_eigenvalues(H, v0; n_iter=10, project_translation=false)

Lowest two eigenvalues of the symmetric matrix `H` and the eigenvector of the
lowest, from `n_iter` Lanczos steps started from `v0` (as calc_lowest_eval in the
Fortran reference; no convergence check). Returns `(lowest_eval, second_eval, evec)`
with `evec` unit length.

Starting from the previous iteration's mode keeps the search on the same mode.
The values are Ritz values of the small Krylov space, i.e. approximations.
With `project_translation`, the rigid translations are removed from the Lanczos vectors.
"""
function lanczos_lowest_eigenvalues(H, v0::Vector{Float64}; n_iter::Int=10, project_translation::Bool=false)
    n = length(v0)
    if project_translation
        v0 = remove_translations!(copy(v0))
    end
    Q = zeros(Float64, n, n_iter)      # Lanczos vectors q_1 ... q_n_iter (columns)
    alpha = zeros(Float64, n_iter)     # diagonal of the tridiagonal matrix T
    beta  = zeros(Float64, n_iter)     # off-diagonal of T (beta[k] links q_k and q_{k+1})

    # Textbook start: beta_0 = |v0| and q_0 = 0. These two are kept outside the beta
    # and Q arrays, which is why iteration k = 1 is special below (`k == 1 ? ... : ...`):
    # it uses beta_start and q_prev = 0 where later iterations use beta[k-1] and Q[:, k-1].
    beta_start = norm(v0)
    beta_start = beta_start > 0 ? beta_start : 1.0
    q_prev = zeros(Float64, n)
    r = copy(v0)

    for k in 1:n_iter
        # normalise the residual to get the next Lanczos vector q_k
        qk = k == 1 ? r ./ beta_start : r ./ beta[k-1]
        Q[:, k] = qk

        u = H * qk   # the only use of H: one matrix-vector product per iteration

        # three-term recurrence: r = H q_k - beta_{k-1} q_{k-1} - alpha_k q_k
        # (for k = 1 the middle term is zero because q_0 = 0)
        new_r = k == 1 ? u .- beta_start .* q_prev : u .- beta[k-1] .* Q[:, k-1]
        alpha[k] = dot(qk, new_r)
        new_r = new_r .- alpha[k] .* qk
        project_translation && remove_translations!(new_r)
        bk = norm(new_r)
        # avoid division by zero if the Krylov space is exhausted; equivalent to max(bk, 1e-300)
        beta[k] = bk > 1e-300 ? bk : 1e-300
        r = new_r
    end

    # eigenpairs of the small tridiagonal matrix -> Ritz values and vectors
    T = SymTridiagonal(alpha, beta[1:end-1])
    decomp = eigen(T)
    order = sortperm(decomp.values)
    lowest_eval = decomp.values[order[1]]
    second_eval = decomp.values[order[2]]
    z = decomp.vectors[:, order[1]]

    evec = Q * z
    evec ./= norm(evec)

    return lowest_eval, second_eval, evec
end

"""
    relax_positions_fire(positions, data, neighbors, restriction_vector, n_iterations, box)

`n_iterations` FIRE steps with the force component along `restriction_vector`
(natoms x 3, unit norm) removed, so the structure relaxes only perpendicular to
the eigenmode. `fire` holds the FIRE parameters (the FIRE_* settings of
experiment_settings.jl, the same values as relax_positions in the Fortran reference).
FIRE restarts from zero velocity on every call. Modifies and returns `positions`.
"""
function relax_positions_fire(positions, data, neighbors, restriction_vector, n_iterations, box, fire)
    natoms = size(positions, 1)

    # FIRE parameters (time step, step-size growth/shrink, velocity mixing)
    delta_t = fire.delta_t           # changes during the relaxation
    delta_t_max = fire.delta_t_max
    mass_const = fire.mass
    n_min = fire.n_min
    f_inc = fire.f_inc
    f_dec = fire.f_dec
    alpha_start = fire.alpha_start
    alpha = alpha_start              # changes during the relaxation
    f_alpha = fire.f_alpha
    nsteps_since_p_neg = 0           # consecutive downhill steps

    # preallocated work arrays
    velocities = zeros(natoms, 3)
    forces = zeros(natoms, 3)
    last_forces = zeros(natoms, 3)

    force!(forces, positions, data, neighbors)
    perpendicular_forces!(forces, restriction_vector)

    for _ in 1:n_iterations
        # velocity-Verlet step with the projected forces
        h_parameter = delta_t^2 / (2.0 * mass_const)

        @. positions += velocities * delta_t + forces * h_parameter
        last_forces .= forces
        force!(forces, positions, data, neighbors)
        perpendicular_forces!(forces, restriction_vector)

        @. velocities += (last_forces + forces) * (h_parameter / delta_t)

        # FIRE: mix velocity towards the force direction; adapt the time step
        p = dot(forces, velocities)
        v_norm = norm(velocities)
        @. velocities = (1.0 - alpha) * velocities + alpha * forces * v_norm

        if p > 0
            nsteps_since_p_neg += 1
            if nsteps_since_p_neg > n_min
                delta_t = min(delta_t * f_inc, delta_t_max)
                alpha *= f_alpha
            end
        else
            # moving uphill: stop, shrink the time step
            nsteps_since_p_neg = 0
            delta_t *= f_dec
            velocities .= 0.0
            alpha = alpha_start
        end
    end

    return positions
end

"""
    run_art_attempt_fortran(seed, positions0, data, pairs_static, box; settings...)

One ART saddle search from the minimum `positions0`, with the kick drawn from
random seed `seed` (see the header of this file for the steps). The keyword
arguments are the settings of experiment_settings.jl in lower case.
`pairs_static` is a fixed neighbour list of the starting minimum, used throughout.
Returns a FortranAttemptResult; an exception is caught and returned in its `error` field.
"""
function run_art_attempt_fortran(
    seed::Int,
    positions0::Matrix{Float64},
    data,
    pairs_static::Matrix{Int},
    box;
    dump_file::Union{String,Nothing} = nothing,
    trajectory_file::Union{String,Nothing} = nothing,
    max_iterations::Int = 200,
    eigenvalue_threshold::Float64 = -3.0,
    delta_x_max::Float64 = 0.125,
    delta_lm::Float64 = 0.025,
    force_tolerance::Float64 = 1e-3,
    zero_eigenvalue_threshold::Float64 = 0.1,
    max_zero_eigenvalue_threshold_number::Int = 10,
    max_consecutive_second_eig_negative::Int = 5,
    kick_magnitude::Float64 = 0.15,
    starting_fire_iterations::Int = 5,
    lanczos_iterations::Int = 10,
    trust_region_eps::Union{Float64,Nothing} = nothing,
    kick_mode::Symbol = :single,
    shear_gamma::Float64 = 0.1,
    shear_n_atoms::Union{Int,Nothing} = 20,
    shear_sigma::Union{Float64,Nothing} = nothing,
    freeze_push_direction::Bool = false,
    newton_step_mode::Symbol = :formula,
    newton_fixed_step_fraction::Float64 = 0.1,
    overshoot_angle_deg::Float64 = 150.0,
    overshoot_shrink_factor::Float64 = 0.5,
    search_mode::Symbol = :fortran,
    hugo_gamma::Float64 = 1.0,
    hugo_eps::Float64 = 0.1,
    hugo_alpha_max::Float64 = 0.1,
    hugo_equation::Int = 5,
    hugo_fire_iterations::Int = 0,
    push_step_mode::Symbol = :fixed,
    push_eps::Float64 = 0.1,
    push_min::Float64 = 0.025,
    push_max::Float64 = 0.1,
    trace::Bool = false,   # print per-iteration diagnostics
    project_translation::Bool = false,
    hugo_fire_escalate::Bool = false,
    # first Lanczos call after the kick: iterations (nothing = lanczos_iterations)
    # and start vector (nothing = the kick)
    first_lanczos_iterations::Union{Int,Nothing} = nothing,
    initial_lanczos_vector::Union{Vector{Float64},Nothing} = nothing,
    # FIRE parameters (delta_t, delta_t_max, mass, n_min, f_inc, f_dec, alpha_start, f_alpha);
    # no default: they come from the FIRE_* settings of experiment_settings.jl
    fire_parameters::NamedTuple,
)
    t_start = time()

    kick_mode in (:single, :shear, :shear_volume) || error(
        "kick_mode must be :single, :shear or :shear_volume, got :$kick_mode"
    )
    newton_step_mode in (:formula, :fixed_overshoot) || error(
        "newton_step_mode must be :formula or :fixed_overshoot, got :$newton_step_mode"
    )
    search_mode in (:fortran, :hugo) || error("search_mode must be :fortran or :hugo, got :$search_mode")
    push_step_mode in (:fixed, :trust) || error("push_step_mode must be :fixed or :trust, got :$push_step_mode")
    hugo_equation in (4, 5) || error("hugo_equation must be 4 or 5, got $hugo_equation")

    # ---------------- kick ----------------
    # The kick is the small random displacement that starts the attempt; the seed fixes it.
    # All three kick modes are handled in this section and the `try` block below.
    # What the rest of the attempt uses from it:
    #   positions   the kicked structure, where the search starts
    #   evec        unit vector along the kick, the start vector of the first Lanczos call
    # Only written to the result (results.csv), not used by the search:
    #   kicked_atom, kick_dir, shear_partner_atom, kick_info (shear plane, atoms displaced)
    # The random numbers are always drawn in the same order (atom, direction, then the
    # shear plane for :shear_volume), so a seed gives the same kicked atom in every mode.
    rng = MersenneTwister(seed)
    natoms = data["natoms"]

    initial_energy = compute_energy(positions0, data["cid"], box, epsilon_table, sigma_table, pairs_static)

    kicked_atom = rand(rng, 1:natoms)
    kick_dir = rand(rng, 3) .- 0.5
    kick_dir ./= norm(kick_dir)

    # :shear: the nearest neighbour moves the same distance in the opposite direction
    shear_partner_atom = kick_mode == :shear ? nearest_atom(positions0, box, kicked_atom) : nothing

    # :shear_volume: kicked_atom is the centre; random shear-plane normal and an
    # in-plane shear direction (drawn after the values above, which are always drawn)
    shear_normal = nothing
    shear_direction = nothing
    kick_n_displaced = kick_mode == :single ? 1 : 2
    if kick_mode == :shear_volume
        shear_normal = normalize(randn(rng, 3))
        t = randn(rng, 3)
        t .-= dot(t, shear_normal) .* shear_normal
        shear_direction = normalize(t)
    end
    kick_info = (; shear_normal, shear_direction, kick_n_displaced)

    iteration = 0

    try
        # kick vector: unit direction on the kicked atom (and opposite on the :shear partner)
        evec = zeros(3 * natoms)
        evec[3*(kicked_atom-1)+1] = kick_dir[1]
        evec[3*(kicked_atom-1)+2] = kick_dir[2]
        evec[3*(kicked_atom-1)+3] = kick_dir[3]

        if shear_partner_atom !== nothing
            evec[3*(shear_partner_atom-1)+1] = -kick_dir[1]
            evec[3*(shear_partner_atom-1)+2] = -kick_dir[2]
            evec[3*(shear_partner_atom-1)+3] = -kick_dir[3]
        end

        # every kicked atom moves by kick_magnitude
        positions = positions0 .+ kick_magnitude .* flat_to_matrix(evec)

        if kick_mode == :shear_volume
            # replaces the kick above; the Lanczos start vector is the normalized shear
            u, n_disp = shear_volume_displacement(positions0, box, kicked_atom, shear_normal,
                                                  shear_direction, shear_gamma, shear_n_atoms, shear_sigma)
            kick_info = (; shear_normal, shear_direction, kick_n_displaced = n_disp)
            positions = positions0 .+ u
            evec = matrix_to_flat(u)
            nu = norm(evec)
            nu > 0 || error("shear_volume kick produced a zero displacement")
            evec ./= nu
        end

        # ---------------- initial eigenmode ----------------
        H = build_hessian_fast(positions, data, pairs_static)
        v_first = initial_lanczos_vector === nothing ? evec : copy(initial_lanczos_vector)
        n_first = first_lanczos_iterations === nothing ? lanczos_iterations : first_lanczos_iterations
        lowest_eval, second_eval, evec = lanczos_lowest_eigenvalues(H, v_first; n_iter=n_first, project_translation)

        # freeze_push_direction: phase-1 pushes use this first mode until phase 2 is reached
        frozen_push_evec = copy(evec)
        in_push_phase = true

        # :fixed_overshoot state (NaN = step not set yet)
        newton_fixed_step = NaN
        prev_newton_evec = nothing

        n_fire = starting_fire_iterations   # FIRE steps per iteration (grows in phase 2)
        last_step_hugo = false              # previous iteration took a Hugo step
        zero_eig_count = 0          # consecutive iterations with |λ1| < zero_eigenvalue_threshold
        second_eig_neg_count = 0    # consecutive iterations with λ2 < 0
        converged = false
        force_mag = Inf
        mep_proximity_min = Inf
        current_forces = zeros(natoms, 3)
        step_norms = Float64[]      # length of each step taken (written to trajectory_file)

        # ---------------- main loop ----------------
        while !converged
            iteration += 1

            # relax perpendicular to the mode (frozen push direction while that is active)
            fire_restriction = (freeze_push_direction && in_push_phase) ? frozen_push_evec : evec

            # number of FIRE steps this iteration:
            #   after a Hugo step with hugo_fire_escalate = false: the fixed hugo_fire_iterations
            #   otherwise: n_fire, which is reset to starting_fire_iterations by every phase-1
            #              push and can grow by one per phase-2 iteration (Hugo step with
            #              hugo_fire_escalate; Newton step: see the phase-2 branches below)
            n_relax = (last_step_hugo && !hugo_fire_escalate) ? hugo_fire_iterations : n_fire
            if n_relax > 0
                positions = relax_positions_fire(positions, data, pairs_static, flat_to_matrix(fire_restriction),
                                                 n_relax, box, fire_parameters)
            end

            # update the mode, warm-started from the previous one
            H = build_hessian_fast(positions, data, pairs_static)
            lowest_eval, second_eval, evec = lanczos_lowest_eigenvalues(H, evec; n_iter=lanczos_iterations, project_translation)

            force!(current_forces, positions, data, pairs_static)
            h_flat = matrix_to_flat(current_forces)
            h_norm = norm(h_flat)

            # h = force; mep_proximity = |<F,q>|/|F| (1 = force along the mode)
            h_dot_q0 = dot(h_flat, evec)
            mep_proximity = h_norm > 0 ? abs(h_dot_q0) / h_norm : 1.0
            mep_proximity_min = min(mep_proximity_min, mep_proximity)

            # orient q uphill (against the force), so steps along +q climb towards the saddle
            if h_dot_q0 > 0.0
                evec = -evec
            end

            force_mag = maximum(abs.(current_forces))

            # abort: λ1 ≈ 0 for too long (mode lost, e.g. a translation)
            if abs(lowest_eval) < zero_eigenvalue_threshold
                zero_eig_count += 1
                if zero_eig_count > max_zero_eigenvalue_threshold_number
                    energy = compute_energy(positions, data["cid"], box, epsilon_table, sigma_table, pairs_static)
                    if trajectory_file !== nothing
                        write_trajectory_csv(trajectory_file, step_norms)
                    end
                    return FortranAttemptResult(;
                        success=false, seed, kicked_atom, kick_dir, shear_partner_atom, kick_info..., initial_energy,
                        final_energy=energy, crit_eigenvalue=lowest_eval, second_eigenvalue=second_eval,
                        force_magnitude=force_mag, mep_proximity=mep_proximity_min,
                        iteration, degenerate_mode_aborted=true,
                        trajectory_file, elapsed_time=time() - t_start,
                        error="possible translational mode, aborted (|eigenvalue|<$(zero_eigenvalue_threshold) " *
                              "for >$(max_zero_eigenvalue_threshold_number) consecutive iterations)",
                    )
                end
            else
                zero_eig_count = 0
            end

            # abort: λ2 < 0 for too long (two unstable directions)
            if second_eval < 0
                second_eig_neg_count += 1
                if second_eig_neg_count > max_consecutive_second_eig_negative
                    energy = compute_energy(positions, data["cid"], box, epsilon_table, sigma_table, pairs_static)
                    if trajectory_file !== nothing
                        write_trajectory_csv(trajectory_file, step_norms)
                    end
                    return FortranAttemptResult(;
                        success=false, seed, kicked_atom, kick_dir, shear_partner_atom, kick_info..., initial_energy,
                        final_energy=energy, crit_eigenvalue=lowest_eval, second_eigenvalue=second_eval,
                        force_magnitude=force_mag, mep_proximity=mep_proximity_min,
                        iteration, second_eigenvalue_aborted=true,
                        trajectory_file, elapsed_time=time() - t_start,
                        error="second-lowest eigenvalue stayed negative for >$(max_consecutive_second_eig_negative) " *
                              "consecutive iterations (currently $(second_eval)) -- sustained 2+ unstable " *
                              "directions, the eventual saddle may not be adjacent to the starting minimum",
                    )
                end
            else
                second_eig_neg_count = 0
            end

            evec_matrix = flat_to_matrix(evec)

            # optional diagnostics, one line per iteration:
            #   l0, l1 = λ1, λ2;  |h| = norm of the force;  maxF = largest force component;
            #   h.q0 = <F,q> (<= 0 after the orientation above);  nfire = current n_fire
            if trace
                println(
                    "it=$iteration",
                    " l0=$(round(lowest_eval, sigdigits=4))",
                    " l1=$(round(second_eval, sigdigits=4))",
                    " |h|=$(round(h_norm, sigdigits=4))",
                    " maxF=$(round(force_mag, sigdigits=4))",
                    " h.q0=$(round(dot(h_flat, evec), sigdigits=4))",
                    " nfire=$n_fire",
                )
            end

            # converged: stop before stepping, so the result is the structure just evaluated
            if force_mag < force_tolerance
                converged = true
                break
            end

            last_step_hugo = false
            if search_mode == :hugo && lowest_eval < eigenvalue_threshold
                # phase 2, Hugo step: along g = F - (1+gamma)<F,q>q (downhill perpendicular
                # to q, uphill along q), length alpha from the curvature along g
                in_push_phase = false
                last_step_hugo = true
                hugo_fire_escalate && (n_fire += 1)   # one more FIRE step next iteration
                g = h_flat .- (1.0 + hugo_gamma) * dot(h_flat, evec) .* evec
                g_norm = norm(g)
                if g_norm > 0
                    ghat = g ./ g_norm
                    curv = dot(ghat, H * ghat)           # curvature along g, <ĝ,Hĝ>
                    num = hugo_equation == 5 ? h_norm : abs(dot(ghat, h_flat))
                    alpha = abs(curv) > 0 ? min(2.0 * hugo_eps * num / abs(curv), hugo_alpha_max) : hugo_alpha_max
                    trace && println("    hugo: curv=$(round(curv,sigdigits=4)) alpha=$(round(alpha,sigdigits=4))")
                    push!(step_norms, alpha)
                    positions = positions .+ alpha .* flat_to_matrix(ghat)
                else
                    push!(step_norms, 0.0)
                end
            elseif lowest_eval < eigenvalue_threshold
                # phase 2, Newton step along q
                in_push_phase = false

                if newton_step_mode == :formula
                    # Newton step to the maximum along q
                    delta_x = dot(h_flat, evec) / lowest_eval

                    if trust_region_eps === nothing
                        # cap at delta_x_max (delta_x >= 0 here since q points uphill);
                        # an uncapped step means one more FIRE step next iteration
                        if abs(delta_x) > delta_x_max
                            delta_x = delta_x_max
                        else
                            n_fire += 1
                        end
                    else
                        # trust-region cap 2 eps |F|/|λ1|, never above delta_x_max
                        cap = min(2.0 * trust_region_eps * h_norm / abs(lowest_eval), delta_x_max)
                        if abs(delta_x) > cap
                            delta_x = delta_x > 0 ? cap : -cap
                        else
                            n_fire += 1
                        end
                    end
                else   # :fixed_overshoot: constant step, shrunk when q flips (overshoot)
                    if isnan(newton_fixed_step)
                        newton_fixed_step = newton_fixed_step_fraction * delta_lm
                    elseif prev_newton_evec !== nothing &&
                           rad2deg(angle_between(prev_newton_evec, evec)) >= overshoot_angle_deg
                        newton_fixed_step *= overshoot_shrink_factor
                    end
                    prev_newton_evec = copy(evec)
                    n_fire += 1
                    delta_x = newton_fixed_step
                end

                push!(step_norms, abs(delta_x))
                positions = positions .+ delta_x .* evec_matrix
            else
                # phase 1: push along q (or the frozen first mode) to leave the basin
                n_fire = starting_fire_iterations
                push_vector = (freeze_push_direction && in_push_phase) ? flat_to_matrix(frozen_push_evec) : evec_matrix
                push_len = delta_lm
                if push_step_mode == :trust
                    # long where the curvature |λ1| is small, bounded by push_min/push_max
                    push_len = clamp(2.0 * push_eps * h_norm / max(abs(lowest_eval), 1e-12), push_min, push_max)
                end
                push!(step_norms, push_len)
                positions = positions .+ push_len .* push_vector
            end

            if iteration > max_iterations
                break
            end
        end

        # ---------------- result ----------------
        # success = not aborted (as in the Fortran reference); `converged` tells whether
        # the force criterion was met, `is_saddle` whether λ1 < 0
        energy = compute_energy(positions, data["cid"], box, epsilon_table, sigma_table, pairs_static)
        is_saddle = lowest_eval < 0
        success = true

        if dump_file !== nothing
            open(dump_file, "w") do io end   # truncate, then append the final frame
            write_lammps_frame(
                dump_file, iteration, positions, data["id"], data["cid"],
                (data["lx"], data["ly"], data["lz"]), flat_to_matrix(evec)
            )
        end
        if trajectory_file !== nothing
            write_trajectory_csv(trajectory_file, step_norms)
        end

        return FortranAttemptResult(;
            success, seed, kicked_atom, kick_dir, shear_partner_atom, kick_info..., initial_energy,
            final_energy=energy, crit_eigenvalue=lowest_eval, second_eigenvalue=second_eval,
            force_magnitude=force_mag, mep_proximity=mep_proximity_min,
            iteration, converged, is_saddle,
            positions,
            dump_file,
            trajectory_file, elapsed_time=time() - t_start,
        )

    catch e
        # any exception ends only this attempt
        return FortranAttemptResult(;
            success=false, seed, kicked_atom, kick_dir, shear_partner_atom, kick_info..., initial_energy,
            iteration, elapsed_time=time() - t_start,
            error="[iteration=$(iteration)] " * sprint(showerror, e),
        )
    end
end
