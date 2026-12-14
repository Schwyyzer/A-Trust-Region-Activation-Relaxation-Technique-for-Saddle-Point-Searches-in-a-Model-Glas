# Binary Lennard-Jones potential: forces, energy and the force projection used by ART.
# The parameters epsilon_table, sigma_table and rc come from experiment_settings.jl
# (LJ_EPSILON, LJ_SIGMA, LJ_CUTOFF); run_parallel_fortran.jl defines them as constants
# on every process before this file is loaded.
# Positions and forces are natoms x 3 matrices; pairs come from build_neighbor_pairs.
#
# Periodic boundaries: the vector between two atoms uses the minimum image convention,
#   dx -= L * round(dx / L)
# i.e. the nearest periodic copy of the other atom. These two lines are written out
# inline in every pair loop (forces, energy, Hessian, neighbour list) rather than as a
# shared function, to keep the innermost loops simple and fast.

include("lammps_and_document.jl")
include("neighbor_pairs.jl")
include("Hessian.jl")

"""
    perpendicular_forces!(forces, moves)

Remove the component of `forces` along `moves`, in place (both natoms x 3).
Used to relax perpendicular to the lowest eigenmode.
"""
function perpendicular_forces!(forces, moves)
    denom = dot(moves, moves)
    coeff = dot(forces, moves) / denom
    @. forces -= coeff * moves
    return forces
end


"""
    force!(F, positions, data, neighbors; eps_matrix=epsilon_table, sigma_matrix=sigma_table)

LJ forces F = -∇E, written into the preallocated `F` (avoids allocating in hot loops).
"""
function force!(F, positions, data, neighbors;
                 eps_matrix=epsilon_table,
                 sigma_matrix=sigma_table)

    fill!(F, 0.0)

    lx = data.lx
    ly = data.ly
    lz = data.lz

    cid = data.cid

    @inbounds for p in axes(neighbors,1)

        i = neighbors[p,1]
        j = neighbors[p,2]

        dx = positions[i,1] - positions[j,1]
        dy = positions[i,2] - positions[j,2]
        dz = positions[i,3] - positions[j,3]

        # minimum-image convention
        dx -= lx * round(dx/lx)
        dy -= ly * round(dy/ly)
        dz -= lz * round(dz/lz)

        r2 = dx*dx + dy*dy + dz*dz
        r  = sqrt(r2)

        if r <= rc && r > 0
            ti = cid[i]; tj = cid[j]
            eps = eps_matrix[ti,tj]
            sig = sigma_matrix[ti,tj]
            sig6  = sig^6
            sig12 = sig6^2
            pref = 24 * eps * (2*sig12/r2^7 - sig6/r2^4)   # -V'(r)/r

            fx = pref * dx; fy = pref * dy; fz = pref * dz
            F[i,1] += fx; F[i,2] += fy; F[i,3] += fz
            F[j,1] -= fx; F[j,2] -= fy; F[j,3] -= fz
        end
    end
    return F
end

"""
    compute_energy(positions, cid, box, eps_matrix, sigma_matrix, neighbors)

Total LJ energy, with each pair potential shifted to zero at the cutoff `rc`.
"""
function compute_energy(positions, cid, box, eps_matrix, sigma_matrix, neighbors)
    energy = 0.0

    @inbounds for p in axes(neighbors,1)

        i = neighbors[p,1]
        j = neighbors[p,2]

        dx = positions[i,1] - positions[j,1]
        dy = positions[i,2] - positions[j,2]
        dz = positions[i,3] - positions[j,3]

        dx -= box[1] * round(dx / box[1])
        dy -= box[2] * round(dy / box[2])
        dz -= box[3] * round(dz / box[3])

        r2 = dx*dx + dy*dy + dz*dz
        r = sqrt(r2)

        ti = cid[i]
        tj = cid[j]

        eps = eps_matrix[ti,tj]
        sig = sigma_matrix[ti,tj]

        if r <= rc && r > 0
            sig6  = sig^6
            sig12 = sig6^2

            # subtract V(rc) so the energy is continuous when a pair crosses the cutoff
            # (a constant per pair type: forces and Hessian are unaffected)
            sigc6 = (sig/rc)^6
            sigc12 = sigc6^2
            shift = 4 * eps * (sigc12 - sigc6)

            energy += 4 * eps * (sig12/r^12 - sig6/r^6) - shift
        end
    end

    return energy
end
