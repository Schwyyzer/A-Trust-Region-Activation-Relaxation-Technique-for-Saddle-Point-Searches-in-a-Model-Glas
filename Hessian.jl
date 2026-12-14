using SparseArrays
using LinearAlgebra

"""
    build_hessian_fast(positions, data, neighbors)

Sparse 3N x 3N Hessian of the LJ potential (no mass weighting, as in the
Fortran reference). Built from triplets (row, col, value): each pair (i, j)
gives a 3x3 block K that enters H_ij and H_ji as -K and H_ii and H_jj as +K;
`sparse` sums duplicate entries. Pairs beyond the cutoff `rc` contribute nothing.
"""
function build_hessian_fast(
    positions,
    data,
    neighbors
)

    natoms = data.natoms
    cid    = data.cid

    lx = data.lx
    ly = data.ly
    lz = data.lz

    rank = 3 * natoms

    npairs = size(neighbors,1)

    n_entries = 36 * npairs   # 9 components x 4 blocks per pair

    rows = Vector{Int}(undef, n_entries)
    cols = Vector{Int}(undef, n_entries)
    vals = Vector{Float64}(undef, n_entries)

    @inbounds for p in 1:npairs

        i = neighbors[p,1]
        j = neighbors[p,2]

        dx = positions[i,1] - positions[j,1]
        dy = positions[i,2] - positions[j,2]
        dz = positions[i,3] - positions[j,3]

        dx -= lx * round(dx/lx)
        dy -= ly * round(dy/ly)
        dz -= lz * round(dz/lz)

        r2 = dx*dx + dy*dy + dz*dz
        r  = sqrt(r2)

        ti = cid[i]
        tj = cid[j]

        eps = epsilon_table[ti,tj]
        sig = sigma_table[ti,tj]

        # Out-of-range pairs still write their 36 slots (as zeros) so no entry is left undefined.
        if r <= rc && r > 0

            # srN = (σ/r)^N
            sr2  = (sig*sig)/r2
            sr6  = sr2^3
            sr12 = sr6^2

            # first and second derivative of the pair potential V(r) = 4ε[(σ/r)^12 - (σ/r)^6]:
            #   dV  = V'(r)  = -4ε [12 (σ/r)^12 - 6 (σ/r)^6] / r
            #   ddV = V''(r) =  4ε [156 (σ/r)^12 - 42 (σ/r)^6] / r²
            dV =
                -4.0*eps*(
                    12.0*sr12/r -
                    6.0*sr6/r
                )

            ddV =
                4.0*eps*(
                    12.0*13.0*sr12/r2 -
                    6.0*7.0*sr6/r2
                )

            # K_ab = V'/r δ_ab + (V'' - V'/r) r_a r_b / r²   (a, b = x, y, z)
            fn0 = dV/r          # V'/r,       the isotropic part
            fn1 = ddV - fn0     # V'' - V'/r, the part along the pair axis

            invr2 = 1.0/r2

            # the six independent components of the symmetric 3x3 block K
            xx = fn1*dx*dx*invr2 + fn0
            yy = fn1*dy*dy*invr2 + fn0
            zz = fn1*dz*dz*invr2 + fn0

            xy = fn1*dx*dy*invr2
            xz = fn1*dx*dz*invr2
            yz = fn1*dy*dz*invr2
        else
            xx = yy = zz = xy = xz = yz = 0.0
        end

        comps = (
            (1,1,xx),
            (2,2,yy),
            (3,3,zz),
            (1,2,xy),
            (2,1,xy),
            (1,3,xz),
            (3,1,xz),
            (2,3,yz),
            (3,2,yz)
        )

        ptr = 36*(p-1) + 1

        for (a,b,c) in comps

            # off-diagonal blocks H_ij, H_ji
            rows[ptr] = 3*(i-1) + a
            cols[ptr] = 3*(j-1) + b
            vals[ptr] = -c
            ptr += 1

            rows[ptr] = 3*(j-1) + a
            cols[ptr] = 3*(i-1) + b
            vals[ptr] = -c
            ptr += 1

            # diagonal blocks H_ii, H_jj (summed over all pairs by `sparse`)
            rows[ptr] = 3*(i-1) + a
            cols[ptr] = 3*(i-1) + b
            vals[ptr] = c
            ptr += 1

            rows[ptr] = 3*(j-1) + a
            cols[ptr] = 3*(j-1) + b
            vals[ptr] = c
            ptr += 1

        end
    end

    H = sparse(rows, cols, vals, rank, rank)

    return H
end


