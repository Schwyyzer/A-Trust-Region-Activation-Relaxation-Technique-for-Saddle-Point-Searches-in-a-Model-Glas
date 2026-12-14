using Dates
using LinearAlgebra
using Printf


# Atoms and box of a LAMMPS data file. cid = atom type (1 = A, 2 = B).
# Guarded because Julia cannot redefine a struct when the file is included twice.
if !isdefined(@__MODULE__, :SimData)
    mutable struct SimData
        natoms::Int
        id::Vector{Int}
        cid::Vector{Int}
        x::Vector{Float64}
        y::Vector{Float64}
        z::Vector{Float64}
        lx::Float64
        ly::Float64
        lz::Float64
    end
end

# allow data["x"] as well as data.x
Base.getindex(d::SimData, k::AbstractString) = getproperty(d, Symbol(k))
Base.setindex!(d::SimData, v, k::AbstractString) = setproperty!(d, Symbol(k), v)

"""
    parse_lammps_data(path)

Read a LAMMPS data file (atom style `atomic`: `id type x y z`) into a SimData.

Only what the ART run needs is read: the number of atoms, the box and the
`id type x y z` columns of the Atoms section. Everything else is ignored on purpose:
  - `Masses`: not needed. The Hessian is not mass-weighted and FIRE uses its own
    fixed mass (FIRE_MASS in experiment_settings.jl), as in the Fortran reference.
  - `Pair Coeffs`: the LJ parameters come from experiment_settings.jl (LJ_EPSILON,
    LJ_SIGMA, LJ_CUTOFF), so the potential is set in one place only.
  - the last three columns of each atom line (image flags ix iy iz, which count how
    often an atom crossed the periodic box): all distances use the minimum image
    convention, so they do not matter.
  - `Velocities`: ART only uses positions.
Atoms are stored in the order of the file (not sorted by id); `id` keeps the
LAMMPS ids so that dumps can be matched to the input.
"""
function parse_lammps_data(path)

    lines = [strip(line) for line in readlines(path)]

    # --- find number of atoms ---
    natoms = nothing

    for line in lines
        if endswith(line, "atoms")
            natoms = parse(Int, split(line)[1])
            break
        end
    end

    if isnothing(natoms)
        error("Could not find 'atoms' line")
    end

    # --- find box bounds ---
    xlo = ylo = zlo = nothing
    xhi = yhi = zhi = nothing

    for line in lines
        if endswith(line, "xlo xhi")
            vals = split(line)
            xlo = parse(Float64, vals[1])
            xhi = parse(Float64, vals[2])

        elseif endswith(line, "ylo yhi")
            vals = split(line)
            ylo = parse(Float64, vals[1])
            yhi = parse(Float64, vals[2])

        elseif endswith(line, "zlo zhi")
            vals = split(line)
            zlo = parse(Float64, vals[1])
            zhi = parse(Float64, vals[2])
        end
    end

    if any(isnothing.((xlo, xhi, ylo, yhi, zlo, zhi)))
        error("Box bounds not found")
    end

    lx = xhi - xlo
    ly = yhi - ylo
    lz = zhi - zlo

    # --- find the "Atoms" section ---
    atoms_idx = nothing

    for (i, line) in enumerate(lines)
        if startswith(line, "Atoms")
            atoms_idx = i
            break
        end
    end

    if isnothing(atoms_idx)
        error("Could not find 'Atoms' section")
    end

    # In the LAMMPS data format a section header ("Atoms # atomic") is always followed
    # by one blank line and then exactly natoms lines, one per atom. So the atom lines
    # are found by counting rather than by searching for the next section.
    start = atoms_idx + 2
    atom_lines = lines[start:start + natoms - 1]

    id_arr = zeros(Int, natoms)
    cid_arr = zeros(Int, natoms)

    x_arr = zeros(natoms)
    y_arr = zeros(natoms)
    z_arr = zeros(natoms)

    for (i, line) in enumerate(atom_lines)

        parts = split(line)

        if length(parts) < 5
            error("Atom line has too few columns: $line")
        end

        id_arr[i] = parse(Int, parts[1])
        cid_arr[i] = parse(Int, parts[2])

        x_arr[i] = parse(Float64, parts[3])
        y_arr[i] = parse(Float64, parts[4])
        z_arr[i] = parse(Float64, parts[5])
    end

    return SimData(natoms, id_arr, cid_arr, x_arr, y_arr, z_arr, lx, ly, lz)
end


"""
    write_lammps_frame(filename, timestep, positions, ids, types, box, move)

Append one frame in LAMMPS dump format (`id type x y z`), followed by an extra
`ITEM: MOVE` block with one 3-vector per atom (here: the lowest eigenmode).
"""
function write_lammps_frame(
    filename,
    timestep,
    positions,
    ids,
    types,
    box,
    move
)

    lx, ly, lz = box
    N = length(ids)

    open(filename, "a") do io

        # standard dump frame
        println(io, "ITEM: TIMESTEP")
        println(io, timestep)

        println(io, "ITEM: NUMBER OF ATOMS")
        println(io, N)

        println(io, "ITEM: BOX BOUNDS pp pp pp")
        println(io, "0 ", lx)
        println(io, "0 ", ly)
        println(io, "0 ", lz)

        println(io, "ITEM: ATOMS id type x y z")

        @inbounds for i in eachindex(ids)
            @printf(
                io,
                "%d %d %.12f %.12f %.12f\n",
                ids[i],
                types[i],
                positions[i,1],
                positions[i,2],
                positions[i,3]
            )
        end

        # extra block: per-atom vector `move`
        println(io, "ITEM: MOVE")
        println(io, N)

        # Same atoms in the same order as the ATOMS block above: eachindex(ids) and 1:N
        # are both 1, 2, ..., N, so row i of `move` belongs to atom ids[i].
        @inbounds for i in 1:N
            @printf(
                io,
                "%.12f %.12f %.12f\n",
                move[i,1],
                move[i,2],
                move[i,3]
            )
        end
    end
end
