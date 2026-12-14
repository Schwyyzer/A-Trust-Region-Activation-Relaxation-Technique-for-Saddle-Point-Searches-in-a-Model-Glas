# Settings for run_parallel_fortran.jl. Reduced LJ units throughout: energies in ε, lengths in σ_AA.

# ---------------- System ----------------
LAMMPS_PATH = joinpath(@__DIR__, "config_small_relaxed.lammps")   # starting minimum (LAMMPS data file)

# Binary LJ potential, 2x2 tables indexed by atom type (1 = A, 2 = B).
# The pair energy is shifted to zero at the cutoff.
LJ_EPSILON = [1.0 1.0;
              1.0 1.0]           # ε_AA ε_AB; ε_BA ε_BB
LJ_SIGMA   = [1.0   11/12;
              11/12 5/6  ]       # σ_AA σ_AB; σ_BA σ_BB
LJ_CUTOFF  = 2.5                 # cutoff radius rc

# ---------------- Run size ----------------
TARGET_ATTEMPTS = 1000           # number of attempts; nothing = run until TARGET_SUCCESSES instead
TARGET_SUCCESSES = 100           # only used when TARGET_ATTEMPTS = nothing
RUN_SEED = 1                     # attempt i uses random seed RUN_SEED*SEED_BLOCK + i; different RUN_SEEDs never share a kick
SEED_BLOCK = 1_000_000
N_WORKERS = max(1, Sys.CPU_THREADS - 5)   # parallel worker processes, one attempt at a time each
MAX_ITERATIONS = 300             # iterations per attempt before it is given up

# ---------------- Kick (initial perturbation) ----------------
# Every attempt starts by displacing a few atoms of the starting minimum slightly
# (the "kick"); the search then follows the softest direction from there. The attempt's
# random seed decides which atom is kicked and in which direction, so each seed gives
# a different starting point and the same seed always reproduces the same attempt.
# :single        one random atom displaced by KICK_MAGNITUDE in a random direction
# :shear         as :single, plus its nearest neighbour displaced by KICK_MAGNITUDE in the opposite direction
# :shear_volume  local simple shear x -> x + SHEAR_GAMMA*y around a random centre atom
#                (random shear plane and direction); KICK_MAGNITUDE is not used
KICK_MODE = :single
KICK_MAGNITUDE = 0.12            # displacement per kicked atom
SHEAR_GAMMA = 0.1                # :shear_volume only: shear strain
SHEAR_N_ATOMS = 20               # :shear_volume only: number of atoms sheared (nearest to the centre); nothing = all
# :shear_volume only: makes the shear fade out smoothly with distance from the centre atom.
# Each atom's shear displacement is multiplied by exp(-r²/(2 SHEAR_SIGMA²)), r = its
# distance from the centre (in σ_AA). nothing = no fading: every atom of the region is
# sheared fully, and the shear stops abruptly at the region's edge.
# Typical use: SHEAR_N_ATOMS = nothing with SHEAR_SIGMA ≈ 1.0.
SHEAR_SIGMA = nothing

# ---------------- Lowest eigenmode (Lanczos) ----------------
# Every iteration, the lowest eigenvalue λ1 of the Hessian and its eigenvector (the
# "lowest mode", the softest direction) are estimated with a few Lanczos iterations,
# started from the previous mode. More iterations = more accurate, but slower.
LANCZOS_ITERATIONS = 10         # Lanczos iterations per eigenmode evaluation
FIRST_LANCZOS_ITERATIONS = nothing   # iterations of the first call after the kick; nothing = LANCZOS_ITERATIONS
# start vector of the first Lanczos call:
# :kick          the kick displacement
# :minimum_mode  the lowest non-translational eigenvector of the Hessian at the starting minimum
LANCZOS_START_VECTOR = :kick
PROJECT_TRANSLATION = true       # remove the 3 rigid translations (exact zero modes) from the Lanczos vectors

# ---------------- Phase switch ----------------
# phase 1 (leave the basin):          lowest eigenvalue λ1 >= EIGENVALUE_THRESHOLD
# phase 2 (converge to the saddle):   λ1 < EIGENVALUE_THRESHOLD
EIGENVALUE_THRESHOLD = -1.0

# ---------------- Phase 1: push along the lowest mode ----------------
# Each iteration: STARTING_FIRE_ITERATIONS FIRE steps perpendicular to the mode, then a push along it.
# (FIRE, the Fast Inertial Relaxation Engine, is the energy minimiser used for these relaxations.)
STARTING_FIRE_ITERATIONS = 5
# push length:
# :fixed  DELTA_LM
# :trust  clamp(2 PUSH_EPS |F| / |λ1|, PUSH_MIN, PUSH_MAX)
PUSH_STEP_MODE = :fixed
DELTA_LM = 0.1
PUSH_EPS = 0.1                   # :trust only
PUSH_MIN = 0.025                 # :trust only
PUSH_MAX = 0.1                   # :trust only
FREEZE_PUSH_DIRECTION = true     # true = push along the first mode found after the kick; false = along the current mode

# ---------------- Phase 2: step towards the saddle ----------------
# Each iteration: FIRE steps perpendicular to the lowest mode q, then one step:
# :hugo     along g = F - (1+HUGO_GAMMA)<F,q>q, length α = min(2 HUGO_EPS num / |<ĝ,Hĝ>|, HUGO_ALPHA_MAX)
# :fortran  Newton step along q (as in art_woconewer.f90), length set by NEWTON_STEP_MODE
SEARCH_MODE = :hugo
HUGO_GAMMA = 1.0                 # :hugo only
HUGO_EPS = 0.2                   # :hugo only
HUGO_ALPHA_MAX = 0.1             # :hugo only: maximum step length
HUGO_EQUATION = 5                # :hugo only: numerator num = |F| (5) or |<ĝ,F>| (4)
# :hugo only, number of FIRE steps before each step:
# true   starts at STARTING_FIRE_ITERATIONS and grows by 1 per phase-2 iteration
# false  HUGO_FIRE_ITERATIONS every time (0 = no relaxation)
HUGO_FIRE_ESCALATE = true
HUGO_FIRE_ITERATIONS = 0

# only relevant for SEARCH_MODE=:fortran, Newton step length:
# :formula          Δx = <F,q>/λ1, capped at DELTA_X_MAX; with TRUST_REGION_EPS set,
#                   capped at min(2 TRUST_REGION_EPS |F| / |λ1|, DELTA_X_MAX)
# :fixed_overshoot  constant NEWTON_FIXED_STEP_FRACTION*DELTA_LM, multiplied by OVERSHOOT_SHRINK_FACTOR
#                   whenever the mode turns by >= OVERSHOOT_ANGLE_DEG between iterations
NEWTON_STEP_MODE = :formula
DELTA_X_MAX = 0.125
TRUST_REGION_EPS = 0.15          # nothing = cap at DELTA_X_MAX only
NEWTON_FIXED_STEP_FRACTION = 0.1
OVERSHOOT_ANGLE_DEG = 150.0
OVERSHOOT_SHRINK_FACTOR = 0.5

# ---------------- FIRE relaxation ----------------
# Parameters of the FIRE minimiser (the relaxations perpendicular to the lowest mode).
# Copied from relax_positions in the Fortran reference and never changed in any run.
# Their units are those of the reference: FIRE_DELTA_T = 0.01 fs in seconds, FIRE_MASS =
# 1 atomic mass unit. With the LJ units used here only the combination
# FIRE_DELTA_T² / (2 FIRE_MASS) matters: it sets the effective step size of FIRE.
FIRE_DELTA_T = 0.01e-15                  # starting time step (reset at every relaxation)
FIRE_DELTA_T_MAX = 10.0 * FIRE_DELTA_T   # largest time step
FIRE_MASS = 1.0365e-28                   # mass of every atom
FIRE_N_MIN = 5                           # downhill steps needed before the time step may grow
FIRE_F_INC = 1.1                         # time step growth factor
FIRE_F_DEC = 0.5                         # time step shrink factor after an uphill step
FIRE_ALPHA_START = 0.01                  # starting velocity-mixing parameter α
FIRE_F_ALPHA = 0.99                      # α shrink factor

# ---------------- Convergence and abort criteria ----------------
FORCE_TOLERANCE = 1e-3           # converged when the largest force component < FORCE_TOLERANCE
# abort when |λ1| < ZERO_EIGENVALUE_THRESHOLD for more than MAX_ZERO_EIGENVALUE_THRESHOLD_NUMBER consecutive iterations
ZERO_EIGENVALUE_THRESHOLD = 0.1
MAX_ZERO_EIGENVALUE_THRESHOLD_NUMBER = 10
MAX_CONSECUTIVE_SECOND_EIG_NEGATIVE = 5   # abort when the 2nd-lowest eigenvalue stays negative for more than this many iterations
