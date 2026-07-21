using FFTW
using Plots
using LaTeXStrings
using Random
using Statistics

include("other_functions.jl")

figdir = joinpath(@__DIR__, "Plots")
mkpath(figdir)

#better plots
function plot_kwargs()
    fontsizes = (
        xtickfontsize = 14,
        ytickfontsize = 14,
        xguidefontsize = 16,
        yguidefontsize = 16,
        legendfontsize = 14,
    )
    (; linewidth = 3, markersize = 6, markerstrokewidth = 0,
       fontsizes..., size = (600, 500))
end

function get_coordinates(par::NamedTuple)
    dx = par.Lx / par.Nx
    dy = par.Ly / par.Ny
    x = range(0.0, par.Lx - dx, length = par.Nx)
    y = range(0.0, par.Ly - dy, length = par.Ny)
    return x, y
end

########################################################################
## Initial condition
########################################################################

function random_initial_condition(par::NamedTuple)
    Random.seed!(par.seed)

    psi1_0 = par.amplitude_psi .* (2 .* rand(par.Nx, par.Ny) .- 1.0)
    psi1_0 .-= sum(psi1_0) / length(psi1_0)     # enforce zero mean exactly

    return psi1_0
end

########################################################################
## Nonlinear terms (evaluated explicitly, in real space)
########################################################################

function nonlinear_terms!(NLpsi_hat::AbstractArray,
                          psi1_hat::AbstractArray, par::NamedTuple)
    psi1 = real.(ifft(psi1_hat))
    psi  = psi1 .+ par.psi_bar

    # NLpsi = @. 3 * par.psi_bar * psi1^2 + psi1^3         #NEW
    psi = @. psi^3
    NLpsi_hat .= fft(psi)
    return nothing
end

########################################################################
## Timestep — semi-implicit pseudo-spectral IMEX update
########################################################################

function timestep!(psi1_hat::AbstractArray,
                   NLpsi_hat::AbstractArray, K2::AbstractArray,
                   denom_psi::AbstractArray, par::NamedTuple)

    nonlinear_terms!(NLpsi_hat, psi1_hat, par)

    dt = par.dt

    # ---- ψ1 update (implicit PFC operator, explicit cubic + coupling) ----
    @. psi1_hat = (psi1_hat - dt * K2 * NLpsi_hat) / denom_psi
    return nothing
end


########################################################################
## Main solver
########################################################################

function solve_active_pfc_2d(par::NamedTuple)

    Nt = Int(round(par.T / par.dt))

    # ── wavenumbers and linear operators (computed once) ──
    kx = fftfreq(par.Nx, par.Nx / par.Lx) .* 2π
    ky = fftfreq(par.Ny, par.Ny / par.Ly) .* 2π
    KX = kx                       # column vector: broadcasts along x (rows)
    KY = ky'                      # row vector:    broadcasts along y (columns)
    K2 = KX .^ 2 .+ KY .^ 2

    denom_psi = 1.0 .+ par.dt .* K2 .* (par.epsilon .+ (1.0 .- K2) .^ 2)   # 1 + Δt·K2·Lpfc(k)
   
    # ── initial condition ──
    psi1_0= random_initial_condition(par)
    psi1_working = copy(psi1_0) # working copy
    
    psi1_hat = fft(psi1_working)
    NLpsi_hat = similar(psi1_hat)

    save_steps = unique(round.(Int, range(0, Nt, length = par.nsnapshots)))

    snapshots_psi = Dict{Float64, Matrix{Float64}}()
    snapshots_psi[0.0] = copy(psi1_0)

    # preallocate diagnostic vectors
    times_diag = Float64[0.0]

    # ── time loop in Fourier space ──
   for step_idx in 1:Nt
        
        psi1_hat = fft(psi1_working)
        timestep!(psi1_hat, NLpsi_hat, K2, denom_psi, par)
        psi1_working = real.(ifft(psi1_hat))
        
        t_now = step_idx * par.dt

        # fail fast and loudly instead of silently filling the rest of the
        # run with NaN — catches blow-ups right at the step they start.
        if any(isnan, psi1_hat) 
            error("NaN at step $step_idx, t=$(step_idx*par.dt)")
        end
        if step_idx % 1000 == 0
            println(step_idx, "  max|Im(ψ1)| = ", maximum(abs.(imag.(ifft(psi1_hat)))))
        end

        if step_idx in save_steps
            snapshots_psi[t_now] = psi1_working
            push!(times_diag, t_now)
        end
    end

    return (
        snapshots_psi = snapshots_psi,
        times = times_diag
    )
end

########################################################################
## Simulation
########################################################################

# Parameter values follow the "traveling hexagonal crystal" example of
# Menzel & Löwen, Fig. 2(b): (ψ̄, ε, C1, C4) = (-0.4, -0.98, 0.2, 0),
# Dr = 0.5, v0 = 0.5 (above the threshold v0,c for propagating crystals).
parameters = (
    Nx     = 140,          # number of spatial nodes in x direction
    Ny     = 140,          # number of spatial nodes in y direction
    Lx     = 120,      # domain side length (≈10 PFC lattice wavelengths, q0=1)
    Ly     = 120,
    psi_bar   = 0.0,      # average density  ψ̄  (paper: Fig. 2)
    epsilon   = -0.2,     # temperature-like parameter ε (paper: Fig. 2)
    dt        = 0.01,      # timestep
    T         = 1200.0,    # total simulation time
    nsnapshots = 20,      # number of snapshots to save
    seed       = 1234,     # RNG seed for the initial random perturbation
    amplitude_psi = 0.05,  # amplitude of initial random ψ1 perturbation
)

println("PFC Grid:        ", parameters.Nx, " × ", parameters.Ny)
println("Domain:      ", round(parameters.Lx, digits = 2), " × ", round(parameters.Ly, digits = 2))
println("(ψ̄, ε):      ", (parameters.psi_bar, parameters.epsilon))
println("Δt:          ", parameters.dt)
println("T:          ", parameters.T)

sol = solve_active_pfc_2d(parameters)

println("Simulation complete.")