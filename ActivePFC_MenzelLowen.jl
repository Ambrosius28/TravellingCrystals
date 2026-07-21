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

"""
Random initial condition: ψ1 is a small-amplitude, zero-mean random field
(so that the conserved mass starts at M(0)=0), and Px,
Py are small-amplitude random fields (no conservation constraint needed).
"""
function random_initial_condition(par::NamedTuple)
    Random.seed!(par.seed)

    psi1_0 = par.amplitude_psi .* (2 .* rand(par.Nx, par.Ny) .- 1.0)
    psi1_0 .-= sum(psi1_0) / length(psi1_0)     # enforce zero mean exactly

    Px0 = par.amplitude_P .* (2 .* rand(par.Nx, par.Ny) .- 1.0)
    Py0 = par.amplitude_P .* (2 .* rand(par.Nx, par.Ny) .- 1.0)

    return psi1_0, Px0, Py0
end

########################################################################
## Nonlinear terms (evaluated explicitly, in real space)
########################################################################

"""
Evaluates the three nonlinear terms of the model in real space and stores
their Fourier transforms in the pre-allocated buffers NLpsi_hat, NLPx_hat, NLPy_hat
"""
@inline function nonlinear_terms!(NLpsi_hat::AbstractArray, NLPx_hat::AbstractArray, NLPy_hat::AbstractArray,
                          psi1_hat::AbstractArray, Px_hat::AbstractArray, Py_hat::AbstractArray,
                          dealias::AbstractArray, par::NamedTuple)
    psi1 = real.(ifft(psi1_hat))
    psi  = psi1 .+ par.psi_bar
    Px   = real.(ifft(Px_hat))
    Py   = real.(ifft(Py_hat))

    # NLpsi = @. 3 * par.psi_bar * psi1^2 + psi1^3         #NEW
    psi = @. psi^3
    NLpsi_hat .= fft(psi)

    P2 = Px .^ 2 .+ Py .^ 2
    NLPx_hat .= fft(P2 .* Px)
    NLPy_hat .= fft(P2 .* Py)

    # 2/3-rule dealiasing: cubic products (ψ³, |P|²P) generate Fourier
    # content beyond the resolved band that folds back (aliases) onto low
    # wavenumbers on the next FFT — the classic route to a silent NaN
    # blow-up in any pseudo-spectral code. Truncating the top third of
    # wavenumbers removes exactly the modes that would alias.

    NLpsi_hat .*= dealias
    NLPx_hat  .*= dealias
    NLPy_hat  .*= dealias

    return nothing
end

########################################################################
## Timestep — semi-implicit pseudo-spectral IMEX update
########################################################################

"""
Advances ψ1, Px, Py by one timestep Δt using the IMEX scheme.
The linear/stiff parts (the PFC operator for ψ1, the C1-relaxation for P)
are implicit; the nonlinear terms and the ψ1<->P coupling terms are
explicit.
"""
@inline function timestep!(psi1_hat::AbstractArray, Px_hat::AbstractArray, Py_hat::AbstractArray,
                   NLpsi_hat::AbstractArray, NLPx_hat::AbstractArray, NLPy_hat::AbstractArray,
                   KX::AbstractArray, KY::AbstractArray, K2::AbstractArray,
                   denom_psi::AbstractArray, denom_P::AbstractArray,
                   dealias::AbstractArray, par::NamedTuple)

    nonlinear_terms!(NLpsi_hat, NLPx_hat, NLPy_hat, psi1_hat, Px_hat, Py_hat, dealias, par)

    dt = par.dt
    v0 = par.v0
    C4 = par.C4
    Dr = par.Dr

    # ψ1 depends explicitly on the OLD polarization (Px_hat, Py_hat — still
    # untouched at this point). Conversely, the P-update below needs the OLD
    # ψ1_hat, so we snapshot it BEFORE overwriting ψ1_hat.
    psi1_hat_old = copy(psi1_hat)

    # ---- ψ1 update (implicit PFC operator, explicit cubic + coupling) ----
    @. psi1_hat = (psi1_hat - dt * K2 * NLpsi_hat - dt * v0 * im * (KX * Px_hat + KY * Py_hat)) / denom_psi

    # ---- P update (implicit C1-relaxation, explicit quartic + coupling) ----
    @. Px_hat = (Px_hat - dt * (K2 + Dr) * C4 * NLPx_hat - dt * v0 * im * KX * psi1_hat_old) / denom_P
    @. Py_hat = (Py_hat - dt * (K2 + Dr) * C4 * NLPy_hat - dt * v0 * im * KY * psi1_hat_old) / denom_P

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
    denom_psi_new = 1.0 .+ par.dt .* K2 .* (par.epsilon .+ (1.0 .- K2) .^ 2 .+ 3*par.psi_bar^2)   # 1 + Δt·K2·Lpfc(k) NEW
    denom_P   = 1.0 .+ par.dt .* par.C1 .* (K2 .+ par.Dr)                  # 1 + Δt·C1·(K2+Dr)

    # ── 2/3-rule dealiasing mask (see nonlinear_terms!) ──
    kx_max = maximum(abs.(KX))
    ky_max = maximum(abs.(KY))
    dealias =  Float64.((abs.(KX) .<= (2/3) * kx_max) .& (abs.(KY) .<= (2/3) * ky_max))

    # ── initial condition ──
    psi1, Px, Py = random_initial_condition(par)
    psi1_hat = fft(psi1)
    Px_hat   = fft(Px)
    Py_hat   = fft(Py)

    NLpsi_hat = similar(psi1_hat)
    NLPx_hat  = similar(Px_hat)
    NLPy_hat  = similar(Py_hat)

    save_steps = unique(round.(Int, range(0, Nt, length = par.nsnapshots)))

    snapshots_psi = Dict{Float64, Matrix{Float64}}()
    snapshots_Px  = Dict{Float64, Matrix{Float64}}()
    snapshots_Py  = Dict{Float64, Matrix{Float64}}()
    snapshots_psi[0.0] = copy(psi1)
    snapshots_Px[0.0]  = copy(Px)
    snapshots_Py[0.0]  = copy(Py)

    # preallocate diagnostic vectors
    times_diag = Float64[0.0]
    F_diag     = Float64[free_energy(psi1_hat, Px_hat, Py_hat, K2, par)]
    M_diag     = Float64[total_mass(psi1_hat, par)]
    Prms_diag  = Float64[polarization_rms(Px_hat, Py_hat, par)]

    # ── time loop in Fourier space ──
    # IMPORTANT: at every step we have to go to Fourier space and come back, otherwise the imaginary part of the variables will blow up.
   for step_idx in 1:Nt
        psi1_hat = fft(psi1)
        Px_hat   = fft(Px)
        Py_hat   = fft(Py)
        timestep!(psi1_hat, Px_hat, Py_hat, NLpsi_hat, NLPx_hat, NLPy_hat,
                  KX, KY, K2, denom_psi, denom_P, dealias, par)
        psi1 = real.(ifft(psi1_hat))
        Px = real.(ifft(Px_hat))
        Py = real.(ifft(Py_hat))

        t_now = step_idx * par.dt

        # catches blow-ups right at the step they start.
        if any(isnan, psi1_hat) || any(isnan, Px_hat) || any(isnan, Py_hat)
            error("NaN at step $step_idx, t=$(step_idx*par.dt)")
        end

        if step_idx % 1000 == 0
            println(step_idx * par.dt, "  max|Im(ψ1)| = ", maximum(abs.(imag.(ifft(psi1_hat)))), "  max|Re(ψ1)| = ", maximum(abs.(real.(ifft(psi1_hat)))))
        end

        if step_idx in save_steps
            snapshots_psi[t_now] = real.(ifft(psi1_hat))
            snapshots_Px[t_now]  = real.(ifft(Px_hat))
            snapshots_Py[t_now]  = real.(ifft(Py_hat))
            push!(times_diag, t_now)
            push!(F_diag,    free_energy(psi1_hat, Px_hat, Py_hat, K2, par))
            push!(M_diag,    total_mass(psi1_hat, par))
            push!(Prms_diag, polarization_rms(Px_hat, Py_hat, par))
        end
    end

    return (
        snapshots_psi = snapshots_psi,
        snapshots_Px  = snapshots_Px,
        snapshots_Py  = snapshots_Py,
        times = times_diag,
        F     = F_diag,
        M     = M_diag,
        Prms  = Prms_diag,
    )
end

########################################################################
## Simulation
########################################################################

# Parameter values follow the "traveling hexagonal crystal" example of
# Menzel & Löwen, Fig. 2(b): (ψ̄, ε, C1, C4) = (-0.4, -0.98, 0.2, 0),
# Dr = 0.5, v0 = 0.5 (above the threshold v0,c for propagating crystals).
parameters = (
    Nx     = 150,          # number of spatial nodes in x direction
    Ny     = 150,          # number of spatial nodes in y direction
    Lx     = 2π * 10,      # domain side length (≈10 PFC lattice wavelengths, q0=1)
    Ly     = 2π * 10,
    psi_bar   = -0.4,      # average density  ψ̄  (paper: Fig. 2)
    epsilon   = -0.98,     # temperature-like parameter ε (paper: Fig. 2)
    C1        = 0.2,       # polarization stiffness C1 (>0: diffusive relaxation of P)
    C4        = 0.0,       # quartic polarization coupling C4
    Dr        = 0.5,       # rotational diffusion coefficient
    v0        = 1.9,       # self-propulsion speed (above threshold → traveling crystal)
    dt        = 0.01,      # timestep
    T         = 188.0,    # total simulation time
    nsnapshots = 100,      # number of snapshots to save
    seed       = 1234,     # RNG seed for the initial random perturbation
    amplitude_psi = 0.05,  # amplitude of initial random ψ1 perturbation
    amplitude_P   = 0.02,  # amplitude of initial random P perturbation
)

println("Grid:        ", parameters.Nx, " × ", parameters.Ny)
println("Domain:      ", round(parameters.Lx, digits = 2), " × ", round(parameters.Ly, digits = 2))
println("(ψ̄, ε):      ", (parameters.psi_bar, parameters.epsilon))
println("(C1, C4, Dr): ", (parameters.C1, parameters.C4, parameters.Dr))
println("v0:          ", parameters.v0)
println("Δt:          ", parameters.dt)
println("T:          ", parameters.T)

sol = solve_active_pfc_2d(parameters)

println("Simulation complete.")