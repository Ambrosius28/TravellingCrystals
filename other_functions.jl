########################################################################
## Diagnostics: free energy, conserved mass, polarization magnitude
########################################################################

"""
Total free energy F = F_pfc + F_P (Menzel & Löwen, Eqs. (3)-(4)).

The quadratic PFC term (1/2)ψ[ε+(1+∇²)²]ψ is evaluated in Fourier space
via Parseval's theorem. The quartic PFC term
and the whole polarization free energy F_P have no derivatives and are
evaluated directly in real space.
"""
function free_energy(psi1_hat::AbstractArray, Px_hat::AbstractArray, Py_hat::AbstractArray,
                      K2::AbstractArray, par::NamedTuple)
    dx = par.Lx / par.Nx
    dy = par.Ly / par.Ny
    area = par.Lx * par.Ly
    N2 = (par.Nx * par.Ny)^2

    psi1 = real.(ifft(psi1_hat))
    psi  = par.psi_bar .+ psi1          # total density field
    psi_hat = fft(psi)                  # Fourier transform of the FULL field (incl. mean)

    Lpfc = par.epsilon .+ (1.0 .- K2) .^ 2      # ε + (1+∇²)²  in Fourier space
    f_pfc_quad    = 0.5 * real(sum(Lpfc .* abs2.(psi_hat))) / N2 * area
    f_pfc_quartic = sum(psi .^ 4 ./ 4) * dx * dy
    f_pfc = f_pfc_quad + f_pfc_quartic

    Px = real.(ifft(Px_hat))
    Py = real.(ifft(Py_hat))
    P2 = Px .^ 2 .+ Py .^ 2
    f_P = sum(par.C1 / 2 .* P2 .+ par.C4 / 4 .* P2 .^ 2) * dx * dy

    return f_pfc + f_P
end

"""
Total mass of the CONSERVED field ψ1 (the k=0 Fourier mode times the cell
area).
"""
function total_mass(psi1_hat::AbstractArray, par::NamedTuple)
    dx = par.Lx / par.Nx
    dy = par.Ly / par.Ny
    return real(psi1_hat[1, 1]) * dx * dy
end

"""
Root-mean-square magnitude of the polarization field, ⟨|P|²⟩^(1/2).
Diagnostic analogous to the "polar order parameter" tracked by Menzel &
Löwen (their p_v), but computed directly on the field rather than on
tracked density peaks.
"""
function polarization_rms(Px_hat::AbstractArray, Py_hat::AbstractArray, par::NamedTuple)
    Px = real.(ifft(Px_hat))
    Py = real.(ifft(Py_hat))
    return sqrt(mean(Px .^ 2 .+ Py .^ 2))
end