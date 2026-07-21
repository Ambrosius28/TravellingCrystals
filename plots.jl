########################################################################
## Plots — snapshots of the density field ψ1 with polarization overlay
########################################################################
#using CairoMakie


x, y = get_coordinates(parameters)

# sparse grid for the quiver overlay of the polarization field (needles),
# analogous to the "bright needles" in Menzel & Löwen's Fig. 2
quiver_stride = max(1, parameters.Nx ÷ 24)
xi = 1:quiver_stride:parameters.Nx
yi = 1:quiver_stride:parameters.Ny

function make_frame(t, sol, x, y, xi, yi, quiver_stride)
    psi1 = sol.snapshots_psi[t]
    Px   = sol.snapshots_Px[t]
    Py   = sol.snapshots_Py[t]

    p = heatmap(
        x, y, psi1',
        aspect_ratio = 1,
        title = "t = $(round(t, digits = 1)), v_0 = $(parameters.v0)",
        xlabel = "x", ylabel = "y",
        c = :RdBu, colorbar = true, colorbar_title = "ψ₁",
        titlefontsize = 12,
    )

    # scale arrows so they are visible but don't overlap too much
    scale = 0.3 * quiver_stride * (parameters.Lx / parameters.Nx)
    xs = [x[i] for i in xi, j in yi][:]
    ys = [y[j] for i in xi, j in yi][:]
    us = [scale * Px[i, j] for i in xi, j in yi][:]
    vs = [scale * Py[i, j] for i in xi, j in yi][:]
    #quiver!(p, xs, ys, quiver = (us, vs), color = :black, alpha = 0.6, linewidth = 1)

    return p
end

times_to_plot = sol.times[end]
plts = [make_frame(t, sol, x, y, xi, yi, quiver_stride) for t in times_to_plot]

n = length(plts)
ncols = ceil(Int, sqrt(n))
nrows = ceil(Int, n / ncols)

p_snapshots = plot(
    plts...,
    layout = (nrows, ncols),
    size = (1000, 800),
    dpi = 150
)

#  savefig(p_snapshots, joinpath(figdir, "snap_v$(Int(parameters.v0*10)).png"))
#  p_snapshots

function make_snapshot_gif(sol, x, y, xi, yi, quiver_stride, filename::AbstractString; fps::Int = 5)
    times = sort(collect(keys(sol.snapshots_psi)))
    anim = @animate for t in times
        make_frame(t, sol, x, y, xi, yi, quiver_stride)
    end
    gif(anim, filename, fps = fps)
    return nothing
end

# make_snapshot_gif(sol, x, y, xi, yi, quiver_stride, joinpath(figdir, "gif_v$(Int(parameters.v0*10)).gif"), fps = 12)

########################################################################
## Plots — free energy, conserved mass, and polarization magnitude
########################################################################

p_F = plot(sol.times, sol.F,
    xlabel = L"t", ylabel = L"F(t)",
    label = L"F(t)", title = "Free energy",
    color = :blue; plot_kwargs()...)

p_M = plot(sol.times, sol.M,
    xlabel = L"t", ylabel = L"M(t)",
    ylims  = (-1.0, 1.0),
    label = L"M(t)", title = "Total mass of ψ₁ (conserved)",
    color = :red;
    plot_kwargs()...)

p_P = plot(sol.times, sol.Prms,
    xlabel = L"t", ylabel = L"\sqrt{\langle|P|^2\rangle}",
    label = L"P_{rms}(t)", title = "Polarization magnitude (not conserved)",
    color = :green;
    plot_kwargs()...)
# p_diag = plot(p_F, p_M, p_P, layout = (1, 3), size = (1650, 450))
p_diag = plot(p_F, p_M, layout = (1, 2), size = (1650, 450))
savefig(p_diag, joinpath(figdir, "active_pfc_diagnostics.png"))
p_diag