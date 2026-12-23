# The incremental Newton loop: predictor, Newton iterations with a backtracking line search on ‖r‖, convergence
# ‖r‖ ≤ max(rtol·scale, atol), commit on convergence, restore and cut the increment otherwise.
#
# Monitoring files, in the spirit of the ABAQUS .sta / .msg files (written when `base` is given):
#   <base>.sta   one line per increment: increment, attempt, iterations, line-search cuts, increment size, pseudo-time,
#                the caller's columns, wall time; failed attempts are marked with U.
#   <base>.msg   one line per Newton iteration: ‖r‖, ‖r‖/scale, line-search factor, assembly and solve seconds.
#   <base>.STOP  if this file appears, the run ends cleanly after the current increment.

mutable struct Snapshot
    u::Vector{Float64}
    p::Float64
    λ::Float64
    state::Any
end

"write `data` to `path` through a temporary file, so a reader never sees half a file"
function atomic_serialize(path::AbstractString, data)
    tmp = path * ".tmp"
    serialize(tmp, data)
    mv(tmp, path; force = true)
    return path
end

default_control_tol(Δ, s) = 1e-9 * max(abs(Δ), abs(s), 1e-300)

"""
    solve!(problem; control = LoadControl(), steps = StepControl(), linsolve = UMFPACKSolver(), kwargs...)

Run the incremental analysis of an [`IncrementalProblem`](@ref).

Keyword arguments:
- `u0`: starting vector (default zeros).
- `rtol = 1e-6`, `atol = 1e-10`, `maxiter = 25`: Newton convergence.
- `max_line_search = 3`: halvings of the Newton step while the residual does not fall. The full step is evaluated
  with `tangent!` (so an accepted full step costs one assembly per iteration); shorter trial steps call `residual!` only.
- `line_search_tangent = false`: evaluate every line-search trial with `tangent!`, so the tangent is ready whichever
  trial is taken. For models whose residual costs as much as their tangent.
- `best_trial = true`: if every line-search trial is worse than the current residual, take the least bad one (not the
  shortest).
- `diverge_after = 0`: with `n > 0`, give up an increment as soon as the residual has grown in `n` iterations in a row.
- `base = ""`: path and file-name stem of the monitoring files (`.sta`, `.msg`, `.STOP`).
- `callback = (t, u) -> ...`: runs after each converged increment; a returned string is appended to its `.sta` line.
- `on_converged = nit -> ...`: runs after each converged increment's `.sta` line, with its number of iterations.
- `on_stepback = () -> ...`: runs when a step-back drops the last converged increment.
- `accept = (u, t, Δ) -> (ok, note)`: a check of a converged state before it is committed (e.g. a physical limit on
  how much plastic strain one increment may add). `ok = false` rejects the increment: it is cut as if it had not
  converged, and `note` is written to the `.msg` file.
- `rtol_stag = 0`: with `rtol_stag > 0`, accept an increment whose Newton iterations stagnate (a step reduces the
  residual by less than the factor `stag_ratio = 0.9`) once the residual is below `rtol_stag·scale` and the control
  error below `control_tol_stag`. This is for residual floors that Newton cannot remove (contact switching, friction,
  plastic return). The state is evaluated again at the accepted iterate first, and it is accepted only if that
  residual is still below `rtol_stag·scale`, so the committed state is the one that was checked. Each acceptance is
  written to the `.msg` file, and their number to the `END` line and the result (`n_stag`).
- `describe_dof = i -> "…"`, `big_du = Inf`: name the five largest corrections of a Newton step larger than `big_du`,
  and the five largest residuals left at a stagnation acceptance, in the `.msg` file.
- `t_targets`: replay mode, the increments land exactly on these values (e.g. the steps of an earlier run).
- `checkpoint = ""`, `checkpoint_seconds = 600`: write a restart file to this path after a converged increment
  whenever that many seconds have passed, and at the end. `resume = true` continues from it if it exists.

With [`DisplacementControl`](@ref):
- `fhat`: the load pattern (the external load per unit `t`, zero at constrained dofs). Default: found from two
  residual evaluations at the start.
- `control_tol = (Δ, s) -> 1e-9·max(|Δ|, |s|)`: the largest control error `|s(u) − s_target|` accepted at convergence,
  as a function of the increment size `Δ` and the target `s`. `control_tol_stag`: the same for a stagnation
  acceptance (default: `control_tol`).
- `refresh_tangent = false`: start every increment with the tangent at the committed state, and a predictor that also
  removes the residual left there: `u + dλ·a − b`, with `K a = f̂` and `K b = r`.
- `stop_drop = 0`: end the run once the load factor has fallen to `stop_drop` times its largest value (past the peak).

Returns a named tuple: `t` (pseudo-time of every converged increment, starting value first), `s` (the control
displacement, with `DisplacementControl`), `iterations`, `u`, `converged`, `stopped`, `reason`, `wall`, the seconds and
counts of `tangent!`, `residual!` and linear solves, `n_stag`, `t_max` (the largest load factor) and `solver` (the
linear solver's statistics).
"""
function solve!(prob::IncrementalProblem; control = LoadControl(), steps::StepControl = StepControl(), linsolve::AbstractLinearSolver = UMFPACKSolver(),
                u0 = nothing, rtol::Real = 1e-6, atol::Real = 1e-10, maxiter::Int = 25, max_line_search::Int = 3, diverge_after::Int = 0,
                line_search_tangent::Bool = false, best_trial::Bool = true,
                base::AbstractString = "", callback = nothing, on_converged = nothing, on_stepback = nothing, accept = nothing,
                rtol_stag::Real = 0.0, stag_ratio::Real = 0.9, describe_dof = nothing, big_du::Real = Inf,
                fhat = nothing, control_tol = default_control_tol, control_tol_stag = control_tol, refresh_tangent::Bool = false,
                stop_drop::Real = 0.0, t_targets = nothing,
                checkpoint::AbstractString = "", checkpoint_seconds::Real = 600.0, resume::Bool = false, verbose::Bool = false)
    K = prob.K; n = size(K, 1)
    dc = control isa DisplacementControl
    steps.stepback && prob.save_state === nothing && error("stepback needs save_state and load_state! in the problem")
    u = u0 === nothing ? zeros(n) : collect(Float64, u0)
    r = zeros(n); r_ls = zeros(n); du = zeros(n); u_try = zeros(n); u_ls = zeros(n); du_last = zeros(n)
    a = dc ? zeros(n) : du; b = dc ? zeros(n) : du; fh = dc ? zeros(n) : du
    λ = 0.0; λmax = 0.0; gi = 1; p = dc ? control_value(control, u, control_group(control, u)) : 0.0
    Δnom = steps.Δt; Δlast = 0.0; step = 0; attempt = 1; nstag = 0
    hist_t = [λ]; hist_s = [p]; hist_it = [0]
    if resume && !isempty(checkpoint) && isfile(checkpoint)
        ck = deserialize(checkpoint)
        copyto!(u, ck.u); λ = ck.λ; p = ck.p; Δnom = ck.Δnom; Δlast = ck.Δlast; step = ck.step; copyto!(du_last, ck.du_last)
        hist_t = ck.hist_t; hist_s = ck.hist_s; hist_it = ck.hist_it; λmax = maximum(hist_t)
        prob.load_state! === nothing || prob.load_state!(ck.state)
    end
    p_end = steps.t_end; tiny = 1e-12 * max(abs(p_end), 1.0)
    cv(v) = control_value(control, v, gi)                # the control value of the group in charge of this increment

    T0 = time(); t_asm = 0.0; t_res = 0.0; t_sol = 0.0; n_asm = 0; n_res = 0; n_sol = 0
    asm!(rr, v, tt) = (s = time(); prob.tangent!(K, rr, v, tt); t_asm += time() - s; n_asm += 1; nothing)
    res!(rr, v, tt) = (s = time(); prob.residual!(rr, v, tt); t_res += time() - s; n_res += 1; nothing)
    sol!(x, rhs) = (s = time(); linsolve!(linsolve, x, K, rhs; pattern = prob.pattern()); t_sol += time() - s; n_sol += 1; nothing)
    sol2!(x, rhs) = (s = time(); resolve!(linsolve, x, K, rhs); t_sol += time() - s; nothing)
    # a line-search trial: with `line_search_tangent` (or the full step) the tangent too, so it is ready for the next iteration
    trial!(rr, v, tt, full) = (full || line_search_tangent) ? asm!(rr, v, tt) : res!(rr, v, tt)
    function name_dofs(io, x, label, scale = 1.0)
        describe_dof === nothing && return
        for i in partialsortperm(abs.(x), 1:min(5, length(x)), rev = true)
            @printf(io, "                 %s = %+.3e at %s\n", label, scale * x[i], describe_dof(i))
        end
    end

    sta = isempty(base) ? devnull : open(base * ".sta", resume ? "a" : "w")
    msg = isempty(base) ? devnull : open(base * ".msg", resume ? "a" : "w")
    stopfile = isempty(base) ? "" : base * ".STOP"
    ng = dc ? length(control.groups) : 1
    println(sta, "  INC ATT ITERS LSCUT       DINC   ", dc ? "   CONTROL$(ng > 1 ? "  G" : "")       LPF" : "       LPF", "    WALL(min)"); flush(sta)
    println(msg, "   INC ATT  IT        |r|  |r|/scale   LS-alpha  asm(s)  solve(s)    max|du|"); flush(msg)

    if dc                                      # load pattern: r(u, t) = g(u) − t f̂
        if fhat === nothing
            res!(r, u, λ); res!(r_ls, u, λ + 1.0); fh .= r .- r_ls; prob.restore!()
        else
            length(fhat) == n || error("DisplacementControl: fhat has length $(length(fhat)), the model has $n unknowns")
            fh .= fhat
        end
        norm(fh) > 0 || error("DisplacementControl: the residual does not depend on t (no load proportional to t)")
    end
    snap_cur = steps.stepback ? Snapshot(copy(u), p, λ, prob.save_state()) : nothing
    snap_prev = nothing; nback = 0; fails_here = 0
    K_ok = false; scale_max = 0.0; last_ck = time()
    converged_all = true; stopped = false; reason = "reached the end"
    write_ck() = isempty(checkpoint) ? nothing : atomic_serialize(checkpoint, (; u, λ, p, Δnom, Δlast, step, du_last, hist_t, hist_s, hist_it,
                                                                             state = prob.save_state === nothing ? nothing : prob.save_state()))

    while true
        if !isempty(stopfile) && isfile(stopfile)
            stopped = true; reason = "STOP file"; break
        end
        if dc                                  # the group in charge, and the control value read from the committed state
            gi = control_group(control, u); p = cv(u)
            snap_cur === nothing || (snap_cur.p = p)
        end
        p < p_end - tiny || break
        Δ = min(Δnom, p_end - p)
        kb = findfirst(>(p + tiny), steps.breakpoints)
        kb === nothing || (Δ = min(Δ, steps.breakpoints[kb] - p))
        if t_targets !== nothing                # replay: land exactly on the given values (smaller increments if one fails)
            k = findfirst(>(p + tiny), t_targets)
            k === nothing && (reason = "all replay targets done"; break)
            Δ = attempt == 1 ? t_targets[k] - p : min(Δ, t_targets[k] - p)
        end
        p_try = p + Δ; λ_try = λ; failed = false

        # predictor
        if dc && refresh_tangent                # tangent at the committed state; the predictor also removes its residual
            asm!(r, u, λ); K_ok = true
            sol!(a, fh); sol2!(b, r)
            ca = cv(a)
            if !isfinite(ca) || abs(ca) < 1e-300
                failed = true
            else
                dλ0 = (p_try - cv(u) + cv(b)) / ca
                @. u_try = u + dλ0 * a - b
                λ_try = λ + dλ0
            end
        elseif dc
            K_ok || asm!(r, u, λ)
            sol!(a, fh)
            ca = cv(a)
            if !isfinite(ca) || abs(ca) < 1e-300
                failed = true
            else
                dλ0 = Δ / ca
                u_try .= u .+ dλ0 .* a; λ_try = λ + dλ0
            end
        else
            λ_try = p_try
            copyto!(u_try, u)
            control.predictor && Δlast > 0 && (u_try .+= (Δ / Δlast) .* du_last)
            prob.prescribe!(u_try, λ_try)
        end

        converged = false; nit = 0; nls = 0; nup = 0; res = Inf
        if !failed
            asm!(r, u_try, λ_try); K_ok = true
            res = norm(r)
            isfinite(res) && (scale_max = max(scale_max, res))
        end
        for it in 1:(failed ? 0 : maxiter)
            nit = it
            isfinite(res) || (@printf(msg, "%6d %3d %3d  residual is not finite\n", step + 1, attempt, it); break)
            scale = prob.force_scale === nothing ? scale_max : prob.force_scale(u_try, λ_try)
            cerr = dc ? abs(cv(u_try) - p_try) : 0.0
            if res <= max(rtol * scale, atol) && (!dc || cerr <= control_tol(Δ, p_try))
                @printf(msg, "%6d %3d %3d %10.3e %10.3e  converged\n", step + 1, attempt, it, res, res / scale); flush(msg)
                converged = true
                break
            end
            ta = t_asm + t_res; ts = t_sol; dλ = 0.0
            K_ok || (asm!(r, u_try, λ_try); K_ok = true)
            if dc
                sol!(a, fh); sol2!(b, r)
                ca = cv(a)
                dλ = (p_try - cv(u_try) + cv(b)) / ca
                du .= b .- dλ .* a
            else
                sol!(du, r)
            end
            if !all(isfinite, du) || !isfinite(dλ)
                @printf(msg, "%6d %3d %3d  the correction is not finite\n", step + 1, attempt, it); break
            end
            α = 1.0; res_new = Inf; αb = 1.0; rb = Inf
            for ls in 0:max_line_search
                u_ls .= u_try .- α .* du
                trial!(r_ls, u_ls, λ_try + α * dλ, ls == 0)
                K_ok = ls == 0 || line_search_tangent           # a residual-only trial leaves the tangent stale
                res_new = norm(r_ls)
                res_new < rb && (rb = res_new; αb = α)
                ((isfinite(res_new) && res_new <= res) || ls == max_line_search) && break
                α /= 2; nls += 1
            end
            if best_trial && res_new > res && αb != α          # every trial worse: take the least bad one, not the last
                α = αb; u_ls .= u_try .- α .* du
                trial!(r_ls, u_ls, λ_try + α * dλ, α == 1.0); K_ok = α == 1.0 || line_search_tangent
                res_new = norm(r_ls)
            end
            @printf(msg, "%6d %3d %3d %10.3e %10.3e %10.4f %7.2f %8.2f %10.3e\n", step + 1, attempt, it, res, res / scale, α,
                    t_asm + t_res - ta, t_sol - ts, maximum(abs, du))
            maximum(abs, du) > big_du && name_dofs(msg, du, "du", -1.0)
            flush(msg)
            verbose && @printf("  t = %.6g  it = %d  |r| = %.4e  scale = %.4e  alpha = %.3g\n", λ_try, it, res, scale, α)
            # stagnation: the step barely reduces a residual that is already small, at a floor Newton cannot remove
            if rtol_stag > 0 && res_new > stag_ratio * res && res <= rtol_stag * scale && (!dc || cerr <= control_tol_stag(Δ, p_try))
                asm!(r, u_try, λ_try); K_ok = true                 # the model state back at the iterate that is accepted
                res = norm(r)
                if res > rtol_stag * scale                          # it need not reproduce the residual seen before: check again
                    @printf(msg, "%6d %3d %3d %10.3e %10.3e  not accepted: re-evaluated residual above rtol_stag = %.1e\n", step + 1, attempt, it,
                            res, res / scale, rtol_stag)
                    flush(msg)
                    break
                end
                @printf(msg, "%6d %3d %3d %10.3e %10.3e  accepted: Newton stagnated below rtol_stag = %.1e\n", step + 1, attempt, it, res, res / scale, rtol_stag)
                name_dofs(msg, r, "r")
                flush(msg)
                converged = true; nstag += 1
                break
            end
            copyto!(u_try, u_ls); copyto!(r, r_ls); λ_try += α * dλ
            nup = res_new > res ? nup + 1 : 0
            res = res_new
            if diverge_after > 0 && nup >= diverge_after
                @printf(msg, "%6d %3d %3d  residual grew in %d consecutive iterations: increment abandoned\n", step + 1, attempt, it, nup); flush(msg)
                break
            end
        end
        if converged && accept !== nothing                  # the caller's check of the state before it is committed
            ok, note = accept(u_try, λ_try, Δ)
            if !ok
                @printf(msg, "%6d %3d %3d  rejected: %s\n", step + 1, attempt, nit, note); flush(msg)
                converged = false
            end
        end

        if converged
            prob.commit!(u_try, λ_try)
            du_last .= u_try .- u; Δlast = Δ
            copyto!(u, u_try); p = p_try; λ = λ_try; λmax = max(λmax, λ)
            step += 1; fails_here = 0
            push!(hist_t, λ); push!(hist_s, p); push!(hist_it, nit)
            if steps.stepback
                snap_prev = snap_cur; snap_cur = Snapshot(copy(u), p, λ, prob.save_state())
            end
            extra = callback === nothing ? nothing : callback(λ, u)
            if dc
                @printf(sta, "%5d %3d %5d %5d %10.3e %10.5f%s %9.5f  %s %9.2f\n", step, attempt, nit, nls, Δ, p, ng > 1 ? @sprintf(" %2d", gi) : "", λ,
                        extra isa AbstractString ? extra : "", (time() - T0) / 60)
            else
                @printf(sta, "%5d %3d %5d %5d %10.3e %10.5f  %s %9.2f\n", step, attempt, nit, nls, Δ, λ, extra isa AbstractString ? extra : "", (time() - T0) / 60)
            end
            flush(sta)
            on_converged === nothing || on_converged(nit)
            attempt = 1
            if steps.adaptive
                Δnom = clamp(max(Δnom, Δ) * min(steps.grow, sqrt(steps.target / max(nit, 1))), steps.Δt_min, steps.Δt_max)
            elseif nit <= steps.grow_after
                Δnom = min(steps.grow * max(Δnom, Δ), steps.Δt_max)
            end
            if !isempty(checkpoint) && time() - last_ck >= checkpoint_seconds
                write_ck(); last_ck = time()
            end
            if stop_drop > 0 && λmax > 0 && λ <= stop_drop * λmax
                reason = @sprintf("load fell to %.0f%% of its peak", 100λ / λmax); break
            end
        else
            prob.restore!(); K_ok = false
            @printf(sta, "%5dU%3d %5d %5d %10.3e %10.5f  increment not converged, cut to %.3e %9.2f\n", step + 1, attempt, nit, nls, Δ, p_try, Δ / steps.cut, (time() - T0) / 60)
            flush(sta)
            Δnom = Δ / steps.cut; attempt += 1; fails_here += 1
            if steps.stepback && snap_prev !== nothing && nback < steps.max_stepbacks && p - snap_prev.p >= steps.stepback_min &&
               (fails_here >= steps.stepback_after || Δnom < steps.Δt_min)
                # the converged state at p is hard to leave: go back to the one before it and retake that increment with another size
                back = snap_prev
                Δnom = max(steps.stepback_factor * (p - back.p), steps.Δt_min)
                @printf(sta, "STEPBACK: %d failed tries from %.5f; back to %.5f (increment %d dropped), retaking with %.3e %9.2f\n",
                        fails_here, p, back.p, step, Δnom, (time() - T0) / 60)
                flush(sta)
                prob.load_state!(back.state); copyto!(u, back.u); p = back.p; λ = back.λ
                step -= 1; pop!(hist_t); pop!(hist_s); pop!(hist_it)
                snap_cur = back; snap_prev = nothing; Δlast = 0.0
                nback += 1; fails_here = 0; attempt = 1
                on_stepback === nothing || on_stepback()
                continue
            end
            if Δnom < steps.Δt_min
                converged_all = false; reason = "increment below the minimum"
                break
            end
        end
    end
    isempty(checkpoint) || write_ck()
    wall = time() - T0
    if dc
        @printf(sta, "END: %s at %.5f, LPF %.5f (peak LPF %.5f) after %d increments, %.1f min (%d accepted on stagnation; tangent %d x, %.1f min; residual %d x, %.1f min; linear solve %d x, %.1f min)\n",
                reason, p, λ, λmax, step, wall / 60, nstag, n_asm, t_asm / 60, n_res, t_res / 60, n_sol, t_sol / 60)
    else
        @printf(sta, "END: %s at %.5f after %d increments, %.1f min (%stangent %d x, %.1f min; residual %d x, %.1f min; linear solve %d x, %.1f min)\n",
                reason, λ, step, wall / 60, nstag > 0 ? "$nstag accepted on stagnation; " : "", n_asm, t_asm / 60, n_res, t_res / 60, n_sol, t_sol / 60)
    end
    sta === devnull || close(sta); msg === devnull || close(msg)
    return (; t = hist_t, s = hist_s, iterations = hist_it, u, converged = converged_all, stopped, reason, wall,
            t_tangent = t_asm, t_residual = t_res, t_solve = t_sol, n_tangent = n_asm, n_residual = n_res, n_solve = n_sol,
            n_stag = nstag, t_max = λmax, solver = linsolve.stats)
end
