using FastFEASolver, Test, LinearAlgebra, SparseArrays

# ---------------------------------------------------------------------------------------------------------------
# test models
# ---------------------------------------------------------------------------------------------------------------

"chain of n springs, fixed at the left; spring force q(e) = k e + c e³; end load P t (exact: every spring carries P t)"
function cubic_chain(n; k = 100.0, c = 4000.0, P = 50.0)
    K = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
    function fill!(K, r, u, t, tangent)
        r .= 0; tangent && (K.nzval .= 0)
        for i in 1:n
            e = u[i] - (i == 1 ? 0.0 : u[i-1]); q = k * e + c * e^3; kt = k + 3c * e^2
            r[i] += q; i > 1 && (r[i-1] -= q)
            if tangent
                K[i, i] += kt
                i > 1 && (K[i-1, i-1] += kt; K[i, i-1] -= kt; K[i-1, i] -= kt)
            end
        end
        r[n] -= P * t
        return nothing
    end
    return IncrementalProblem(K = K, residual! = (r, u, t) -> fill!(K, r, u, t, false), tangent! = (K, r, u, t) -> fill!(K, r, u, t, true)), (k, c, P)
end

"chain of springs with isotropic linear hardening and a prescribed end displacement δ(t); history lives in `st`"
mutable struct PlasticChain
    k::Vector{Float64}; fy::Vector{Float64}; H::Float64
    ep::Vector{Float64}; al::Vector{Float64}            # committed plastic elongation and hardening variable
    ep_t::Vector{Float64}; al_t::Vector{Float64}        # trial values
    force::Vector{Float64}
    δ::Function
end
function plastic_chain(δ; k = [1000.0, 1200.0, 900.0], fy = [10.0, 14.0, 12.0], H = 150.0)
    n = length(k); st = PlasticChain(k, fy, H, zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), δ)
    K = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
    function fill!(K, r, u, t, tangent)
        r .= 0; tangent && (K.nzval .= 0)
        for i in 1:n
            e = u[i] - (i == 1 ? 0.0 : u[i-1])
            q = st.k[i] * (e - st.ep[i]); kt = st.k[i]; st.ep_t[i] = st.ep[i]; st.al_t[i] = st.al[i]
            f = abs(q) - (st.fy[i] + st.H * st.al[i])
            if f > 0
                dg = f / (st.k[i] + st.H)
                st.ep_t[i] = st.ep[i] + dg * sign(q); st.al_t[i] = st.al[i] + dg
                q -= st.k[i] * dg * sign(q); kt = st.k[i] * st.H / (st.k[i] + st.H)
            end
            st.force[i] = q
            r[i] += q; i > 1 && (r[i-1] -= q)
            if tangent
                K[i, i] += kt
                i > 1 && (K[i-1, i-1] += kt; K[i, i-1] -= kt; K[i-1, i] -= kt)
            end
        end
        r[n] = 0.0                                       # prescribed dof: zero residual, identity row and column
        if tangent
            K[n, n] = 1.0; n > 1 && (K[n, n-1] = 0.0; K[n-1, n] = 0.0)
        end
        return nothing
    end
    prob = IncrementalProblem(K = K, residual! = (r, u, t) -> fill!(K, r, u, t, false), tangent! = (K, r, u, t) -> fill!(K, r, u, t, true),
        prescribe! = (u, t) -> (u[n] = st.δ(t); u), commit! = (u, t) -> (st.ep .= st.ep_t; st.al .= st.al_t; nothing),
        save_state = () -> (copy(st.ep), copy(st.al)), load_state! = s -> (st.ep .= s[1]; st.al .= s[2]; nothing),
        force_scale = (u, t) -> max(maximum(abs, st.force), 1.0))
    return prob, st
end
"elongation of the monotonic bilinear chain at the force F"
chain_elongation(st, F) = sum(F <= st.fy[i] ? F / st.k[i] : st.fy[i] / st.k[i] + (F - st.fy[i]) * (st.k[i] + st.H) / (st.k[i] * st.H) for i in eachindex(st.k))

"shallow two-bar truss (Green strain) with a spring in series: dof 1 = apex, dof 2 = load point; snaps through"
function snap_truss(; EA = 1000.0, b = 10.0, h = 1.0, ks = 0.5, P = 1.0)
    L0 = sqrt(b^2 + h^2)
    g(w) = 2 * EA * (w^2 - 2h * w) / (2 * L0^2) * (w - h) / L0
    dg(w) = EA / L0^3 * ((2w - 2h) * (w - h) + (w^2 - 2h * w))
    K = sparse([1.0 1.0; 1.0 1.0])
    function fill!(K, r, u, t, tangent)
        r[1] = g(u[1]) - ks * (u[2] - u[1]); r[2] = ks * (u[2] - u[1]) - P * t
        if tangent
            K[1, 1] = dg(u[1]) + ks; K[1, 2] = -ks; K[2, 1] = -ks; K[2, 2] = ks
        end
        return nothing
    end
    return IncrementalProblem(K = K, residual! = (r, u, t) -> fill!(K, r, u, t, false), tangent! = (K, r, u, t) -> fill!(K, r, u, t, true)), (g, ks, P, h)
end

# ---------------------------------------------------------------------------------------------------------------
@testset "linear solvers" begin
    n = 200
    A = spdiagm(-1 => -ones(n - 1), 0 => 2.5 * ones(n), 1 => -ones(n - 1)); b = collect(1.0:n); x = zeros(n)
    for S in (UMFPACKSolver(), CholmodSolver())
        linsolve!(S, x, A, b)
        @test norm(A * x - b) < 1e-9 * norm(b)
        A2 = copy(A); A2.nzval .*= 3.0
        linsolve!(S, x, A2, b)
        @test norm(A2 * x - b) < 1e-9 * norm(b)
        @test S.stats.analyses == 1 && S.stats.factorizations == 2          # same pattern: symbolic analysis reused
        resolve!(S, x, A2, 2b)
        @test norm(A2 * x - 2b) < 1e-9 * norm(b) && S.stats.factorizations == 2
        linsolve!(S, x, A2, b; pattern = 1)                                 # the caller says the pattern changed
        @test S.stats.analyses == 2
        B = A2 + sparse([1, n], [n, 1], [0.1, 0.1], n, n)                   # more entries: detected without being told
        linsolve!(S, x, B, b; pattern = 1)
        @test S.stats.analyses == 3 && norm(B * x - b) < 1e-9 * norm(b)
        @test S.stats.fallbacks == 0
    end
    C = CholmodSolver(); Aneg = copy(A); Aneg[5, 5] = -4.0                   # not positive definite: UMFPACK for this call
    linsolve!(C, x, Aneg, b)
    @test C.stats.fallbacks == 1 && norm(Aneg * x - b) < 1e-9 * norm(b)
    @test_throws ErrorException MKLPardiso()                              # Pardiso is not loaded in the tests
end

@testset "load control: nonlinear chain against the exact answer" begin
    for S in (UMFPACKSolver(), CholmodSolver())
        prob, (k, c, P) = cubic_chain(40)
        out = solve!(prob; linsolve = S, steps = StepControl(Δt = 0.1, Δt_max = 0.25), rtol = 1e-10)
        @test out.converged && out.t[end] ≈ 1.0
        e = 0.1; for _ in 1:60; e -= (k * e + c * e^3 - P) / (k + 3c * e^2); end   # exact spring elongation at t = 1
        @test out.u ≈ e .* (1:40) rtol = 1e-8
        @test out.solver.analyses == 1 && out.solver.factorizations == out.n_solve
        @test out.n_residual == 0                                            # every full Newton step was accepted
    end
end

@testset "prescribed cyclic displacement with plastic state" begin
    δ1 = 0.20; δ2 = 0.195                                # push to δ1, pull back a little (elastic unloading)
    δ(t) = t <= 1 ? δ1 * t : δ1 + (δ2 - δ1) * (t - 1)
    prob, st = plastic_chain(δ)
    forces = Float64[]
    out = solve!(prob; steps = StepControl(Δt = 0.05, Δt_max = 0.2, t_end = 2.0, breakpoints = [1.0]), rtol = 1e-10,
                 callback = (t, u) -> (push!(forces, st.force[1]); nothing))
    @test out.converged && 1.0 in out.t                  # an increment landed on the reversal
    i1 = findfirst(==(1.0), out.t) - 1
    F1 = forces[i1]
    @test F1 > maximum(st.fy)                            # every spring yielded
    @test chain_elongation(st, F1) ≈ δ1 rtol = 1e-8      # the force at the peak is the analytic bilinear one
    @test maximum(abs, st.force .- st.force[1]) < 1e-8   # equilibrium: the same force in every spring
    @test forces[end] ≈ F1 - (δ1 - δ2) / sum(1 ./ st.k) rtol = 1e-8        # elastic unloading
end

@testset "displacement control through a snap-through" begin
    prob, (g, ks, P, h) = snap_truss()
    lc = solve!(prob; steps = StepControl(Δt = 0.05, Δt_max = 0.05, Δt_min = 1e-4, t_end = 2.0))
    @test !lc.converged && lc.reason == "increment below the minimum"       # load control stops at the limit point
    wpk = h * (1 - 1 / sqrt(3)); Ppk = g(wpk)
    @test lc.t[end] < Ppk / P && lc.t[end] > 0.9 * Ppk / P

    prob, _ = snap_truss(); path = Tuple{Float64,Float64,Float64}[]
    dc = solve!(prob; control = DisplacementControl(1), steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4 * h), rtol = 1e-10,
                callback = (t, u) -> (push!(path, (t, u[1], u[2])); nothing))
    @test dc.converged && dc.s[end] ≈ 2.4 * h
    @test all(isapprox(t * P, g(w); atol = 1e-8) for (t, w, _) in path)                  # the load factor follows the exact curve
    @test all(isapprox(u2, w + t * P / ks; atol = 1e-8) for (t, w, u2) in path)           # and so does the load point
    ts = first.(path)
    @test maximum(t for (t, w, _) in path if w <= h) ≈ Ppk / P rtol = 2e-2                # past the peak (limit point)
    @test minimum(ts) < 0                                                                 # and into negative load
    @test any(diff(last.(path)) .< 0)                                                     # the load point snaps back
end

@testset "STOP file, checkpoint and resume, replay" begin
    dir = mktempdir(); base = joinpath(dir, "run"); ck = joinpath(dir, "run.ckpt")
    δ(t) = 0.08 * t
    ref_prob, ref_st = plastic_chain(δ)
    ref = solve!(ref_prob; steps = StepControl(Δt = 0.05, Δt_max = 0.05), rtol = 1e-10)

    prob, st = plastic_chain(δ); nsteps = Ref(0)
    part = solve!(prob; steps = StepControl(Δt = 0.05, Δt_max = 0.05), rtol = 1e-10, base = base, checkpoint = ck,
                  callback = (t, u) -> (nsteps[] += 1; nsteps[] == 7 && touch(base * ".STOP"); "col"))
    @test part.stopped && part.reason == "STOP file" && length(part.t) == 8 && isfile(ck)
    sta = read(base * ".sta", String)
    @test occursin("END: STOP file", sta) && count(==('\n'), sta) == 9 && occursin("col", sta)
    @test occursin("converged", read(base * ".msg", String))
    rm(base * ".STOP")

    prob2, st2 = plastic_chain(δ)                        # a new process: fresh model, state from the checkpoint
    rest = solve!(prob2; steps = StepControl(Δt = 0.05, Δt_max = 0.05), rtol = 1e-10, base = base, checkpoint = ck, resume = true)
    @test rest.converged && rest.t ≈ ref.t
    @test isapprox(rest.u, ref.u; rtol = 1e-9) && isapprox(st2.ep, ref_st.ep; rtol = 1e-9)

    prob3, _ = plastic_chain(δ); targets = [0.1, 0.25, 0.3, 0.7, 1.0]
    rep = solve!(prob3; steps = StepControl(Δt = 0.01), rtol = 1e-10, t_targets = targets)
    @test rep.t[2:end] ≈ targets && isapprox(rep.u, ref.u; rtol = 1e-8)
end

@testset "cut-backs and step-back recovery" begin
    # a model that cannot leave the state committed at t = 0.5 (stand-in for a contact or friction kink): every increment
    # from there fails, so the solver has to go back one increment and arrive somewhere else
    prob0, st = plastic_chain(t -> 0.08 * t); committed = Ref(0.0); bad = Ref(0)
    stuck(t) = abs(committed[] - 0.5) < 1e-9 && t > committed[]
    prob = IncrementalProblem(K = prob0.K,
        residual! = (r, u, t) -> (prob0.residual!(r, u, t); stuck(t) && (r .= NaN; bad[] += 1); nothing),
        tangent! = (K, r, u, t) -> (prob0.tangent!(K, r, u, t); stuck(t) && (r .= NaN; bad[] += 1); nothing),
        prescribe! = prob0.prescribe!, commit! = (u, t) -> (prob0.commit!(u, t); committed[] = t; nothing),
        save_state = () -> (prob0.save_state(), committed[]), load_state! = s -> (prob0.load_state!(s[1]); committed[] = s[2]; nothing),
        force_scale = prob0.force_scale)
    dir = mktempdir()
    plain = solve!(prob; steps = StepControl(Δt = 0.1, Δt_max = 0.1, Δt_min = 1e-3), rtol = 1e-10)
    @test !plain.converged && plain.t[end] ≈ 0.5                       # without step-back the run dies there

    st.ep .= 0; st.al .= 0; committed[] = 0.0
    out = solve!(prob; steps = StepControl(Δt = 0.1, Δt_max = 0.1, Δt_min = 1e-3, stepback = true), rtol = 1e-10, base = joinpath(dir, "sb"))
    @test out.converged && out.t[end] ≈ 1.0 && !(0.5 in out.t)
    @test occursin("STEPBACK", read(joinpath(dir, "sb.sta"), String))
    ref_prob, ref_st = plastic_chain(t -> 0.08 * t)
    ref = solve!(ref_prob; steps = StepControl(Δt = 0.05, Δt_max = 0.05), rtol = 1e-10)
    @test isapprox(out.u, ref.u; rtol = 1e-8) && isapprox(st.ep, ref_st.ep; rtol = 1e-8)   # same final state as an undisturbed run
    @test_throws ErrorException solve!(cubic_chain(3)[1]; steps = StepControl(stepback = true))
end

@testset "line search uses the residual only" begin
    # a stiffening spring from far away: the full Newton step overshoots, shorter trial steps call residual! only
    K = sparse(fill(1.0, 1, 1)); nres = Ref(0); ntan = Ref(0)
    rfun(u, t) = atan(5 * u[1]) - 1.2 * t
    prob = IncrementalProblem(K = K, residual! = (r, u, t) -> (nres[] += 1; r[1] = rfun(u, t); nothing),
        tangent! = (K, r, u, t) -> (ntan[] += 1; r[1] = rfun(u, t); K[1, 1] = 5 / (1 + 25 * u[1]^2); nothing))
    out = solve!(prob; u0 = [2.0], control = LoadControl(predictor = false), steps = StepControl(Δt = 1.0, Δt_max = 1.0), rtol = 1e-10, max_line_search = 8)
    @test out.converged && isapprox(out.u[1], tan(1.2) / 5; rtol = 1e-8)
    @test out.n_residual > 0 && out.n_residual == nres[] && out.n_tangent == ntan[]
end

"two shallow snap-through trusses side by side under the same load factor (dofs 1, 2 and 3, 4), with apex heights h1 and h2"
function snap_pair(; h1 = 1.0, h2 = 1.1, EA = 1000.0, b = 10.0, ks = 0.5, P = 1.0)
    trusses = [(h, sqrt(b^2 + h^2)) for h in (h1, h2)]
    g(k, w) = (h = trusses[k][1]; L0 = trusses[k][2]; 2 * EA * (w^2 - 2h * w) / (2 * L0^2) * (w - h) / L0)
    dg(k, w) = (h = trusses[k][1]; L0 = trusses[k][2]; EA / L0^3 * ((2w - 2h) * (w - h) + (w^2 - 2h * w)))
    K = sparse(kron(Matrix(1.0I, 2, 2), ones(2, 2)))
    function fill!(K, r, u, t, tangent)
        for k in 1:2
            i, j = 2k - 1, 2k
            r[i] = g(k, u[i]) - ks * (u[j] - u[i]); r[j] = ks * (u[j] - u[i]) - P * t
            tangent && (K[i, i] = dg(k, u[i]) + ks; K[i, j] = -ks; K[j, i] = -ks; K[j, j] = ks)
        end
        return nothing
    end
    return IncrementalProblem(K = K, residual! = (r, u, t) -> fill!(K, r, u, t, false), tangent! = (K, r, u, t) -> fill!(K, r, u, t, true)), (g, ks, P)
end

@testset "displacement control by the larger of two groups" begin
    # control by the two apexes: the lower truss (h = 1) deflects more, peaks first and snaps; the other one unloads
    prob, (g, ks, P) = snap_pair(); path = Tuple{Float64,Vector{Float64}}[]
    ctl = DisplacementControl([([1], [1.0]), ([3], [1.0])])
    out = solve!(prob; control = ctl, steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 1.9),
                 rtol = 1e-10, callback = (t, u) -> (push!(path, (t, copy(u))); nothing))
    @test out.converged && out.s[end] ≈ 1.9
    @test all(isapprox(t * P, g(1, u[1]); atol = 1e-8) && isapprox(t * P, g(2, u[3]); atol = 1e-8) for (t, u) in path)   # both in equilibrium
    @test all(u[1] >= u[3] - 1e-12 for (t, u) in path)                      # the lower truss deflects more: it is in charge
    @test out.t_max ≈ maximum(g(1, w) for w in range(0, 1, 2001)) / P rtol = 2e-2       # through the peak of the lower truss
    ipk = argmax(first.(path))
    @test minimum(first.(path[ipk:end])) < 0.9 * out.t_max                  # past it the load falls,
    @test minimum(u[3] for (t, u) in path[ipk:end]) < path[ipk][2][3]        # and the other truss unloads
    # further on, the snapped truss stiffens and reloads past the other truss's peak: that one snaps too, overtakes,
    # and takes over the control
    prob, _ = snap_pair(); path = Tuple{Float64,Vector{Float64}}[]; dir = mktempdir()
    out = solve!(prob; control = ctl, steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4), rtol = 1e-10, base = joinpath(dir, "pair"),
                 callback = (t, u) -> (push!(path, (t, copy(u))); nothing))
    @test out.converged && out.s[end] ≈ 2.4 && path[end][2][3] ≈ 2.4 && path[end][2][3] > path[end][2][1]
    @test all(isapprox(t * P, g(1, u[1]); atol = 1e-8) && isapprox(t * P, g(2, u[3]); atol = 1e-8) for (t, u) in path)
    gcol = [parse(Int, split(l)[7]) for l in eachline(joinpath(dir, "pair.sta")) if occursin(r"^\s+\d+\s+\d+\s", l)]
    @test gcol[1] == 1 && gcol[end] == 2
    @test_throws ErrorException DisplacementControl([([1, 2], [1.0])])
end

@testset "stop on load drop, acceptance check, fresh tangent" begin
    dir = mktempdir()
    prob, _ = snap_truss()
    ref = solve!(prob; control = DisplacementControl(1), steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4), rtol = 1e-10)
    prob, _ = snap_truss()
    drop = solve!(prob; control = DisplacementControl(1), steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4), rtol = 1e-10,
                  stop_drop = 0.8, base = joinpath(dir, "drop"))
    @test drop.converged && startswith(drop.reason, "load fell") && drop.t[end] <= 0.8 * drop.t_max && drop.t[end - 1] > 0.8 * drop.t_max
    @test occursin("peak LPF", read(joinpath(dir, "drop.sta"), String))

    prob, _ = snap_truss(); nacc = Ref(0)
    chk = solve!(prob; control = DisplacementControl(1), steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4), rtol = 1e-10, base = joinpath(dir, "acc"),
                 accept = (u, t, Δ) -> (nacc[] += 1; (Δ <= 0.02 + 1e-12, "increment larger than 0.02")))
    @test chk.converged && chk.s[end] ≈ 2.4 && all(diff(chk.s) .<= 0.02 + 1e-12) && nacc[] > length(chk.s) - 1
    @test occursin("rejected: increment larger than 0.02", read(joinpath(dir, "acc.msg"), String))

    prob, (g, ks, P) = snap_truss(); path = Tuple{Float64,Float64}[]
    fresh = solve!(prob; control = DisplacementControl(1), steps = StepControl(Δt = 0.05, Δt_max = 0.1, t_end = 2.4), rtol = 1e-10,
                   refresh_tangent = true, line_search_tangent = true, fhat = [0.0, P], callback = (t, u) -> (push!(path, (t, u[1])); nothing))
    @test fresh.converged && fresh.n_residual == 0 && all(isapprox(t * P, g(w); atol = 1e-8) for (t, w) in path)
    @test fresh.t_max ≈ ref.t_max rtol = 1e-2
end

@testset "stagnation acceptance" begin
    # a residual with a tiny high-frequency ripple that the tangent leaves out (stand-in for contact or friction
    # switching): Newton cannot get below the ripple, so a tight tolerance fails without rtol_stag
    k, c, P, η, ω = 100.0, 4000.0, 50.0, 1e-5, 1e9
    rf(u, t) = k * u[1] + c * u[1]^3 - P * t + η * sin(ω * u[1])
    mk(memo) = IncrementalProblem(K = sparse(fill(1.0, 1, 1)),
        residual! = (r, u, t) -> (r[1] = rf(u, t) + (memo && u[1] in seen ? 1.0 : 0.0); push!(seen, u[1]); nothing),
        tangent! = (K, r, u, t) -> (r[1] = rf(u, t) + (memo && u[1] in seen ? 1.0 : 0.0); push!(seen, u[1]); K[1, 1] = k + 3c * u[1]^2; nothing),
        commit! = (u, t) -> empty!(seen), restore! = () -> empty!(seen),       # `seen` holds the points of this attempt only
        force_scale = (u, t) -> P)
    seen = Set{Float64}(); steps = StepControl(Δt = 0.1, Δt_max = 0.25, Δt_min = 1e-3)
    tight = solve!(mk(false); steps, rtol = 1e-12)
    @test !tight.converged
    empty!(seen); dir = mktempdir()
    out = solve!(mk(false); steps, rtol = 1e-12, rtol_stag = 1e-5, base = joinpath(dir, "stag"), describe_dof = i -> "dof $i")
    e = 0.1; for _ in 1:60; e -= (k * e + c * e^3 - P) / (k + 3c * e^2); end
    @test out.converged && out.n_stag > 0 && isapprox(out.u[1], e; rtol = 1e-6)
    msg = read(joinpath(dir, "stag.msg"), String)
    @test occursin("accepted: Newton stagnated", msg) && occursin("r = ", msg) && occursin("accepted on stagnation", read(joinpath(dir, "stag.sta"), String))
    # a model whose state moves when the same point is evaluated again: the re-check refuses the acceptance
    empty!(seen)
    moved = solve!(mk(true); steps, rtol = 1e-12, rtol_stag = 1e-5, base = joinpath(dir, "moved"))
    @test moved.n_stag == 0 && occursin("not accepted", read(joinpath(dir, "moved.msg"), String))
end

@testset "threaded cell loop" begin
    groups = [collect(1:1000), collect(1001:1037), collect(1038:5000)]
    hits = zeros(Int, 5000); tasks = zeros(Int, 5000)
    batched_foreach((k, i) -> (hits[i] += 1; tasks[i] = k), groups; batch = 64, ntasks = 4)
    @test all(==(1), hits) && all(1 .<= tasks .<= 4)
    hits .= 0
    batched_foreach((k, i) -> (hits[i] += 1), collect(1:5000); batch = 7)
    @test all(==(1), hits)
    cfg = configure_threads()
    @test cfg.blas == 1 && cfg.julia == Threads.nthreads()
    w = zeros(8); kernel!(w, x) = (for i in eachindex(w); w[i] = x * i; end; nothing)
    @test allocated_bytes(kernel!, w, 2.0) == 0
    @test allocated_bytes(x -> collect(1:x), 100) > 0
end
