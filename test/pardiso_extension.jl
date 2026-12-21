# Test of the MKL Pardiso extension. Not part of runtests.jl, because MKL exists only for Intel/AMD processors.
# Run it on such a machine (or with an Intel build of Julia under Rosetta on an Apple Silicon Mac, where MKL_jll must
# be held at 2023.2, the last version with a macOS build):
#
#     julia test/pardiso_extension.jl
#
using Pkg; Pkg.activate(mktempdir()); Pkg.develop(path = dirname(@__DIR__)); Pkg.add("Pardiso")
Sys.isapple() && Pkg.add(name = "MKL_jll", version = "2023.2")
import Pardiso; using FastFEASolver, SparseArrays, LinearAlgebra, Test
println("MKL Pardiso available: ", Pardiso.mkl_is_available(), "  Pardiso.jl ", pkgversion(Pardiso))
@testset "Pardiso extension" begin
    n = 2000
    A = spdiagm(-1 => -ones(n - 1), 0 => 2.5 * ones(n), 1 => -1.3 * ones(n - 1), 7 => 0.2 * ones(n - 7)); b = collect(1.0:n); x = zeros(n)   # unsymmetric
    S = MKLPardiso(threads = 2)
    linsolve!(S, x, A, b); @test norm(A * x - b) < 1e-9 * norm(b)
    A2 = copy(A); A2.nzval .*= 3.0
    linsolve!(S, x, A2, b); @test norm(A2 * x - b) < 1e-9 * norm(b)
    @test S.stats.analyses == 1 && S.stats.factorizations == 2 && S.stats.fallbacks == 0
    resolve!(S, x, A2, 2b); @test norm(A2 * x - 2b) < 1e-9 * norm(b)
    B = A2 + sparse([1, n], [n, 1], [0.1, 0.1], n, n)
    linsolve!(S, x, B, b); @test S.stats.analyses == 2 && norm(B * x - b) < 1e-9 * norm(b) && S.stats.fallbacks == 0
    A2.nzval .*= 0.5; linsolve!(S, x, A2, b; pattern = 0)        # back to the first pattern, values changed in place
    @test norm(A2 * x - b) < 1e-9 * norm(b) && S.stats.fallbacks == 0
    # in the Newton loop: nonlinear spring chain, against UMFPACK
    function chain(n; k = 100.0, c = 4000.0, P = 50.0)
        K = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
        function f!(K, r, u, t, tan)
            r .= 0; tan && (K.nzval .= 0)
            for i in 1:n
                e = u[i] - (i == 1 ? 0.0 : u[i-1]); q = k * e + c * e^3; kt = k + 3c * e^2
                r[i] += q; i > 1 && (r[i-1] -= q)
                tan && (K[i, i] += kt; i > 1 && (K[i-1, i-1] += kt; K[i, i-1] -= kt; K[i-1, i] -= kt))
            end
            r[n] -= P * t; nothing
        end
        IncrementalProblem(K = K, residual! = (r, u, t) -> f!(K, r, u, t, false), tangent! = (K, r, u, t) -> f!(K, r, u, t, true))
    end
    o1 = solve!(chain(300); linsolve = UMFPACKSolver(), steps = StepControl(Δt = 0.1, Δt_max = 0.25), rtol = 1e-10)
    o2 = solve!(chain(300); linsolve = MKLPardiso(threads = 2), steps = StepControl(Δt = 0.1, Δt_max = 0.25), rtol = 1e-10)
    @test o2.converged && isapprox(o1.u, o2.u; rtol = 1e-8) && o2.solver.analyses == 1 && o2.solver.fallbacks == 0
end
