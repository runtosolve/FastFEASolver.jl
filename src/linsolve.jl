# Linear solvers. Each keeps its factorization object between calls and repeats the symbolic analysis only when the
# sparsity pattern changes (the caller's `pattern` value changes, or the matrix has a different number of entries).
# Every solution is checked: a relative residual above `check` is solved again with a fresh UMFPACK factorization.

abstract type AbstractLinearSolver end

mutable struct SolverStats
    analyses::Int            # symbolic analyses (pattern changes + 1)
    factorizations::Int
    solves::Int
    fallbacks::Int           # solutions that failed the residual check
    worst_residual::Float64
end
SolverStats() = SolverStats(0, 0, 0, 0, 0.0)

function check_solution!(s::AbstractLinearSolver, x, K, b)
    s.stats.solves += 1
    s.check > 0 || return x
    nb = norm(b)
    rel = nb > 0 ? norm(K * x .- b) / nb : 0.0
    s.stats.worst_residual = max(s.stats.worst_residual, isfinite(rel) ? rel : Inf)
    if !(rel < s.check)
        s.stats.fallbacks += 1
        x .= lu(K) \ b
    end
    return x
end

same_pattern(s, K, pattern) = s.F !== nothing && s.pattern == pattern && s.nnz == nnz(K) && s.n == size(K, 1)

"""
    UMFPACKSolver(; check = 1e-8)

Sparse LU (UMFPACK, in Julia's standard library) for any square matrix. The symbolic factorization is reused while
the pattern is unchanged.
"""
mutable struct UMFPACKSolver <: AbstractLinearSolver
    F::Any
    pattern::Any
    nnz::Int
    n::Int
    check::Float64
    stats::SolverStats
end
UMFPACKSolver(; check::Real = 1e-8) = UMFPACKSolver(nothing, nothing, 0, 0, check, SolverStats())

function factorize!(s::UMFPACKSolver, K::SparseMatrixCSC, pattern)
    if same_pattern(s, K, pattern)
        lu!(s.F, K)
    else
        s.F = lu(K); s.pattern = pattern; s.nnz = nnz(K); s.n = size(K, 1); s.stats.analyses += 1
    end
    s.stats.factorizations += 1
    return s
end
backsolve!(s::UMFPACKSolver, x, b) = ldiv!(x, s.F, b)

"""
    CholmodSolver(; shift = 0.0, check = 1e-8)

Sparse Cholesky (CHOLMOD) for a symmetric positive definite matrix; `shift` is added to the diagonal. The symbolic
factorization is reused while the pattern is unchanged. A matrix that is not positive definite is solved with UMFPACK
for that call (counted in `stats.fallbacks`).
"""
mutable struct CholmodSolver <: AbstractLinearSolver
    F::Any
    pattern::Any
    nnz::Int
    n::Int
    shift::Float64
    check::Float64
    ok::Bool
    lu::Any
    stats::SolverStats
end
CholmodSolver(; shift::Real = 0.0, check::Real = 1e-8) = CholmodSolver(nothing, nothing, 0, 0, shift, check, true, nothing, SolverStats())

function factorize!(s::CholmodSolver, K::SparseMatrixCSC, pattern)
    A = Symmetric(K)
    try
        if same_pattern(s, K, pattern)
            cholesky!(s.F, A; shift = s.shift)
        else
            s.F = cholesky(A; shift = s.shift); s.pattern = pattern; s.nnz = nnz(K); s.n = size(K, 1); s.stats.analyses += 1
        end
        s.ok = true
    catch e
        e isa PosDefException || rethrow()
        s.ok = false; s.lu = lu(K); s.stats.fallbacks += 1
    end
    s.stats.factorizations += 1
    return s
end
backsolve!(s::CholmodSolver, x, b) = (x .= (s.ok ? s.F : s.lu) \ b; x)

"""
    MKLPardiso(; threads = Threads.nthreads(), reproducible = true, check = 1e-8)

MKL Pardiso, multithreaded. Needs `import Pardiso` (the solver lives in a package extension; `import`, because Pardiso.jl also exports a `solve!`). The analysis phase
(ordering and symbolic factorization, which does not speed up with threads) runs once per sparsity pattern; each call
then repeats only the numerical factorization and the solve. `reproducible = true` turns on MKL's conditional
numerical reproducibility, so a run repeats bit for bit with the same thread count (also set `MKL_CBWR=AVX2` in the
environment before Julia starts).
"""
function MKLPardiso(; kwargs...)
    ext = Base.get_extension(@__MODULE__, :FastFEASolverPardisoExt)
    ext === nothing && error("MKLPardiso needs the Pardiso package: add it to the project and run `import Pardiso` first")
    return ext.make_pardiso(; kwargs...)
end

"""
    linsolve!(solver, x, K, b; pattern = 0) -> x

Factorize `K` and solve `K x = b`. `pattern` is any value that changes when the sparsity pattern of `K` changes.
"""
function linsolve!(s::AbstractLinearSolver, x::AbstractVector, K::SparseMatrixCSC, b::AbstractVector; pattern = 0)
    factorize!(s, K, pattern)
    backsolve!(s, x, b)
    return check_solution!(s, x, K, b)
end

"""
    resolve!(solver, x, K, b) -> x

Solve with the factorization of the last `linsolve!` call (`K` unchanged since): a second right-hand side.
"""
function resolve!(s::AbstractLinearSolver, x::AbstractVector, K::SparseMatrixCSC, b::AbstractVector)
    backsolve!(s, x, b)
    return check_solution!(s, x, K, b)
end
