module FastFEASolverPardisoExt

import Pardiso
using SparseArrays, LinearAlgebra
import FastFEASolver: AbstractLinearSolver, SolverStats, factorize!, backsolve!

mutable struct PardisoState <: AbstractLinearSolver
    ps::Pardiso.MKLPardisoSolver
    Ki::Union{Nothing,SparseMatrixCSC{Float64,Int32}}     # Int32 index copy; shares its values with the caller's matrix
    pattern::Any
    check::Float64
    work::Vector{Float64}
    stats::SolverStats
end

function make_pardiso(; threads::Int = Threads.nthreads(), reproducible::Bool = true, check::Real = 1e-8)
    ps = Pardiso.MKLPardisoSolver()
    Pardiso.set_nprocs!(ps, threads)
    Pardiso.set_matrixtype!(ps, Pardiso.REAL_NONSYM)
    Pardiso.pardisoinit(ps)
    Pardiso.fix_iparm!(ps, :N)
    Pardiso.set_iparm!(ps, 12, 2)                      # the CSC arrays are the CSR arrays of the transpose: solve the transposed system
    reproducible && Pardiso.set_iparm!(ps, 34, threads)
    return PardisoState(ps, nothing, nothing, check, Float64[], SolverStats())
end

function factorize!(s::PardisoState, K::SparseMatrixCSC{Float64}, pattern)
    n = size(K, 1)
    same = s.Ki !== nothing && s.pattern == pattern && nnz(s.Ki) == nnz(K) && size(s.Ki, 1) == n
    if same
        s.Ki.nzval === K.nzval || copyto!(s.Ki.nzval, K.nzval)
    else
        if s.Ki !== nothing
            Pardiso.set_phase!(s.ps, Pardiso.RELEASE_ALL); Pardiso.pardiso(s.ps)
        end
        s.Ki = SparseMatrixCSC{Float64,Int32}(n, n, Int32.(K.colptr), Int32.(K.rowval), K.nzval)
        s.pattern = pattern; s.work = zeros(n)
        Pardiso.set_phase!(s.ps, Pardiso.ANALYSIS)
        Pardiso.pardiso(s.ps, s.work, s.Ki, zeros(n))
        s.stats.analyses += 1
    end
    Pardiso.set_phase!(s.ps, Pardiso.NUM_FACT)
    Pardiso.pardiso(s.ps, s.work, s.Ki, zeros(n))
    s.stats.factorizations += 1
    return s
end

function backsolve!(s::PardisoState, x, b)
    Pardiso.set_phase!(s.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    Pardiso.pardiso(s.ps, x, s.Ki, Vector{Float64}(b))
    return x
end

end
