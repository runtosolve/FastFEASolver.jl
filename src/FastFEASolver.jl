"""
FastFEASolver: the incremental Newton loop and the sparse linear solve of an implicit nonlinear finite element
analysis, written once. A project supplies its residual and tangent functions; this package supplies increment
control, line search, recovery, linear solvers that reuse their symbolic analysis, monitoring files, checkpoints and a
threaded cell loop.
"""
module FastFEASolver

using LinearAlgebra, SparseArrays, Printf, Serialization

export IncrementalProblem, solve!, StepControl, LoadControl, DisplacementControl
export UMFPACKSolver, CholmodSolver, MKLPardiso, linsolve!, resolve!
export batched_foreach, configure_threads, allocated_bytes

include("linsolve.jl")
include("problem.jl")
include("solve.jl")
include("threads.jl")

end
