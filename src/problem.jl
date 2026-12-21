noop_commit(u, t) = nothing
noop_restore() = nothing
noop_prescribe(u, t) = u
zero_pattern() = 0

"""
    IncrementalProblem(; K, residual!, tangent!, kwargs...)

What a project gives the solver. `u` is the vector of unknowns and `t` the pseudo-time (load factor).

Required:
- `K`: a sparse matrix with the sparsity pattern of the tangent (its values are overwritten).
- `residual!(r, u, t)`: fill `r` with internal force minus external force at `(u, t)`. No tangent: this is what the
  line search calls, so make it as cheap as the model allows.
- `tangent!(K, r, u, t)`: fill `K` with ∂r/∂u and `r` with the residual.

Constrained dofs are the project's business: give them a zero residual and an identity row and column in `K`.

Optional:
- `prescribe!(u, t)`: write prescribed displacements for pseudo-time `t` into `u` (supports, a cyclic protocol).
- `commit!(u, t)`: an increment converged; accept the trial plastic, contact and fastener state.
- `restore!()`: an increment failed; discard the trial state.
- `save_state()` and `load_state!(state)`: return, and put back, a copy of the committed state. Needed for
  step-back recovery and for checkpoints of models with history.
- `pattern()`: any value that changes when the sparsity pattern of `K` changes (e.g. a contact pair opens). The
  linear solver repeats its symbolic analysis only then. Default: the pattern never changes.
- `force_scale(u, t)`: the force that the relative tolerance refers to, e.g. `max(‖f_int‖, ‖f_ext‖)`. Default: the
  largest residual seen at the start of an increment.
"""
struct IncrementalProblem{R,T,P,C,S,SV,LD,PT,FS}
    K::SparseMatrixCSC{Float64,Int}
    residual!::R
    tangent!::T
    prescribe!::P
    commit!::C
    restore!::S
    save_state::SV
    load_state!::LD
    pattern::PT
    force_scale::FS
end
function IncrementalProblem(; K, residual!, tangent!, prescribe! = noop_prescribe, commit! = noop_commit, restore! = noop_restore,
                            save_state = nothing, load_state! = nothing, pattern = zero_pattern, force_scale = nothing)
    (save_state === nothing) == (load_state! === nothing) || error("give both save_state and load_state!, or neither")
    return IncrementalProblem(K, residual!, tangent!, prescribe!, commit!, restore!, save_state, load_state!, pattern, force_scale)
end

"""
    StepControl(; Δt = 0.01, Δt_min = 1e-5, Δt_max = 0.05, t_end = 1.0, kwargs...)

Increment control.

- `grow_after = 5`, `grow = 1.5`: an increment that converges in at most `grow_after` iterations makes the next one
  `grow` times larger (up to `Δt_max`).
- `adaptive = false`: instead, size the next increment from the iteration count, `Δt × min(grow, √(target / iterations))`,
  with `target = 6`.
- `cut = 4.0`: a failed increment is retried `cut` times smaller; the run ends when it falls below `Δt_min`.
- `breakpoints = []`: pseudo-times the increments must land on (e.g. the reversals of a cyclic protocol).
- `stepback = false`: after `stepback_after = 3` failed tries from one converged state (or an increment below
  `Δt_min`), go back to the converged state before it and retake that increment `stepback_factor = 0.5` times its
  size, at most `max_stepbacks = 10` times. The problem needs `save_state` and `load_state!`.
"""
Base.@kwdef struct StepControl
    Δt::Float64 = 0.01
    Δt_min::Float64 = 1e-5
    Δt_max::Float64 = 0.05
    t_end::Float64 = 1.0
    grow_after::Int = 5
    grow::Float64 = 1.5
    adaptive::Bool = false
    target::Int = 6
    cut::Float64 = 4.0
    breakpoints::Vector{Float64} = Float64[]
    stepback::Bool = false
    stepback_after::Int = 3
    stepback_factor::Float64 = 0.5
    stepback_min::Float64 = 0.0
    max_stepbacks::Int = 10
end

"""
    LoadControl(; predictor = true)

The pseudo-time `t` is advanced by the increments; loads and prescribed displacements follow `t` through the
problem's `residual!` and `prescribe!`. `predictor`: start each increment from the last one's displacement change,
scaled to the new increment size.
"""
Base.@kwdef struct LoadControl
    predictor::Bool = true
end

"""
    DisplacementControl(dofs, weights = ones(length(dofs)))

Displacement control with the load factor as an unknown (Batoz and Dhatt 1979). The external load must be
proportional to `t`, so that the residual is `g(u) − t f̂`. Each increment prescribes the change of the control
displacement `s = Σ weights[i] u[dofs[i]]`, and Newton solves for `u` and `t` together, with two right-hand sides per
factorization. `t` can fall: the solver passes a limit point and follows the unloading branch.

With this control `StepControl`'s `Δt`, `Δt_min`, `Δt_max`, `t_end` and `breakpoints` are in units of `s`.
"""
struct DisplacementControl
    dofs::Vector{Int}
    weights::Vector{Float64}
end
DisplacementControl(dofs::AbstractVector{<:Integer}) = DisplacementControl(collect(Int, dofs), ones(length(dofs)))
DisplacementControl(dof::Integer) = DisplacementControl([Int(dof)], [1.0])
DisplacementControl(dofs::AbstractVector{<:Integer}, w::AbstractVector{<:Real}) = DisplacementControl(collect(Int, dofs), collect(Float64, w))
control_value(c::DisplacementControl, u) = sum(c.weights[i] * u[c.dofs[i]] for i in eachindex(c.dofs))
