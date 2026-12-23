# FastFEASolver

The incremental Newton loop and the sparse linear solve of an implicit nonlinear finite element analysis, written once.

A project keeps its own elements, contact and connectors and hands the solver two functions, a residual and a tangent.
FastFEASolver supplies the rest: increment control, line search, recovery from increments that will not converge,
linear solvers that reuse their symbolic analysis, monitoring files, checkpoints, and a threaded cell loop. It does not
depend on any finite element package (it works with Ferrite.jl models and with hand-written ones).

It collects what made RunToSolve's shell models with plasticity, contact and fasteners run fast: on a 640,000-dof model
one Newton iteration went from 67 s to about 2 s, and a 30 h run to 20 min with the same answers.

## Install

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/runtosolve/RunToSolveJuliaRegistry"))
Pkg.add("FastFEASolver")
```

## Use

```julia
using FastFEASolver

problem = IncrementalProblem(
    K          = K,                               # sparse matrix with the tangent's sparsity pattern
    residual!  = (r, u, t) -> ...,                # internal − external force at (u, t); no tangent
    tangent!   = (K, r, u, t) -> ...,             # tangent and residual
    prescribe! = (u, t) -> ...,                   # optional: prescribed displacements at pseudo-time t
    commit!    = (u, t) -> ...,                   # optional: accept the trial plastic / contact state
    restore!   = () -> ...,                       # optional: discard it
    save_state = () -> ..., load_state! = s -> ...,   # optional: copy of the committed state (step-back, checkpoints)
    pattern    = () -> ...,                       # optional: a value that changes when K's sparsity pattern changes
    force_scale = (u, t) -> ...)                  # optional: the force the relative tolerance refers to

out = solve!(problem;
    steps    = StepControl(Δt = 0.01, Δt_max = 0.05, t_end = 1.0, stepback = true),
    linsolve = CholmodSolver(),                   # or UMFPACKSolver(), MKLPardiso(threads = 8)
    base     = "results/run1",                    # run1.sta, run1.msg; `touch results/run1.STOP` ends the run cleanly
    checkpoint = "results/run1.ckpt", resume = true,
    callback = (t, u) -> ...)                     # after every converged increment

out.t, out.iterations, out.u, out.converged, out.reason, out.solver
```

Constrained dofs are the project's business: give them a zero residual and an identity row and column in `K`.

### Control

- `LoadControl()` (default): the pseudo-time `t` advances; loads and prescribed displacements follow it through
  `residual!` and `prescribe!`. This covers load control and prescribed-displacement protocols, including cyclic ones
  (`StepControl(breakpoints = [...])` makes increments land on the reversals).
- `DisplacementControl(dofs, weights)`: the load factor is an unknown (Batoz and Dhatt 1979). Each increment prescribes
  the change of a control displacement and Newton solves for the displacements and the load factor together, with two
  right-hand sides per factorization. The run passes a limit point and follows the unloading branch. The external load
  must be proportional to `t`.
- `DisplacementControl([(dofs₁, w₁), (dofs₂, w₂), ...])`: several control groups. At the start of every increment the
  group with the largest value controls it, read again from the committed displacements. With one group per support
  (or per local failure zone), the zone that softens drives the run down the falling branch while the others unload;
  one summed group can snap back there instead, because the unloading zones spring back as fast as the failing one
  deforms. With more than one group the `.sta` file shows the group in charge of each increment.

### Options for hard runs

Contact, friction and plasticity give residual floors and sudden state changes that plain Newton does not get past.
These `solve!` keywords are all off by default:

| Keyword | Effect |
|---|---|
| `rtol_stag`, `stag_ratio = 0.9` | Accept an increment whose iterations stagnate (a step reduces the residual by less than `stag_ratio`) once the residual is below `rtol_stag × scale`. The state is evaluated again at the accepted iterate and accepted only if it is still below; each acceptance goes to the `.msg` file, their number to `out.n_stag`. |
| `accept = (u, t, Δ) -> (ok, note)` | Physical check of a converged state before it is committed, e.g. how much plastic strain one increment may add. A rejected increment is cut as if it had not converged; `note` goes to the `.msg` file. |
| `stop_drop` | End the run when the load factor has fallen to this fraction of its largest value (clearly past the peak). `out.t_max` is the largest load factor. |
| `refresh_tangent = true` | Displacement control: each increment starts from a fresh tangent at the committed state, and the predictor also removes the residual left there (two solves). |
| `line_search_tangent = true` | Line-search trials call `tangent!` instead of `residual!`, so the accepted trial's tangent is ready for the next iteration. For models whose residual call also updates internal state. |
| `best_trial = true` (default) | When every line-search trial is worse than the current iterate, take the least bad one, not the last. |
| `fhat` | Displacement control: the load pattern (external load per unit `t`, zero at constrained dofs). Default: found from two residual calls. |
| `control_tol(Δ, s)`, `control_tol_stag(Δ, s)` | Displacement control: how close the control value must be to its target, for convergence and for a stagnation acceptance. |
| `on_converged(nit)`, `on_stepback()` | Called after each converged increment (e.g. to write results) and after a step-back (e.g. to drop the stored results of the discarded increment). |
| `describe_dof = i -> "..."`, `big_du` | Name the five largest corrections of a Newton step larger than `big_du`, and the five largest residuals left at a stagnation acceptance, in the `.msg` file. |

Example: a shell model with two frictional contact pairs and plastic supports (0.7 to 1.0 million dofs) reached its real
peak and the falling branch with displacement control by the larger of two support deflections, `rtol = 1e-4`,
`rtol_stag = 1e-3` to `5e-3`, a plastic-strain `accept` check, `refresh_tangent`, `line_search_tangent`,
`diverge_after = 2` and `stepback = true`.

### Linear solvers

| Solver | For | Notes |
|---|---|---|
| `UMFPACKSolver()` | any matrix | Julia's built-in sparse LU; the baseline |
| `CholmodSolver(shift = 0)` | symmetric positive definite | built in; falls back to LU for a call when the matrix is not positive definite |
| `MKLPardiso(threads = 8)` | any matrix | multithreaded; needs `import Pardiso` and an Intel/AMD processor |

All three repeat the symbolic analysis only when the sparsity pattern changes (the problem's `pattern()` value changes,
or the matrix has a different number of entries), and check every solution: a relative residual above `1e-8` is solved
again with a fresh LU and counted in `stats.fallbacks`. `linsolve!(solver, x, K, b)` and `resolve!` can be used on
their own.

`MKLPardiso` runs in reproducible mode by default (MKL conditional numerical reproducibility; also set
`MKL_CBWR=AVX2` before Julia starts). Write `import Pardiso`, not `using Pardiso`: Pardiso.jl exports its own `solve!`.

### Threaded assembly

```julia
configure_threads()                                # BLAS threads to 1; start Julia with `julia -t 8`
_, colors = Ferrite.create_coloring(grid)          # cells of one colour share no node
batched_foreach(colors; batch = 64) do task, cell
    element!(workspace[task], cell)                # one workspace and assembler per task
    assemble!(assembler[task], ...)
end
@test allocated_bytes(element!, workspace[1], 1) == 0
```

Tasks take batches of cells from a shared counter, so cells of unequal cost do not leave tasks idle.

## What makes a run fast

Measured on shell models of 380,000 to 640,000 dofs (20 to 37 million matrix entries). The phase-by-phase timings at 1 to 32
threads and the full list of guidelines are in [docs/multithreading_guidelines.md](docs/multithreading_guidelines.md).
In short:

1. **Replace the default solver first.** Pardiso was 7 to 12 times faster than a fresh UMFPACK factorization.
2. **Reuse the symbolic analysis.** Pardiso's analysis was 4.0 s of a 5.0 s solve and does not speed up with threads;
   factorization and solve alone were 0.9 s at 16 threads. Keep the sparsity pattern fixed (explicit zeros for
   inactive contact) so the analysis runs once.
3. **Fix allocation in the element before adding threads.** An element that allocated 430 kB per call gave 3.4x from
   16 threads, because garbage collection stops every thread. The allocation-free version was 13x faster on one thread.
4. **No BLAS calls inside the element loop.** Many tiny BLAS calls lock each other out and the loop stops scaling at
   about 4 tasks. With plain loops the same assembly scaled to 16 tasks.
5. **Use 8 threads; put extra cores on a second model.** Element loops were at 5x by 8 threads; beyond that the serial
   steps (scatter, constraints, contact) are most of the assembly. Going from 8 to 32 threads saved under 1 s per iteration.
6. **Line search on the residual.** A shortened trial step needs the internal force, not the tangent.
7. **Increment control decides more wall time than any kernel.** Abandon an increment when the residual rises twice
   (`diverge_after = 2`), and step back one increment when a state cannot be left (`stepback = true`).
8. **Make runs repeatable.** Without reproducible mode, a multithreaded solver changed iteration counts at the tolerance
   edge and the same input took different increment paths.
9. **Do not checkpoint every increment.** A checkpoint of a large model took longer than a Newton iteration; write
   one every few minutes (`checkpoint_seconds`).
10. **Prove the fast code gives the same answer.** `t_targets` replays the load steps of an earlier run exactly.

## Monitoring

With `base = "run1"` the solver writes, in the spirit of the ABAQUS `.sta` and `.msg` files:

- `run1.sta`: one line per increment (attempt, iterations, line-search cuts, increment size, pseudo-time, the
  callback's string, wall time); failed attempts and step-backs are marked.
- `run1.msg`: one line per Newton iteration (residual, line-search factor, assembly and solve seconds).
- `run1.STOP`: create this file and the run ends after the current increment, with its checkpoint written.

## Tests

`test/runtests.jl` (75 checks): the solvers reuse their analysis and detect a changed pattern; a nonlinear spring chain
matches its exact answer; a cyclic prescribed displacement on a plastic chain matches the analytic peak and elastic
unloading; displacement control follows the exact curve of a snap-through truss past the limit point and through a
snap-back, where load control stops; a run stopped with a STOP file and resumed from its checkpoint ends in the same
state as an uninterrupted one; step-back recovery gets past a state that cannot be left; shortened line-search steps
call only the residual; two snap-through trusses controlled by the larger apex deflection pass the first truss's peak
while the other unloads, and the control moves to the other truss when it overtakes; the run stops on a load drop,
an `accept` check cuts large increments, and a fresh-tangent run follows the exact curve; a residual floor that
Newton cannot remove is accepted with `rtol_stag`, and refused when the state does not reproduce it; the threaded
loop visits every cell once.

`test/pardiso_extension.jl` checks `MKLPardiso` against UMFPACK. It is run by hand, because MKL exists only for
Intel/AMD processors.

## Reference

Batoz, J.-L., and Dhatt, G. (1979). Incremental displacement algorithms for nonlinear problems. *International Journal
for Numerical Methods in Engineering*, 14(8), 1262–1267.

## License

MIT, see `LICENSE`.
