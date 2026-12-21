# Multi-thread guidelines for implicit finite element models in Julia

Two shell models with plasticity, contact and fastener springs were timed phase by phase in December 2026:

- **Model A**: 384,622 free dofs, 20.1 million matrix non-zeros, on a 32-core machine with 64 GB. The table below.
- **Model B**: 641,838 dofs, 36.9 million matrix entries, on a 16-core machine. Guidelines 10 to 18.

## What one Newton iteration costs (model A, seconds)

| Phase | 1 thread | 2 | 4 | 8 | 16 | 32 | Scales? |
|---|---|---|---|---|---|---|---|
| Element stiffness and forces | 4.66 | 2.74 | 1.46 | 0.93 | 0.80 | 0.55 | yes, to about 8 threads |
| Scatter to sparse matrix | 0.29 | 0.29 | 0.34 | 0.30 | 0.29 | 0.31 | no (serial) |
| Fasteners | 0.01 | 0.01 | 0.02 | 0.01 | 0.01 | 0.02 | negligible |
| Contact | 0.16 | 0.13 | 0.14 | 0.14 | 0.13 | 0.17 | no (serial) |
| Add matrices | 0.27 | 0.25 | 0.25 | 0.24 | 0.22 | 0.19 | no (serial) |
| Constraint reduction | 0.97 | 0.96 | 0.81 | 0.85 | 0.77 | 0.78 | no (serial) |
| **Assembly total** | **5.51** | **3.52** | **2.26** | **1.55** | **1.48** | **1.28** | 3.6x at 8, 4.3x at 32 |
| Pardiso analysis (ordering, symbolic) | 4.92 | 4.48 | 4.21 | 4.07 | 4.07 | 4.02 | no |
| Pardiso numerical factorization | 3.80 | 2.35 | 1.28 | 0.71 | 0.47 | 0.41 | yes, to about 16 threads |
| Pardiso solve | 0.76 | 0.57 | 0.46 | 0.42 | 0.48 | 0.40 | little |
| **Pardiso total** | **9.57** | **7.40** | **5.97** | **5.34** | **5.01** | **4.91** | 1.9x at 16 |
| UMFPACK (Julia's default `\`) | | | | | 39.1 | 34.5 | 7x slower than Pardiso |
| Commit state | 0.15 | 0.09 | 0.06 | 0.04 | 0.04 | 0.04 | negligible |
| Checkpoint write / read | | | | | 7.9 / 10.9 | | serial |

(Pardiso thread counts were varied with Julia at 16 threads; assembly thread counts are Julia threads.)

A full iteration at 16 threads is about 6.5 s: assembly 1.5 s, Pardiso 5.0 s. Garbage collection is 0.3 s of the
assembly at every thread count, and `--gcthreads=16` changed nothing.

## Guidelines

1. **Replace the default sparse solver first.** MKL Pardiso (Pardiso.jl, or through LinearSolve.jl) is 7 times faster
   than UMFPACK on this matrix before any other tuning. For symmetric positive definite problems, CHOLMOD is the
   comparable choice.
2. **Reuse the symbolic factorization.** Pardiso's analysis phase is 4.0 s of the 5.0 s solve and does not speed up
   with threads. The sparsity pattern only changes when contact pairs or constraints change, so run the analysis once
   and repeat only numerical factorization + solve (0.9 s at 16 threads) until the pattern changes. This is the
   largest remaining gain: about 6.5 s to 2.4 s per iteration here. Build the matrix with a fixed pattern
   (keep explicit zeros for inactive contact) so the pattern stays constant. In FastFEASolver every linear solver
   does this; the problem's `pattern()` function tells it when the pattern changed.
3. **Use 8 Julia threads for assembly, 8 to 16 for the solver; more buys almost nothing.** The element loop is at 5x
   by 8 threads, and after that the serial steps (scatter, constraint reduction, matrix add, contact: about 0.8 s)
   are most of the assembly. Going from 8 to 32 threads saves 0.3 s of assembly and 0.4 s of solve.
4. **Size the machine by that.** An 8 to 16 core machine runs one of these models as fast as a 32 core one. Use
   extra cores to run several models at once (one process each, 8 threads each), not to speed up one.
5. **Then go after the serial steps**, in this order: constraint reduction (0.8 s), scatter to sparse (0.3 s),
   matrix add (0.25 s). Assemble straight into the reduced matrix with a preallocated pattern and they largely go away.
6. **Thread the element loop with per-thread scratch and a colored or chunked mesh** (OhMyThreads.jl or
   ChunkSplitters.jl), and keep allocation out of the element routine. Check with `@time` that GC stays a small
   part of the assembly, as here; if it does not, fix the allocation before adding threads.
7. **Do not checkpoint every increment.** A checkpoint write is 7.9 s, more than a whole iteration. Write one every
   N increments or every few minutes.
8. **Set the thread counts explicitly**: `julia -t 8`, and the solver's own count (`Pardiso.set_nprocs!`, or
   `MKL_NUM_THREADS`). BLAS threads and Julia threads are separate pools; do not let both default to all cores.
9. **Measure before tuning.** Time the phases of one iteration on the real model. Which
   phase dominates changes with model size and with each fix.

## What model B adds

One iteration went from 67 s to about 2 s (assembly 51.2 s to 0.55 s, solve 17.4 s to 1.4 s), and a run from 29.9 h
to 19.8 min with the same answers.

10. **Fix allocation in the element before threading.** Threading alone gave 3.4x there: a closure Julia could not
    infer made every element allocate 430 kB (34 GB per assembly), and single-threaded garbage collection capped the
    gain. An allocation-free copy of the element (32 B per element) was 13x faster on one thread.
11. **No BLAS calls inside the element loop.** Many tiny OpenBLAS calls serialize on its internal lock, and the loop
    stopped scaling at 4 tasks. With plain loops the assembly scaled to 16 tasks (94x in total). Set the BLAS threads
    to 1 as well: OpenBLAS threads busy-wait and stall a second model running on the same machine.
12. **Hand out cells in small batches from an atomic counter** (64 cells), within each mesh colour, with one workspace
    and assembler per task. Cells differ in cost (plastic or not), so fixed equal chunks leave threads idle.
13. **Line search on the residual only.** A trial point needs the internal force, not the tangent; assemble the tangent
    once at the accepted point.
14. **Pardiso details that matter**: analysis once, then factorize + solve per iteration (guideline 2; here 1.4 s per solve after a
    3.4 s analysis done once); an Int32 index copy that shares the value array with K; a residual
    check after every solve with a fallback to UMFPACK; and reproducible mode (`iparm[34]` = thread count,
    `MKL_CBWR=AVX2`). Without reproducible mode the same input took different increment sequences on different runs,
    because iteration counts at the tolerance edge changed.
15. **Increment control decides more wall time than any kernel.** Grow the increment by iteration count, stop an
    increment as soon as the residual rises twice, and when cut-backs from one state keep failing, step back one
    increment and retake it at half size. Use displacement control (Batoz and Dhatt) to pass a peak.
16. **Prove the fast code gives the same answer.** Compare the fast element with the original element by element, and
    replay an old run's exact load steps with the new solver before trusting new increments.
17. **Monitoring and stopping**: a `.sta` line per increment, a `.msg` line per iteration with assembly and solve
    times, results rewritten after every increment (temporary file, then rename), and a `.STOP` file that ends the
    run cleanly after the current increment.
18. **Several models per machine**: two runs at a time, 8 Julia threads and 8 Pardiso threads each, on 16 cores.

## Where these are in FastFEASolver

| Guideline | In the package |
|---|---|
| 1, 2, 14 | `UMFPACKSolver`, `CholmodSolver`, `MKLPardiso`: analysis reused, solutions checked, reproducible mode |
| 6, 12 | `batched_foreach` over mesh colours |
| 8, 11 | `configure_threads` (BLAS threads to 1) |
| 10 | `allocated_bytes`, for a test that keeps the element routine at zero allocation |
| 13 | `solve!`: shortened line-search steps call `residual!` only |
| 15 | `StepControl` (`adaptive`, `stepback`), `diverge_after`, `DisplacementControl` |
| 16 | `t_targets` (replay) |
| 7, 17 | `base` (`.sta`, `.msg`, `.STOP`), `checkpoint`, `checkpoint_seconds`, `resume` |

Guidelines 3, 4, 5 and 18 are about how to run; 9 is a habit.
