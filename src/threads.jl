"""
    batched_foreach(f, groups; batch = 64, ntasks = Threads.nthreads())
    batched_foreach(f, items::AbstractVector{<:Integer}; ...)

Threaded loop for element assembly. `groups` is a vector of index vectors that are safe to process at the same time
(the colours of a mesh colouring: no two cells of a colour share a node). Within each group, `ntasks` tasks take
batches of `batch` indices from a shared counter, so cells of unequal cost (plastic or not) do not leave tasks idle,
and call `f(task, index)`. `task` runs from 1 to `ntasks`: use it to pick that task's own workspace and assembler.
Groups run one after the other.
"""
function batched_foreach(f::F, groups::AbstractVector{<:AbstractVector{<:Integer}}; batch::Int = 64, ntasks::Int = Threads.nthreads()) where {F}
    for g in groups
        L = length(g)
        nt = min(ntasks, max(1, cld(L, batch)))
        if nt == 1
            for i in g
                f(1, i)
            end
            continue
        end
        next = Threads.Atomic{Int}(1)
        @sync for k in 1:nt
            Threads.@spawn while true
                i0 = Threads.atomic_add!(next, batch)
                i0 > L && break
                for j in i0:min(i0 + batch - 1, L)
                    f(k, g[j])
                end
            end
        end
    end
    return nothing
end
batched_foreach(f::F, items::AbstractVector{<:Integer}; kwargs...) where {F} = batched_foreach(f, [items]; kwargs...)

"""
    configure_threads(; blas = 1) -> (julia = ..., blas = ...)

Set the BLAS thread count (default 1) and report both thread counts. With a threaded element loop, BLAS threads
compete with Julia's tasks, and idle OpenBLAS threads busy-wait and slow a second run on the same machine. The number
of Julia threads is fixed when Julia starts (`julia -t 8`); the linear solver's own count is set on the solver.
"""
function configure_threads(; blas::Int = 1)
    BLAS.set_num_threads(blas)
    return (julia = Threads.nthreads(), blas = BLAS.get_num_threads())
end

"""
    allocated_bytes(f, args...) -> Int

Bytes allocated by one call `f(args...)`, after a first call to compile it. An element routine that allocates caps
the gain from threads, because garbage collection stops every thread: use this in a test to keep it at zero.
"""
function allocated_bytes(f::F, args...) where {F}
    f(args...)
    return @allocated f(args...)
end
