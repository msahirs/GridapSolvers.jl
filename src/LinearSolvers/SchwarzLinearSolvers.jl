
# TODO: 
# - Implement the multiplicative case
# - Add support for weights/averaging when aggregating the additive case?

struct SchwarzLinearSolver{T,S,A} <: Algebra.LinearSolver
  local_solvers::A
  function SchwarzLinearSolver(
    solver::Union{S,AbstractVector{<:S}};
    type = :additive
  ) where S <: Algebra.LinearSolver
    @check type in (:additive,:multiplicative)
    @notimplementedif type == :multiplicative # TODO
    A = typeof(solver)
    new{type,S,A}(solver)
  end
end

struct SchwarzSymbolicSetup{T,S,A,B} <: Algebra.SymbolicSetup
  solver::SchwarzLinearSolver{T,S,A}
  local_ss::B
end

function Algebra.symbolic_setup(s::SchwarzLinearSolver,mat::AbstractMatrix)
  # TODO: This is where we should compute the comm coloring for the multiplicative case
  expand(s) = map(m -> s,partition(mat))
  expand(s::AbstractVector) = s

  local_solvers = expand(s.local_solvers)
  local_ss = map(symbolic_setup,local_solvers,partition(mat))
  return SchwarzSymbolicSetup(s,local_ss)
end

struct SchwarzNumericalSetup{T,S,A,B} <: Algebra.NumericalSetup
  solver::SchwarzLinearSolver{T,S,A}
  local_ns::B
end

function Algebra.numerical_setup(ss::SchwarzSymbolicSetup,mat::PSparseMatrix)
  local_ns = map(numerical_setup,ss.local_ss,partition(mat))
  return SchwarzNumericalSetup(ss.solver,local_ns)
end

function Algebra.solve!(x::PVector,ns::SchwarzNumericalSetup{:additive},b::PVector)
  map(solve!,partition(x),ns.local_ns,partition(b))
  assemble!(x) |> wait
  consistent!(x) |> wait
  return x
end


# Restricted additive Schwarz with overlapping subdomains

"""
    RestrictedAdditiveSchwarzSolver(subdomains; overlap=1, local_solver=LUSolver())

Restricted additive Schwarz preconditioner for a `PSparseMatrix`

For each part, `subdomains` is a list of subdomains, each given as global ids of some of the
rows owned by that part. Together they must cover every owned row exactly once. Each subdomain is
grown by `overlap` layers of the matrix graph, which could include rows owned by other parts, and
its local problem is solved with `local_solver`. Only owned rows per local solution are
kept, so the only communication when applying the preconditioner is fetching the right-hand side
of the overlap rows.

The local matrices of `A` must be `SparseMatrixCSC`, and `local_solver` is given the subdomain
matrices as `SparseMatrixCSC`.
"""
struct RestrictedAdditiveSchwarzSolver{A,B} <: Algebra.LinearSolver
  subdomains   :: A
  overlap      :: Int
  local_solver :: B
  function RestrictedAdditiveSchwarzSolver(subdomains;overlap::Integer=1,local_solver=LUSolver())
    @check overlap >= 0 "The overlap must be non-negative"
    A, B = typeof(subdomains), typeof(local_solver)
    new{A,B}(subdomains,overlap,local_solver)
  end
end

# Precomputed index maps for the subdomains of one part.
#  - `rhs[s]`: where each row of subdomain `s` reads its RHS from. A positive index is
#    an owned entry of `b`, a negative one is an entry of the buffer received from other parts.
#  - `own[s]`: the owned entries of `x` written by subdomain `s`.
#  - `colptr`, `rowval`: the CSC pattern of each subdomain matrix.
#  - `source[s]`: where each stored value of the subdomain matrix comes from, with same sign
#    convention (local matrix values, or received values).
#  - `served_*`: what this part sends to the parts that requested its rows.
#  - `received_*`: pointers into the receive buffers, one block per sending part.
struct RASPattern
  rhs             :: Vector{Vector{Int}}
  own             :: Vector{Vector{Int32}}
  colptr          :: Vector{Vector{Int}}
  rowval          :: Vector{Vector{Int}}
  source          :: Vector{Vector{Int}}
  served_values   :: JaggedArray{Int,Int32}
  served_rows     :: JaggedArray{Int32,Int32}
  received_values :: Vector{Int32}
  received_rows   :: Vector{Int32}
end

struct RASSymbolicSetup{A,B,C,D} <: Algebra.SymbolicSetup
  solver   :: A
  patterns :: B
  graph    :: C
  rows     :: D
end

# Row-wise access to a CSC matrix: its transpose, storing the position of each value in the original.
function _ras_rows(a::SparseMatrixCSC)
  sparse(transpose(SparseMatrixCSC(size(a)...,a.colptr,a.rowval,collect(1:nnz(a)))))
end

# Requests the rows `requested` (global ids owned by other parts) from their owners. For each row,
# owner answers with its column ids and the owners of those columns, and remembers which stored
# values and which entry of the vector it will have to send later. Returns the graph from owners to
# requesters, the requests grouped by owner, the answers and what each owner has to send.
function _ras_fetch(T,row_partition,col_partition,requested,owners)
  snd_ids, snd_rows = map(requested,owners) do requested, owners
    by_owner = Dict{Int32,Vector{Int}}()
    for g in requested
      push!(get!(by_owner,owners[g],Int[]),g)
    end
    ids = sort!(collect(keys(by_owner)))
    ids, JaggedArray([by_owner[o] for o in ids])
  end |> tuple_of_arrays
  graph = ExchangeGraph(snd_ids)
  rcv_rows = PartitionedArrays.exchange_fetch(snd_rows,graph)
  answers, served_values, served_rows = map(T,row_partition,col_partition,rcv_rows) do T, rows, cols, asked
    lrow, gcol, cowner, own = global_to_local(rows), local_to_global(cols), local_to_owner(cols), global_to_own(rows)
    answers, positions, entries = Vector{Int}[], Vector{Int}[], Vector{Int32}[]
    for gids in asked
      answer, position = Int[], Int[]
      for g in gids
        ks = nzrange(T,lrow[g])
        push!(answer,length(ks))
        append!(answer,(gcol[T.rowval[k]] for k in ks))
        append!(answer,(cowner[T.rowval[k]] for k in ks))
        append!(position,(T.nzval[k] for k in ks))
      end
      push!(answers,answer); push!(positions,position); push!(entries,[own[g] for g in gids])
    end
    JaggedArray(answers), JaggedArray(positions), JaggedArray(entries)
  end |> tuple_of_arrays
  graph = reverse(graph)
  rcv_answers = PartitionedArrays.exchange_fetch(answers,graph)
  return graph, snd_rows, rcv_answers, served_values, served_rows
end

# Calls `f(row, columns, column_owners)` for every row in the answers of `_ras_fetch`.
function _ras_foreach_answer(f,rows,answers)
  for (gids, answer) in zip(rows,answers)
    p = 0
    for g in gids
      n = answer[p+1]
      f(g,view(answer,p+2:p+1+n),view(answer,p+2+n:p+1+2n))
      p += 1 + 2n
    end
  end
end

function Algebra.symbolic_setup(s::RestrictedAdditiveSchwarzSolver,A::PSparseMatrix)
  row_partition, col_partition = partition(axes(A,1)), partition(axes(A,2))
  T = map(_ras_rows,partition(A))
  map(row_partition,s.subdomains) do rows, subdomains
    own, covered = global_to_own(rows), zeros(Int,own_length(rows))
    for sub in subdomains, g in sub
      @check !iszero(own[g]) "Subdomains can only contain rows owned by their part"
      covered[own[g]] += 1
    end
    @check all(isone,covered) "The subdomains must cover each owned row exactly once"
  end

  # Grow each subdomain one layer at a time. `members` maps the global ids of a subdomain to their
  # local numbering (owned rows first) and `fronts` holds the rows added in the last layer. The
  # columns of rows owned by other parts have to be requested, and so do the owners of those
  # columns, since rows beyond the ghost layer are not in the local indices.
  members = map(subdomains -> [Dict{Int,Int}(g => k for (k,g) in enumerate(sub)) for sub in subdomains], s.subdomains)
  fronts  = map(subdomains -> [collect(Int,sub) for sub in subdomains], s.subdomains)
  owners  = map(col_partition) do cols
    Dict{Int,Int32}(g => o for (g,o) in zip(local_to_global(cols),local_to_owner(cols)))
  end
  columns = map(_ -> Dict{Int,Vector{Int}}(), row_partition)
  for layer in 1:s.overlap
    if layer > 1
      requested = map(fronts,columns,row_partition) do fronts, columns, rows
        own = global_to_own(rows)
        unique!(sort!([g for front in fronts for g in front if iszero(own[g]) && !haskey(columns,g)]))
      end
      _, asked, answers, _, _ = _ras_fetch(T,row_partition,col_partition,requested,owners)
      map(asked,answers,columns,owners) do asked, answers, columns, owners
        _ras_foreach_answer(asked,answers) do g, cs, os
          columns[g] = collect(cs)
          foreach((c,o) -> (owners[c] = o),cs,os)
        end
      end
    end
    fronts = map(T,row_partition,col_partition,members,fronts,columns) do T, rows, cols, members, fronts, columns
      lrow, gcol, own = global_to_local(rows), local_to_global(cols), global_to_own(rows)
      map(members,fronts) do member, front
        next = Int[]
        reach(c) = haskey(member,c) || (member[c] = length(member) + 1; push!(next,c))
        for g in front
          if iszero(own[g])
            foreach(reach,columns[g])
          else
            foreach(k -> reach(gcol[T.rowval[k]]),nzrange(T,lrow[g]))
          end
        end
        next
      end
    end
  end

  # Request all the overlap rows owned by other parts. This also sets up the exchange used for the
  # matrix values and for the right-hand side.
  requested = map(members,row_partition) do members, rows
    own = global_to_own(rows)
    unique!(sort!([g for member in members for g in keys(member) if iszero(own[g])]))
  end
  graph, asked, answers, served_values, served_rows = _ras_fetch(T,row_partition,col_partition,requested,owners)
  patterns = map(T,row_partition,col_partition,members,s.subdomains,asked,answers,served_values,served_rows) do T, rows, cols,
      members, subdomains, asked, answers, served_values, served_rows
    lrow, gcol, own = global_to_local(rows), local_to_global(cols), global_to_own(rows)
    remote = Dict{Int,Tuple{Vector{Int},Int,Int}}()   # row => (columns, values before its first, its rhs position)
    received_values, received_rows = Int32[1], Int32[1]
    nvalues, nrows = 0, 0
    for (gids, answer) in zip(asked,answers)
      _ras_foreach_answer((gids,),(answer,)) do g, cs, _
        nrows += 1
        remote[g] = (collect(cs),nvalues,nrows)
        nvalues += length(cs)
      end
      push!(received_values,nvalues+1); push!(received_rows,nrows+1)
    end
    rhs, owned, colptr, rowval, source = Vector{Int}[], Vector{Int32}[], Vector{Int}[], Vector{Int}[], Vector{Int}[]
    for (member, sub) in zip(members,subdomains)
      n = length(member)
      I, J, V, sources = Int[], Int[], Int[], zeros(Int,n)
      for (g, i) in member
        if !iszero(own[g])
          sources[i] = own[g]
          for k in nzrange(T,lrow[g])
            j = get(member,gcol[T.rowval[k]],0)
            j > 0 && (push!(I,i); push!(J,j); push!(V,T.nzval[k]))
          end
        else
          cs, start, position = remote[g]
          sources[i] = -position
          for (k, c) in enumerate(cs)
            j = get(member,c,0)
            j > 0 && (push!(I,i); push!(J,j); push!(V,-(start+k)))
          end
        end
      end
      M = sparse(I,J,V,n,n)
      push!(rhs,sources); push!(owned,Int32[own[g] for g in sub])
      push!(colptr,M.colptr); push!(rowval,M.rowval); push!(source,M.nzval)
    end
    RASPattern(rhs,owned,colptr,rowval,source,served_values,served_rows,received_values,received_rows)
  end
  return RASSymbolicSetup(s,patterns,graph,(axes(A,1),axes(A,2)))
end

struct RASNumericalSetup{A,B,C,D,E} <: Algebra.NumericalSetup
  symbolic   :: A
  matrices   :: B
  setups     :: C
  snd_values :: D
  rcv_values :: D
  snd_rhs    :: D
  rcv_rhs    :: D
  rhs        :: E
  sol        :: E
end

# Fills the subdomain matrices with the values of `A`, receiving those of rows owned by other parts.
function _ras_values!(matrices,snd,rcv,ss::RASSymbolicSetup,A::PSparseMatrix)
  map(snd,partition(A),ss.patterns) do snd, a, p
    stored = nonzeros(a)
    for (k,i) in enumerate(p.served_values.data)
      snd.data[k] = stored[i]
    end
  end
  PartitionedArrays.exchange_fetch!(rcv,snd,ss.graph)
  map(matrices,partition(A),ss.patterns,rcv) do matrices, a, p, rcv
    stored, remote = nonzeros(a), rcv.data
    for (m, source) in zip(matrices,p.source)
      values = nonzeros(m)
      for (k,i) in enumerate(source)
        values[k] = (i > 0) ? stored[i] : remote[-i]
      end
    end
  end
  return matrices
end

function Algebra.numerical_setup(ss::RASSymbolicSetup,A::PSparseMatrix)
  matrices = map(ss.patterns) do p
    map(eachindex(p.rhs)) do s
      n = length(p.rhs[s])
      SparseMatrixCSC(n,n,p.colptr[s],p.rowval[s],zeros(length(p.source[s])))
    end
  end
  snd_values = map(p -> JaggedArray(zeros(length(p.served_values.data)),p.served_values.ptrs),ss.patterns)
  rcv_values = map(p -> JaggedArray(zeros(p.received_values[end]-1),p.received_values),ss.patterns)
  snd_rhs = map(p -> JaggedArray(zeros(length(p.served_rows.data)),p.served_rows.ptrs),ss.patterns)
  rcv_rhs = map(p -> JaggedArray(zeros(p.received_rows[end]-1),p.received_rows),ss.patterns)
  _ras_values!(matrices,snd_values,rcv_values,ss,A)
  local_solver = ss.solver.local_solver
  setups = map(matrices) do matrices
    [numerical_setup(symbolic_setup(local_solver,m),m) for m in matrices]
  end
  rhs = map(p -> [zeros(length(r)) for r in p.rhs],ss.patterns)
  sol = map(p -> [zeros(length(r)) for r in p.rhs],ss.patterns)
  return RASNumericalSetup(ss,matrices,setups,snd_values,rcv_values,snd_rhs,rcv_rhs,rhs,sol)
end

function Algebra.numerical_setup!(ns::RASNumericalSetup,A::PSparseMatrix)
  _ras_values!(ns.matrices,ns.snd_values,ns.rcv_values,ns.symbolic,A)
  map(ns.matrices,ns.setups) do matrices, setups
    foreach(numerical_setup!,setups,matrices)
  end
  return ns
end

function Algebra.solve!(x::PVector,ns::RASNumericalSetup,b::PVector)
  ss = ns.symbolic
  rows, cols = ss.rows
  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(b,1),rows)
  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(x,1),cols)
  map(ns.snd_rhs,own_values(b),ss.patterns) do snd, bo, p
    for (k,i) in enumerate(p.served_rows.data)
      snd.data[k] = bo[i]
    end
  end
  PartitionedArrays.exchange_fetch!(ns.rcv_rhs,ns.snd_rhs,ss.graph)
  map(own_values(x),own_values(b),ss.patterns,ns.setups,ns.rhs,ns.sol,ns.rcv_rhs) do xo, bo, p, setups, rhs, sol, rcv
    remote = rcv.data
    for s in eachindex(setups)
      r, z = rhs[s], sol[s]
      for (i,k) in enumerate(p.rhs[s])
        r[i] = (k > 0) ? bo[k] : remote[-k]
      end
      solve!(z,setups[s],r)
      for (i,k) in enumerate(p.own[s])
        xo[k] = z[i]
      end
    end
  end
  return x
end
