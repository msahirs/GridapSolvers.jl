module SchwarzSolversTests

using Test
using MPI
using Gridap, Gridap.Algebra
using LinearAlgebra, SparseArrays
using GridapDistributed
using PartitionedArrays

using GridapSolvers
using GridapSolvers.LinearSolvers

function main(distribute,np)
  sol(x) = x[1] + x[2]
  f(x)   = -Δ(sol)(x)

  parts = distribute(LinearIndices((prod(np),)))
  model = CartesianDiscreteModel(parts,np,(0,1,0,1),(8,8))

  order  = 1
  qorder = order*2 + 1
  reffe  = ReferenceFE(lagrangian,Float64,order)
  Vh     = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
  Uh     = TrialFESpace(Vh,sol)
  u      = interpolate(sol,Uh)

  Ω      = Triangulation(model)
  dΩ     = Measure(Ω,qorder)
  a(u,v) = ∫(v⋅u)*dΩ
  l(v)   = ∫(v⋅sol)*dΩ

  op = AffineFEOperator(a,l,Uh,Vh)
  A, b = get_matrix(op), get_vector(op)

  P = SchwarzLinearSolver(LUSolver())
  solver = CGSolver(P;rtol=1.0e-8,verbose=i_am_main(parts))
  ns = numerical_setup(symbolic_setup(solver,A),A)
  x = allocate_in_domain(A); fill!(x,zero(eltype(x)))
  solve!(x,ns,b)

  u  = interpolate(sol,Uh)
  uh = FEFunction(Uh,x)
  eh = uh - u
  E  = sum(∫(eh*eh)*dΩ)
  if i_am_main(parts)
    println("L2 Error: ", E)
  end
  
  @test E < 1.e-8
end

# Gather a PSparseMatrix and a PVector into global arrays (DebugArray only)
function global_matrix(A)
  I, J, V = Int[], Int[], Float64[]
  map(partition(A),partition(axes(A,1)),partition(axes(A,2))) do a, rows, cols
    owner, l2g_rows, l2g_cols = local_to_owner(rows), local_to_global(rows), local_to_global(cols)
    for (i,j,v) in zip(findnz(a)...)
      if owner[i] == part_id(rows)
        push!(I,l2g_rows[i]); push!(J,l2g_cols[j]); push!(V,v)
      end
    end
  end
  n = length(axes(A,1))
  return sparse(I,J,V,n,n)
end

function global_vector(x)
  y = zeros(length(axes(x,1)))
  map((xo,ids) -> (y[own_to_global(ids)] .= xo),own_values(x),partition(axes(x,1)))
  return y
end

# Reference RAS on the global matrix, y = Σᵢ R̃ᵢᵀ Aᵢ⁻¹ Rᵢ b. Rᵢ restricts to subdomain i plus
# `overlap` layers of neighbours, and R̃ᵢᵀ only keeps the rows of subdomain i.
function restricted_schwarz_reference(G,b,subdomains,overlap)
  y = zeros(length(b))
  map(subdomains) do subs
    for sub in subs
      members = collect(sub)
      for _ in 1:overlap
        members = [members; setdiff(unique(findnz(G[members,:])[2]),members)]
      end
      y[sub] = (Matrix(G[members,members]) \ b[members])[1:length(sub)]
    end
  end
  return y
end

function main_restricted(distribute,np)
  sol(x) = x[1] + x[2]

  parts = distribute(LinearIndices((prod(np),)))
  model = CartesianDiscreteModel(parts,np,(0,1,0,1),(16,16))

  order  = 2
  qorder = order*2 + 1
  reffe  = ReferenceFE(lagrangian,Float64,order)
  Vh     = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
  Uh     = TrialFESpace(Vh,sol)
  β      = VectorValue(10.0,4.0)

  Ω      = Triangulation(model)
  dΩ     = Measure(Ω,qorder)
  a(u,v) = ∫(∇(v)⋅∇(u) + v*(β⋅∇(u)))*dΩ
  l(v)   = ∫(v*(β⋅VectorValue(1.0,1.0)))*dΩ  # −Δsol + β⋅∇sol for sol = x + y

  op = AffineFEOperator(a,l,Uh,Vh)
  A, b = get_matrix(op), get_vector(op)
  u  = interpolate(sol,Uh)

  # Subdomains of 20 consecutive owned rows
  subdomains = map(partition(axes(A,1))) do rows
    own = collect(own_to_global(rows))
    [own[i:min(i+19,end)] for i in 1:20:length(own)]
  end
  iterations = map((0,1,2)) do overlap
    P = RestrictedAdditiveSchwarzSolver(subdomains;overlap)

    # Compare one application with the global reference (only possible with DebugArray)
    if isa(partition(A),DebugArray)
      y = allocate_in_domain(A)
      solve!(y,numerical_setup(symbolic_setup(P,A),A),b)
      reference = restricted_schwarz_reference(global_matrix(A),global_vector(b),subdomains,overlap)
      @test norm(global_vector(y) - reference) <= 1.e-10*norm(reference)
    end

    solver = GMRESSolver(100;Pr=P,maxiter=100,atol=1.0e-14,rtol=1.0e-10,verbose=i_am_main(parts))
    ns = numerical_setup(symbolic_setup(solver,A),A)
    x = allocate_in_domain(A); fill!(x,zero(eltype(x)))
    solve!(x,ns,b)
    eh = FEFunction(Uh,x) - u
    @test sum(∫(eh*eh)*dΩ) < 1.e-10
    niters = solver.log.num_iters

    # Redoing the setup in place on the same matrix should give the same iterations
    numerical_setup!(ns,A)
    fill!(x,zero(eltype(x)))
    solve!(x,ns,b)
    @test solver.log.num_iters == niters
    niters
  end
  i_am_main(parts) && println("Restricted additive Schwarz iterations (overlap 0, 1, 2): ", iterations)
  @test iterations[2] < iterations[1] && iterations[3] <= iterations[2]
end

end # module