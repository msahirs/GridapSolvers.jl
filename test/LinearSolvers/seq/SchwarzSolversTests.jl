module SchwarzSolversTestsSeq
using PartitionedArrays
include("../SchwarzSolversTests.jl")

with_debug() do distribute
  SchwarzSolversTests.main_restricted(distribute,(1,1))
  SchwarzSolversTests.main_restricted(distribute,(2,2))
  SchwarzSolversTests.main_restricted(distribute,(3,1))
end

end
