[marieke@login-4.SAGA ~/julia-singularity]$ cat ShortRun.jl
#!/usr/bin/env julia
print("using ...")

#Import data and reshape
#using Lux, DiffEqFlux, DifferentialEquations, Optimization, OptimizationOptimJL, Random, Plots,CSV, DataFrames, ComponentArrays #,ComponentArrays, OptimizationOptimisers
using DifferentialEquations, RecursiveArrayTools, Plots, DiffEqParamEstim
using Optimization, ForwardDiff, OptimizationOptimJL, OptimizationBBO
using Plots, CSV, DataFrames  
using Zygote, OptimizationPolyalgorithms, SciMLSensitivity, ModelingToolkit, LinearAlgebra, Random
using OptimizationCMAEvolutionStrategy
using DataFramesMeta
using StructuralIdentifiability, Interpolations, ComponentArrays

print("... all imports done.\n")
lake=ARGS[1]
run=ARGS[2]

# Read CSV file into a DataFrame
print("Reading data\n")
traits = CSV.read("Output/data/Traits.csv", DataFrame, header=[1,], drop=[1,] )
dataset = CSV.read("Output/data/NewDataset.csv", DataFrame, header=[1,], drop=[1,], missingstring="NA")
select!(dataset, Not(1))
modeldata = CSV.read("Output/data/GAMDataset.csv", DataFrame, header=[1,], drop=[1,2,],missingstring="NA")
dropmissing!(dataset, :Repeats_Prop_Weighted)
filter(:Repeats_Prop_Weighted => ismissing, dataset)
sort(dataset.Repeats_Prop_Weighted)


#Select taxa

planttaxa=["Betula", "Pinus", "Saliceae", "Ribes.spicatum","Alnus.incana", "Prunus.padus","Populus.tremula" , "Andromeda.polifolia","Dryas.octopetala","Empetrum.nigrum","Vaccinium.uliginosum",
    "Vaccinium.vitis.idaea","Vaccinium.myrtillus","Avenella.flexuosa", "Oreojuncus.trifidus","Linnaea.borealis", "Saxifraga.oppositifolia"]
trees=["Betula", "Pinus", "Saliceae", "Ribes.spicatum","Alnus.incana", "Prunus.padus","Populus.tremula"]
mammaltaxa=["Rangifer.tarandus"]


playset = dataset[∈(planttaxa).(dataset.Taxa_sedaDNA), :]
playtraits =traits[∈(planttaxa).(traits.Taxa_sedaDNA), :]
herbivory =dataset[∈(mammaltaxa).(dataset.Taxa_sedaDNA), :]
herbivorymod =modeldata[∈(mammaltaxa).(modeldata.Taxa_sedaDNA), :]

###Temperature forcing data
LakeInfo = CSV.read("Output/data/sciadv.abo7434_data_s2.csv", DataFrame, header=[1,], normalizenames=true, missingstring="NA")
LakeInfo = dropmissing(unique(LakeInfo[:, [:Lake_name, :Latitude, :Longitude]]))
JulyTemp = CSV.read("Output/data/July_temperature_CHELSA_for_Marieke.csv", DataFrame, header=[1,])
JulyTemp = dropmissing(unique(JulyTemp[:, [:Longitude, :Latitude, :jult, :bp]]))
JulyTemp_id = dropmissing(leftjoin(LakeInfo, JulyTemp, on=[:Latitude, :Longitude]))
JulyTemp_id.bp = JulyTemp_id.bp * 1000

unique(dataset.Lake_name)

names = Vector{String}()
nn = Vector{Int}()

for i in unique(playset.Lake_name)
    lake=i
    gdf_lake = unique!(sort!(playset[playset[:,"Lake_name"] .== lake, :], [order(:Taxa_sedaDNA), order(:MedCalAge, rev=true)]))
    gdf = groupby(gdf_lake, :Taxa_sedaDNA)
    gdf_wide_lake=unstack(gdf_lake, :MedCalAge, :Repeats_Prop_Weighted)
    data_matrix=Matrix(select(gdf_wide_lake, Not(1:4)))
    append!(names, unique(gdf_lake.Lake_name))
    append!(nn, ncol(select(gdf_wide_lake, Not(1:4))))
end

df = DataFrame(lake=names, sample_n=nn)

#CSV.write(string("Output/Tables/","nsamples.csv"), df)

####Working lake by lake, 


###Plants
gdf_lake = unique!(sort!(playset[playset[:,"Lake_name"] .== lake, :], [order(:Taxa_sedaDNA), order(:MedCalAge, rev=true)]))
gdf = groupby(gdf_lake, :Taxa_sedaDNA)
gdf_wide_lake=unstack(gdf_lake, :MedCalAge, :Repeats_Prop_Weighted)
gdf_wide_lake=dropmissing(gdf_wide_lake)
gdf_wide_lake=dropmissing(gdf_wide_lake[sum(eachcol(gdf_wide_lake[!,4:end])).>0,:]) ####NEW
gdf_wide_lake = @rorderby gdf_wide_lake findfirst(==(:Taxa_sedaDNA), planttaxa)
data_matrix=Matrix(select(gdf_wide_lake, Not(1:3)))

###Herbivory
gdf_herb = unique!(sort!(herbivorymod[herbivorymod[:,"Lake_name"] .== lake, :], [order(:Taxa_sedaDNA), order(:MedCalAge, rev=true)]))
gdfh = groupby(gdf_herb, :Taxa_sedaDNA)
gdf_wide_herb=unstack(gdf_herb, :MedCalAge, :Repeats_GAMmodelled)
#gdf_wide_herb=dropmissing(gdf_wide_herb[sum(eachcol(gdf_wide_herb[!,4:end])).>0,:]) ####NEW
#herb=Matrix(select(gdf_wide_herb, Not(1:4)))
n= length(gdf_wide_lake.Taxa_sedaDNA)
gdf_herb.bp = -gdf_herb.MedCalAge/1000 .+ first(sort(playset.MedCalAge, rev=true))/1000

###Sum of Trees
gdf_tree = gdf_wide_lake[∈(trees).(gdf_wide_lake.Taxa_sedaDNA), :]
tree_sum=sum(Matrix(select(gdf_tree, Not(1:3))), dims=1)
tree= DataFrame(bp= .- sort(gdf[1].MedCalAge, rev=true)./1000 .+ first(sort(playset.MedCalAge, rev=true))/1000, tree_sum=vec(tree_sum))
ntree = length(gdf_tree.Taxa_sedaDNA)

###Temperature forcing data
CHELSA_T = sort!(JulyTemp_id[JulyTemp_id[:,"Lake_name"] .== lake, :], order(:bp))
#normalize time for the CHELSA data
CHELSA_T.bp = -CHELSA_T.bp/1000 .+ first(sort(playset.MedCalAge, rev=true))/1000
TempForce = sort!(CHELSA_T, :bp)

# Adapting time...using real timespan seems to cause problems, will aime to look at problem at reduced scale, /1000 seems a good startpoint
#Using the oldest sample date as T0...

@assert all(all(sort(gdf[1].MedCalAge) .== sort(df.MedCalAge)) for df in gdf[2:end]) #throws error if missing timestep for give species 
tsteps = .- sort(gdf[1].MedCalAge, rev=true)./1000 .+ first(sort(playset.MedCalAge, rev=true))/1000


taxa = Vector(gdf_wide_lake.Taxa_sedaDNA)

# Random starting parameters and average (first 3 datapoints) start values ...
ρ0= rand(Float64, n)*2.5
i0 = rand(Float64, n)*2.5
c0 = rand(Float64, n)*2.5
a0 = rand(Float64, n)*2.5
tspan = (Float64(first(tsteps)),Float64(last(tsteps)))
u0 = zeros(n)
for i in 1:n
    u0[i]= data_matrix[i,1] + data_matrix[i,2] + data_matrix[i,3] == 0.0 ? 0.001 : (data_matrix[i,1] + data_matrix[i,2] + data_matrix[i,3])/3
end
CSV.write(string("Output/shortruns/",lake, "_", run,"_initialvalues.csv"), DataFrame(taxa=taxa, ρ0=ρ0, i0=i0, c0=c0, a0=a0))

###Logistic model
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 20), tunable=true] #(..)
end
K=1
D = Differential(t) 
vec_eqs = D.(N(t)) .~ (1 .+ I*-N(t)./K) .* N(t) .* ρ
@named Log_mod = ODESystem(vec_eqs)
Log_prob = ODEProblem(structural_simplify(Log_mod), u0, tspan, ρ0)

###Logistic model Temp dependant
using StructuralIdentifiability, ModelingToolkit, Interpolations
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 5), tunable=true] #(..)
end
T(t) = interp_linear(t)
@register_symbolic T(t)
K=1
D = Differential(t)
vec_eqs = D.(N(t)) .~ (1 .- I*N(t)./K) .* N(t) .* ρ .*T(t)
@named LogT_mod = ODESystem(vec_eqs)
LogT_prob = ODEProblem(structural_simplify(LogT_mod), u0, tspan, ρ0)


####Competition model Pellisier et al. 2017 
m=ones(n,n)
m[diagind(m)] .= 0.0
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 20), tunable=true]
    i[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ  .- 1 .*N(t)  .-  (i .* m *N(t)))
@named C_mod = ODESystem(vec_eqs)
C_prob = ODEProblem(structural_simplify(C_mod), u0, tspan, (ρ0, i0))


####Competition model Pellisier et al. 2017 temp dependant 
m=ones(n,n)
m[diagind(m)] .= 0.0
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 5), tunable=true]
    i[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ * T(t) .- 1 .*N(t)  .-  (i .* m *N(t)))
@named CT_mod = ODESystem(vec_eqs)
CT_prob = ODEProblem(structural_simplify(CT_mod), u0, tspan, (ρ0, i0))

####Intra model Pellisier et al. 2017 
m=ones(n,n)
m[diagind(m)] .= 0.0
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 20), tunable=true]
    c[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ .-  c .*N(t))
@named I_mod = ODESystem(vec_eqs)
I_prob = ODEProblem(structural_simplify(I_mod), u0, tspan, (ρ0, c0))

####Competition model Pellisier et al. 2017 temp dependant 
m=ones(n,n)
m[diagind(m)] .= 0.0
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 5), tunable=true]
    c[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ.*T(t) .-  c .*N(t))
@named IT_mod = ODESystem(vec_eqs)
IT_prob = ODEProblem(structural_simplify(IT_mod), u0, tspan, (ρ0, c0))

####Shading Competition (only trees) temp model Pellisier et al. 2018 (no herbivory)
l=ones(n,n)
l[:, ntree+1:end] .= 0.0
l[diagind(l)] .= 0.0
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 20), tunable=true]
    i[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ  .- 1 .*N(t)  .-  (i .* l *N(t)))
@named S_mod = ODESystem(vec_eqs)
S_prob = ODEProblem(structural_simplify(S_mod), u0, tspan, (ρ0, i0))

####Shading Competition (only trees) temp model Pellisier et al. 2018 (no herbivory)
l=ones(n,n)
l[:, ntree+1:end] .= 0.0
l[diagind(l)] .= 0.0
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.jult)
@variables t, N(..)[1:n]
@parameters begin
    ρ[1:n], [bounds=(0, 5), tunable=true]
    i[1:n], [bounds=(0, 20), tunable=true]
end
D = Differential(t)
T(t) = interp_linear(t)
@register_symbolic T(t)
vec_eqs = D.(N(t)) .~ N(t) .* (ρ.*T(t)  .- 1 .*N(t)  .-  (i .* l *N(t)))
@named ST_mod = ODESystem(vec_eqs)
ST_prob = ODEProblem(structural_simplify(ST_mod), u0, tspan, (ρ0, i0))

####Competition model Pellisier et al. 2017 WITH HERBIVORY
m=ones(n,n)
m[diagind(m)] .= 0.0
#Herbivoryvariable
interp_linear2 = LinearInterpolation(gdf_herb.bp, gdf_herb.Repeats_GAMmodelled)
@variables begin
    t
    N(..)[1:n]
end
@parameters begin
    ρ[1:n], [bounds=(0, 20), tunable=true]
    a[1:n], [bounds=(-10, 10), tunable=true]
end
D = Differential(t)
H(t) = interp_linear2(t)
@register_symbolic T(t)
@register_symbolic H(t)
vec_eqs = D.(N(t)) .~ N(t).*(ρ .- 1 .*N(t) -a *H(t)) #
@named H_mod = ODESystem(vec_eqs)
H_prob = ODEProblem(structural_simplify(H_mod), u0, tspan, (ρ0, a0))

####Competition model Pellisier et al. 2017 WITH HERBIVORY
m=ones(n,n)
m[diagind(m)] .= 0.0
#Herbivoryvariable
interp_linear2 = LinearInterpolation(gdf_herb.bp, gdf_herb.Repeats_GAMmodelled)
@variables begin
    t
    N(..)[1:n]
end
@parameters begin
    ρ[1:n], [bounds=(0, 5), tunable=true]
    a[1:n], [bounds=(-10, 10), tunable=true]
end
D = Differential(t)
H(t) = interp_linear2(t)
@register_symbolic T(t)
@register_symbolic H(t)
vec_eqs = D.(N(t)) .~ N(t).*(ρ.*T(t) .- 1 .*N(t) -a *H(t)) 
@named HT_mod = ODESystem(vec_eqs)
HT_prob = ODEProblem(structural_simplify(HT_mod), u0, tspan, (ρ0, a0))

####parameter boundaries
Data = data_matrix
LB =repeat([0.0001], n)
UB = repeat([20.0], n)
LBC =repeat([0.0001], n*2)
UBC = repeat([20.0], n*2)
LBH = [repeat([0.0001], n); repeat([-10.0], n)]
UBH = [repeat([20.0], n); repeat([10.0], n)]
LBT =repeat([0.0001], n)
UBT = repeat([5.0], n)
LBCT =repeat([0.0001], n*2)
UBCT = [repeat([5.0], n); repeat([20.0], n)]
LBHT = [repeat([0.0001], n); repeat([-10.0], n)]
UBHT = [repeat([5.0], n); repeat([10.0], n)]

###BBO Logistic
cost_function = build_loss_objective(Log_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB, ub=UB) 
result_bbo_log = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000)
pred_bbo_log = Array(solve(ODEProblem(structural_simplify(Log_mod), u0, tspan, result_bbo_log.u), Tsit5(),saveat = tsteps))
###BBOBFGS Logistic
function loss(p)
    sol = solve(Log_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_log.u , lb=LB, ub=UB)
result_bbobfgs_log = Optimization.solve(optprob, BFGS())
pred_bbobfgs_log = Array(solve(ODEProblem(structural_simplify(Log_mod), u0, tspan, result_bbobfgs_log.u), Tsit5(),saveat = tsteps))

###BBO LogisticTemp
cost_function = build_loss_objective(LogT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBT, ub=UBT) 
result_bbo_logt = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_logt = Array(solve(ODEProblem(structural_simplify(LogT_mod), u0, tspan, result_bbo_logt.u), Tsit5(),saveat = tsteps))
###BBOBFGS LogisticTemp
function loss(p)
    sol = solve(LogT_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_logt.u , lb=LBT, ub=UBT)
result_bbobfgs_logt = Optimization.solve(optprob, BFGS())
pred_bbobfgs_logt = Array(solve(ODEProblem(structural_simplify(LogT_mod), u0, tspan, result_bbobfgs_logt.u), Tsit5(),saveat = tsteps))

###BBO C
cost_function = build_loss_objective(C_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBC, ub=UBC) 
result_bbo_c = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_c = Array(solve(ODEProblem(structural_simplify(C_mod), u0, tspan, result_bbo_c.u), Tsit5(),saveat = tsteps))
###BBOBFGS C
function loss(p)
    sol = solve(C_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_c.u , lb=vec(LBC), ub=vec(UBC))
result_bbobfgs_c = Optimization.solve(optprob, BFGS()) 
pred_bbobfgs_c = Array(solve(ODEProblem(structural_simplify(C_mod), u0, tspan, result_bbobfgs_c.u), Tsit5(),saveat = tsteps))

###BBO CT
cost_function = build_loss_objective(CT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBCT, ub=UBCT) 
result_bbo_ct = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_ct = Array(solve(ODEProblem(structural_simplify(CT_mod), u0, tspan, result_bbo_ct.u), Tsit5(),saveat = tsteps))
###BBOBFGS CT
function loss(p)
    sol = solve(CT_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_ct.u , lb=vec(LBCT), ub=vec(UBCT))
result_bbobfgs_ct = Optimization.solve(optprob, BFGS())
pred_bbobfgs_ct = Array(solve(ODEProblem(structural_simplify(CT_mod), u0, tspan, result_bbobfgs_ct.u), Tsit5(),saveat = tsteps))

###BBO S
cost_function = build_loss_objective(S_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBC, ub=UBC) 
result_bbo_s = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_s = Array(solve(ODEProblem(structural_simplify(S_mod), u0, tspan, result_bbo_s.u), Tsit5(),saveat = tsteps))
###BBOBFGS S
function loss(p)
    sol = solve(S_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_s.u , lb=vec(LBC), ub=vec(UBC))
result_bbobfgs_s = Optimization.solve(optprob, BFGS())
pred_bbobfgs_s = Array(solve(ODEProblem(structural_simplify(S_mod), u0, tspan, result_bbobfgs_s.u), Tsit5(),saveat = tsteps))

###BBO ST
cost_function = build_loss_objective(ST_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBCT, ub=UBCT) 
result_bbo_st = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_st = Array(solve(ODEProblem(structural_simplify(ST_mod), u0, tspan, result_bbo_st.u), Tsit5(),saveat = tsteps))
###BBOBFGS ST
function loss(p)
    sol = solve(ST_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_st.u , lb=vec(LBCT), ub=vec(UBCT))
result_bbobfgs_st = Optimization.solve(optprob, BFGS()) #,reltol = 1e-8
pred_bbobfgs_st = Array(solve(ODEProblem(structural_simplify(ST_mod), u0, tspan, result_bbobfgs_st.u), Tsit5(),saveat = tsteps))

###BBO I
cost_function = build_loss_objective(I_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBC, ub=UBC) 
result_bbo_i = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_i = Array(solve(ODEProblem(structural_simplify(I_mod), u0, tspan, result_bbo_i.u), Tsit5(),saveat = tsteps))
###BBOBFGS I
function loss(p)
    sol = solve(I_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_i.u , lb=vec(LBC), ub=vec(UBC))
result_bbobfgs_i = Optimization.solve(optprob, BFGS()) #,reltol = 1e-8
pred_bbobfgs_i = Array(solve(ODEProblem(structural_simplify(I_mod), u0, tspan, result_bbobfgs_i.u), Tsit5(),saveat = tsteps))

###BBO IT
cost_function = build_loss_objective(IT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBCT, ub=UBCT) 
result_bbo_it = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_it = Array(solve(ODEProblem(structural_simplify(IT_mod), u0, tspan, result_bbo_it.u), Tsit5(),saveat = tsteps))
###BBOBFGS ST
function loss(p)
    sol = solve(IT_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_it.u , lb=vec(LBCT), ub=vec(UBCT))
result_bbobfgs_it = Optimization.solve(optprob, BFGS()) #,reltol = 1e-8
pred_bbobfgs_it = Array(solve(ODEProblem(structural_simplify(IT_mod), u0, tspan, result_bbobfgs_it.u), Tsit5(),saveat = tsteps))

###BBO H
cost_function = build_loss_objective(H_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBH, ub=UBH) 
result_bbo_h = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_h = Array(solve(ODEProblem(structural_simplify(H_mod), u0, tspan, result_bbo_h.u), Tsit5(),saveat = tsteps))
###BBOBFGS S
function loss(p)
    sol = solve(H_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_h.u , lb=vec(LBH), ub=vec(UBH))
result_bbobfgs_h = Optimization.solve(optprob, BFGS())
pred_bbobfgs_h = Array(solve(ODEProblem(structural_simplify(H_mod), u0, tspan, result_bbobfgs_h.u), Tsit5(),saveat = tsteps))

###BBO HT
cost_function = build_loss_objective(HT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=10_000,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBHT, ub=UBHT) 
result_bbo_ht = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=10_000) # callback=callback,
pred_bbo_ht = Array(solve(ODEProblem(structural_simplify(HT_mod), u0, tspan, result_bbo_ht.u), Tsit5(),saveat = tsteps))
###BBOBFGS HT
function loss(p)
    sol = solve(HT_prob, Tsit5(), p = p, saveat = tsteps)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_ht.u , lb=vec(LBHT), ub=vec(UBHT))
result_bbobfgs_ht = Optimization.solve(optprob, BFGS())
pred_bbobfgs_ht = Array(solve(ODEProblem(structural_simplify(HT_mod), u0, tspan, result_bbobfgs_ht.u), Tsit5(),saveat = tsteps))

###Retain best optimisation method for each model based on SSError...likely very small difference
if isempty(gdf_herb)
pred_log_name = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_log).^2, dims=2))) ? "pred_bbo_log" : "pred_bbobfgs_log"
pred_logt_name = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ? "pred_bbo_logt" : "pred_bbobfgs_logt"
pred_c_name = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ? "pred_bbo_c" : "pred_bbobfgs_c"
pred_ct_name = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ? "pred_bbo_ct" : "pred_bbobfgs_ct"
pred_s_name = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ? "pred_bbo_s" : "pred_bbobfgs_s"    
pred_st_name = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ? "pred_bbo_st" : "pred_bbobfgs_st"    
pred_i_name = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ? "pred_bbo_i" : "pred_bbobfgs_i"    
pred_it_name = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ? "pred_bbo_it" : "pred_bbobfgs_it"     
else
pred_log_name = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_log).^2, dims=2))) ? "pred_bbo_log" : "pred_bbobfgs_log"
pred_logt_name = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ? "pred_bbo_logt" : "pred_bbobfgs_logt"
pred_c_name = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ? "pred_bbo_c" : "pred_bbobfgs_c"
pred_ct_name = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ? "pred_bbo_ct" : "pred_bbobfgs_ct"
pred_s_name = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ? "pred_bbo_s" : "pred_bbobfgs_s"    
pred_st_name = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ? "pred_bbo_st" : "pred_bbobfgs_st"    
pred_i_name = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ? "pred_bbo_i" : "pred_bbobfgs_i"    
pred_it_name = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ? "pred_bbo_it" : "pred_bbobfgs_it"   
pred_h_name = sum(vec(sum((Data-pred_bbo_h).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_h).^2, dims=2))) ? "pred_bbo_h" : "pred_bbobfgs_h"    
pred_ht_name = sum(vec(sum((Data-pred_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ht).^2, dims=2))) ? "pred_bbo_ht" : "pred_bbobfgs_ht"      
end

###Retain best optimisation method for each model based on SSError...likely very small difference
if isempty(gdf_herb)
pred_log = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_log).^2, dims=2))) ?  pred_bbo_log  :  pred_bbobfgs_log 
pred_logt = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ?  pred_bbo_logt  :  pred_bbobfgs_logt 
pred_c = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ?  pred_bbo_c  :  pred_bbobfgs_c 
pred_ct = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ?  pred_bbo_ct  :  pred_bbobfgs_ct 
pred_s = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ?  pred_bbo_s  :  pred_bbobfgs_s     
pred_st = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ?  pred_bbo_st  :  pred_bbobfgs_st     
pred_i = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ?  pred_bbo_i  :  pred_bbobfgs_i     
pred_it = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ?  pred_bbo_it  :  pred_bbobfgs_it         
else    
pred_log = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_log).^2, dims=2))) ?  pred_bbo_log  :  pred_bbobfgs_log 
pred_logt = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ?  pred_bbo_logt  :  pred_bbobfgs_logt 
pred_c = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ?  pred_bbo_c  :  pred_bbobfgs_c 
pred_ct = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ?  pred_bbo_ct  :  pred_bbobfgs_ct 
pred_s = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ?  pred_bbo_s  :  pred_bbobfgs_s     
pred_st = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ?  pred_bbo_st  :  pred_bbobfgs_st     
pred_i = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ?  pred_bbo_i  :  pred_bbobfgs_i     
pred_it = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ?  pred_bbo_it  :  pred_bbobfgs_it    
pred_h = sum(vec(sum((Data-pred_bbo_h).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_h).^2, dims=2))) ?  pred_bbo_h  :  pred_bbobfgs_h     
pred_ht = sum(vec(sum((Data-pred_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ht).^2, dims=2))) ?  pred_bbo_ht  :  pred_bbobfgs_ht       
end

if isempty(gdf_herb)
result_log = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data- pred_bbobfgs_log).^2, dims=2))) ?   result_bbo_log  :   result_bbobfgs_log 
result_logt = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ?   result_bbo_logt  :   result_bbobfgs_logt 
result_c = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ?   result_bbo_c  :   result_bbobfgs_c 
result_ct = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ?   result_bbo_ct  :   result_bbobfgs_ct 
result_s = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ?   result_bbo_s  :   result_bbobfgs_s     
result_st = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ?   result_bbo_st  :   result_bbobfgs_st     
result_i = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ?   result_bbo_i  :   result_bbobfgs_i     
result_it = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ?   result_bbo_it  :   result_bbobfgs_it          
else   
result_log = sum(vec(sum((Data-pred_bbo_log).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_log).^2, dims=2))) ?   result_bbo_log  :   result_bbobfgs_log 
result_logt = sum(vec(sum((Data-pred_bbo_logt).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_logt).^2, dims=2))) ?   result_bbo_logt  :   result_bbobfgs_logt 
result_c = sum(vec(sum((Data-pred_bbo_c).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_c).^2, dims=2))) ?   result_bbo_c  :   result_bbobfgs_c 
result_ct = sum(vec(sum((Data-pred_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ct).^2, dims=2))) ?   result_bbo_ct  :   result_bbobfgs_ct 
result_s = sum(vec(sum((Data-pred_bbo_s).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_s).^2, dims=2))) ?   result_bbo_s  :  result_bbobfgs_s     
result_st = sum(vec(sum((Data-pred_bbo_st).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_st).^2, dims=2))) ?  result_bbo_st  :  result_bbobfgs_st     
result_i = sum(vec(sum((Data-pred_bbo_i).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_i).^2, dims=2))) ?  result_bbo_i  :  result_bbobfgs_i     
result_it = sum(vec(sum((Data-pred_bbo_it).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_it).^2, dims=2))) ?  result_bbo_it  :  result_bbobfgs_it    
result_h = sum(vec(sum((Data-pred_bbo_h).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_h).^2, dims=2))) ?  result_bbo_h  :  result_bbobfgs_h     
result_ht = sum(vec(sum((Data-pred_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-pred_bbobfgs_ht).^2, dims=2))) ?  result_bbo_ht  :  result_bbobfgs_ht       
end


if isempty(gdf_herb)    
modelname=[pred_log_name ,pred_logt_name, pred_c_name, pred_ct_name,  pred_s_name, pred_st_name, pred_i_name, pred_it_name]
names=pushfirst!(modelname, "model")
else        
modelname=[pred_log_name ,pred_logt_name, pred_c_name, pred_ct_name,  pred_s_name, pred_st_name, pred_i_name, pred_it_name, pred_h_name, pred_ht_name]
names=pushfirst!(modelname, "model")
end

###Retain best optim method for each model , compare SSERROR
if isempty(gdf_herb)    
df=DataFrame(
    a=taxa, 
    b=vec(sum((Data-pred_log).^2, dims=2)), 
    c=vec(sum((Data-pred_logt).^2, dims=2)), 
    d=vec(sum((Data-pred_c).^2, dims=2)),
    e=vec(sum((Data-pred_ct).^2, dims=2)),    
    f=vec(sum((Data-pred_s).^2, dims=2)),    
    g=vec(sum((Data-pred_st).^2, dims=2)),
    h=vec(sum((Data-pred_i).^2, dims=2)),
    i=vec(sum((Data-pred_it).^2, dims=2)))
df=permutedims(rename!(df, names),1)
df.mean = sum(eachcol(df[!,2:(n+1)]))./size(df[!,2:(n+1)])[2] #./size(tsteps)[1] #divide by tsteps to correct for sites with more or less samples 
df.lake.=lake
df=sort(df, :mean)
CSV.write(string("Output/shortruns/",lake, "_", run, "_modelerror.csv"), df)
else
df=DataFrame(
    a=taxa, 
    b=vec(sum((Data-pred_log).^2, dims=2)), 
    c=vec(sum((Data-pred_logt).^2, dims=2)), 
    d=vec(sum((Data-pred_c).^2, dims=2)),
    e=vec(sum((Data-pred_ct).^2, dims=2)),    
    f=vec(sum((Data-pred_s).^2, dims=2)),    
    g=vec(sum((Data-pred_st).^2, dims=2)),
    h=vec(sum((Data-pred_i).^2, dims=2)),
    i=vec(sum((Data-pred_it).^2, dims=2)),
    j=vec(sum((Data-pred_h).^2, dims=2)),
    k=vec(sum((Data-pred_ht).^2, dims=2)))
df=permutedims(rename!(df, names),1)
df.mean = sum(eachcol(df[!,2:(n+1)]))./size(df[!,2:(n+1)])[2] #./size(tsteps)[1] #divide by tsteps to correct for sites with more or less samples 
df.lake.=lake
df=sort(df, :mean)
CSV.write(string("Output/shortruns/",lake,"_", run, "_modelerror.csv"), df)
end

###Predictions
if isempty(gdf_herb) 
CSV.write(string("Output/shortruns/",lake,"_", run,"_pred.csv"),
        outerjoin(stack(DataFrame(hcat(taxa[1:n], pred_log), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:log),
            stack(DataFrame(hcat(taxa[1:n], pred_logt), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:logt),    
            stack(DataFrame(hcat(taxa[1:n], pred_c), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:c), 
            stack(DataFrame(hcat(taxa[1:n], pred_ct), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ct), 
            stack(DataFrame(hcat(taxa[1:n], pred_s), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:s),
            stack(DataFrame(hcat(taxa[1:n], pred_st), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:st), 
            stack(DataFrame(hcat(taxa[1:n], pred_i), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:i), 
            stack(DataFrame(hcat(taxa[1:n], pred_it), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:it), 
            on=[:taxa; :MedCalAge]))
else
CSV.write(string("Output/shortruns/",lake,"_", run,"_pred.csv"),
        outerjoin(stack(DataFrame(hcat(taxa[1:n], pred_log), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:log), 
            stack(DataFrame(hcat(taxa[1:n], pred_logt), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:logt),    
            stack(DataFrame(hcat(taxa[1:n], pred_c), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:c), 
            stack(DataFrame(hcat(taxa[1:n], pred_ct), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ct), 
            stack(DataFrame(hcat(taxa[1:n], pred_s), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:s),
            stack(DataFrame(hcat(taxa[1:n], pred_st), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:st), 
            stack(DataFrame(hcat(taxa[1:n], pred_i), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:i), 
            stack(DataFrame(hcat(taxa[1:n], pred_it), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:it), 
            stack(DataFrame(hcat(taxa[1:n], pred_h), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:h), 
            stack(DataFrame(hcat(taxa[1:n], pred_ht), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(data_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ht), 
            on=[:taxa; :MedCalAge]))   
end

###Parameters - Growth
if isempty(gdf_herb)    
series = [result_log.u, result_logt.u, result_c.u[1:n], result_ct.u[1:n], result_s.u[1:n], result_st.u[1:n], result_i.u[1:n], result_it.u[1:n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[pred_log_name, pred_logt_name, pred_c_name, pred_ct_name, pred_s_name, pred_st_name, pred_i_name, pred_it_name], s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/",lake,"_", run,"_g.csv"), df)
else
series = [result_log.u, result_logt.u, result_c.u[1:n], result_ct.u[1:n], result_s.u[1:n], result_st.u[1:n], result_i.u[1:n], result_it.u[1:n], result_h.u[1:n], result_ht.u[1:n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[pred_log_name, pred_logt_name, pred_c_name, pred_ct_name, pred_s_name, pred_st_name, pred_i_name, pred_it_name, pred_h_name, pred_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/",lake,"_", run, "_g.csv"), df)
end

###Parameters - Comp +herb
if isempty(gdf_herb)   
series = [result_c.u[n+1:2n], result_ct.u[n+1:2n], result_s.u[n+1:2n], result_st.u[n+1:2n], result_i.u[n+1:2n], result_it.u[n+1:2n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(c=[pred_c_name, pred_ct_name, pred_s_name, pred_st_name, pred_i_name, pred_it_name], s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/",lake,"_", run, "_cih.csv"), df)
else
series = [result_c.u[n+1:2n], result_ct.u[n+1:2n], result_s.u[n+1:2n], result_st.u[n+1:2n], result_i.u[n+1:2n], result_it.u[n+1:2n], result_h.u[n+1:2n], result_ht.u[n+1:2n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[pred_c_name, pred_ct_name, pred_s_name, pred_st_name, pred_i_name, pred_it_name, pred_h_name, pred_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/",lake, run, "_cih.csv"), df)
end
