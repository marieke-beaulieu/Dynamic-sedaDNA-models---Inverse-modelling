#!/usr/bin/env julia
print("Short run using ...")

#Import data and reshape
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
dataset = CSV.read("Output/data/NewDataset.csv", DataFrame, header=[1,], drop=[1,], missingstring="NA")
select!(dataset, Not(1))
modeldata = CSV.read("Output/data/GAMDataset.csv", DataFrame, header=[1,], drop=[1,2,],missingstring="NA")
dropmissing!(dataset, :Repeats_Prop_Weighted)
filter(:Repeats_Prop_Weighted => ismissing, dataset)

#Select taxa

planttaxa=["Betula", "Pinus", "Saliceae", "Ribes.spicatum","Alnus.incana", "Prunus.padus","Populus.tremula" , "Andromeda.polifolia","Dryas.octopetala","Empetrum.nigrum","Vaccinium.uliginosum",
    "Vaccinium.vitis.idaea","Vaccinium.myrtillus","Avenella.flexuosa", "Oreojuncus.trifidus","Linnaea.borealis", "Saxifraga.oppositifolia"]
trees=["Betula", "Pinus", "Saliceae", "Ribes.spicatum","Alnus.incana", "Prunus.padus","Populus.tremula"]
mammaltaxa=["Rangifer.tarandus"]

#All lakes data
playset = dataset[∈(planttaxa).(dataset.Taxa_sedaDNA), :] ###select plant taxa to model from full dataset
herbivory =dataset[∈(mammaltaxa).(dataset.Taxa_sedaDNA), :]
herbivorymod =modeldata[∈(mammaltaxa).(modeldata.Taxa_sedaDNA), :]

###Temperature forcing data
LakeInfo = CSV.read("Output/data/sciadv.abo7434_data_s2.csv", DataFrame, header=[1,], normalizenames=true, missingstring="NA")
LakeInfo = dropmissing(unique(LakeInfo[:, [:Lake_name, :Latitude, :Longitude]]))
JulyTemp = CSV.read("Output/data/July_temperature_CHELSA_for_Marieke.csv", DataFrame, header=[1,])
JulyTemp = dropmissing(unique(JulyTemp[:, [:Longitude, :Latitude, :jult, :bp]]))
JulyTemp_id = dropmissing(leftjoin(LakeInfo, JulyTemp, on=[:Latitude, :Longitude]))
JulyTemp_id.bp = JulyTemp_id.bp * 1000
JulyTemp_id.NJULT = (JulyTemp_id.jult .- minimum(JulyTemp_id.jult))/(maximum(JulyTemp_id.jult)-minimum(JulyTemp_id.jult))

###Plants
gdf_lake = unique!(sort!(playset[playset[:,"Lake_name"] .== lake, :], [order(:Taxa_sedaDNA), order(:MedCalAge, rev=true)]))

gdf = groupby(gdf_lake, :Taxa_sedaDNA)
gdf_wide_lake=unstack(gdf_lake, :MedCalAge, :Repeats_Prop_Weighted)
gdf_wide_lake=dropmissing(gdf_wide_lake)
gdf_wide_lake=dropmissing(gdf_wide_lake[sum(eachcol(gdf_wide_lake[!,4:end])).>0,:]) 
gdf_wide_lake = @rorderby gdf_wide_lake findfirst(==(:Taxa_sedaDNA), planttaxa)
data_matrix=Matrix(select(gdf_wide_lake, Not(1:3)))[:, begin:end-5]
test_matrix=Matrix(select(gdf_wide_lake, Not(1:3)))

###Herbivory
gdf_herb = unique!(sort!(herbivorymod[herbivorymod[:,"Lake_name"] .== lake, :], [order(:Taxa_sedaDNA), order(:MedCalAge, rev=true)]))
gdfh = groupby(gdf_herb, :Taxa_sedaDNA)
gdf_wide_herb=unstack(gdf_herb, :MedCalAge, :Repeats_GAMmodelled)
gdf_herb.bp = -gdf_herb.MedCalAge/500 .+ first(sort(playset.MedCalAge, rev=true))/500



###Sum of Trees
ntree = length(gdf_wide_lake[∈(trees).(gdf_wide_lake.Taxa_sedaDNA), :].Taxa_sedaDNA)

CHELSA_T = sort!(JulyTemp_id[JulyTemp_id[:,"Lake_name"] .== lake, :], order(:bp))
#normalize time for the CHELSA data
CHELSA_T.bp = -CHELSA_T.bp/500 .+ first(sort(playset.MedCalAge, rev=true))/500
TempForce = sort!(CHELSA_T, :bp)

n=length(gdf_wide_lake.Taxa_sedaDNA)
@assert all(all(sort(gdf[1].MedCalAge) .== sort(df.MedCalAge)) for df in gdf[2:end]) #throws error if missing timestep for give species 
tsteps = .- sort(gdf[1].MedCalAge, rev=true)[begin:end-5]./500 .+ first(sort(playset.MedCalAge, rev=true))/500
teststeps = .- sort(gdf[1].MedCalAge, rev=true)./500 .+ first(sort(playset.MedCalAge, rev=true))/500
taxa = Vector(gdf_wide_lake.Taxa_sedaDNA)

tspan = (Float64(first(tsteps)),Float64(last(tsteps)))
testspan = (Float64(first(teststeps)),Float64(last(teststeps)))
u0 = zeros(n)
for i in 1:n
    u0[i]= data_matrix[i,1] + data_matrix[i,2]+ data_matrix[i,3] == 0.0 ? 0.001 : (data_matrix[i,1] + data_matrix[i,2]+ data_matrix[i,3])/3
end

Params = CSV.read(string("Output/data/",lake,"_CompTemp_Params.csv"), DataFrame)
#intra
ρintra =Params[!,6][1:n]
cintra =Params[!,6][n+1:2n]
#intra_temp
ρintra_temp =Params[!,7][1:n]
cintra_temp =Params[!,7][n+1:2n]
Rintra_temp =Params[!,7][2n+1:3n] 
#comp
ρcomp =Params[!,8][1:n]
ccomp =Params[!,8][n+1:2n]
icomp =Params[!,8][3n+1:4n]
#comp_temp
ρcomp_temp =Params[!,9][1:n]
ccomp_temp =Params[!,9][n+1:2n]
Rcomp_temp =Params[!,9][2n+1:3n] 
icomp_temp =Params[!,9][3n+1:4n]
#shade
ρshade =Params[!,10][1:n]
cshade =Params[!,10][n+1:2n]
ishade =Params[!,10][3n+1:4n]
#shade_temp
ρshade_temp =Params[!,11][1:n]
cshade_temp =Params[!,11][n+1:2n]
Rshade_temp =Params[!,11][2n+1:3n] 
ishade_temp =Params[!,11][3n+1:4n]
#herb
if isempty(gdf_herb)
    print("no h\n")
else  
ρherb =Params[!,12][1:n]
cherb =Params[!,12][n+1:2n]
aherb =Params[!,12][3n+1:4n]
end 
#herb_temp
if isempty(gdf_herb)
    print("no h\n")
else  
ρherb_temp =Params[!,13][1:n]
cherb_temp =Params[!,13][n+1:2n]
Rherb_temp =Params[!,13][2n+1:3n] 
aherb_temp =Params[!,13][3n+1:4n]
end 


###Variables and forcings to use in models 
@variables t, N(..)[1:n]
K=1
D = Differential(t) 
#Temperature forcing variable
interp_linear = LinearInterpolation(TempForce.bp, TempForce.NJULT)
T(t) = interp_linear(t)
@register_symbolic T(t)
#Herbivory forcing
interp_linear2 = LinearInterpolation(gdf_herb.bp, gdf_herb.Repeats_GAMmodelled)
H(t) = interp_linear2(t)
@register_symbolic H(t)
#competition
m=ones(n,n)
m[diagind(m)] .= 0.0
#shading
l=ones(n,n)
l[:, ntree+1:end] .= 0.0
l[diagind(l)] .= 0.0
ub=10
lb=0

####Intra model Pellisier et al. 2017 
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
end
@named I_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ .-  c .*N(t))) #old
I_prob = ODEProblem(I_mod, u0, testspan, (ρintra, cintra))
print("Specify i mod\n")

####Intra model Pellisier et al. 2017 temp dependant 
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    R[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    
end
@named IT_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ + R * T(t) .-  c .*N(t)))
IT_prob = ODEProblem(IT_mod, u0, testspan, (ρintra_temp, cintra_temp, Rintra_temp))
print("Specify iT mod\n")

####Competition model Pellisier et al. 2017 
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    i[1:n], [bounds=(lb, ub), tunable=true]
end
@named C_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ  .-  c .*N(t)  .-  (i .* m *N(t))))
C_prob = ODEProblem(C_mod, u0, testspan, (ρcomp, ccomp, icomp))
print("Specify c mod\n")

####Competition model Pellisier et al. 2017 temp dependant 
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    R[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    i[1:n], [bounds=(lb, ub), tunable=true]
    
end
@named CT_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ + R * T(t) .-  c .*N(t)  .-  (i .* m *N(t))))
CT_prob = ODEProblem(CT_mod, u0, testspan, (ρcomp_temp, ccomp_temp, icomp_temp, Rcomp_temp))
print("Specify cT mod\n")

####Shading Competition (only trees) temp model Pellisier et al. 2018 (no herbivory)
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    i[1:n], [bounds=(lb, ub), tunable=true]
end
@named S_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ  .- c.*N(t)  .-  (i .* l *N(t))))
S_prob = ODEProblem(S_mod, u0, testspan, (ρshade, cshade, ishade))
print("Specify s mod\n")

####Shading Competition (only trees) temp model Pellisier et al. 2018 (no herbivory)
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    R[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    i[1:n], [bounds=(lb, ub), tunable=true]
    
end
@named ST_mod = ODESystem(D.(N(t)) .~ N(t) .* (ρ + R*T(t) .- c.*N(t)  .-  (i .* l *N(t))))
ST_prob = ODEProblem(ST_mod, u0, testspan, (ρshade_temp, cshade_temp, ishade_temp, Rshade_temp))
print("Specify sT mod\n")

if isempty(gdf_herb)
    print("no h\n")
else 
####Herbivory model 
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    a[1:n], [bounds=(-ub, ub), tunable=true]
end
@named H_mod = ODESystem(D.(N(t)) .~ N(t).*(ρ .- c.*N(t) -a *H(t)))
H_prob = ODEProblem(H_mod, u0, testspan, (ρherb, cherb, aherb))
print("Specify h mod\n")

########Herbivory model  with temp
@parameters begin
    ρ[1:n], [bounds=(lb, ub), tunable=true]
    R[1:n], [bounds=(lb, ub), tunable=true]
    c[1:n], [bounds=(lb, ub), tunable=true]
    a[1:n], [bounds=(-ub, ub), tunable=true]
end
@named HT_mod = ODESystem(D.(N(t)) .~ N(t).*(ρ + R*T(t) - c.*N(t) - a*H(t)) )
HT_prob = ODEProblem(HT_mod, u0, testspan, (ρherb_temp, cherb_temp, aherb_temp, Rherb_temp))
print("Specify hT mod\n")
end

##parameter boundaries
Data = data_matrix
LB1 =repeat([0.0001], n)
UB1 = repeat([ub], n)
LB2 =repeat([0.0001], n*2)
UB2 = repeat([ub], n*2)
LB3 =repeat([0.0001], n*3)
UB3 = repeat([ub], n*3)
LB4 =repeat([0.0001], n*4)
UB4 = repeat([ub], n*4)
LBH3 = [repeat([0.0001], n*2); repeat([-ub], n)]
LBH4 = [repeat([0.0001], n*2); repeat([-ub], n); repeat([0.0001], n)]
maxiters=5_000
print("Specify start params\n")

###BBO I
cost_function = build_loss_objective(I_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB2, ub=UB2) 
result_bbo_i = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_i = Array(solve(ODEProblem(I_mod, u0, testspan, result_bbo_i.u), Tsit5(),saveat = tsteps))
test_bbo_i = Array(solve(ODEProblem(I_mod, u0, testspan, result_bbo_i.u), Tsit5(),saveat = teststeps))

###BBOBFGS I
function loss(p)
    sol = solve(I_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_i.u , lb=vec(LB2), ub=vec(UB2))
result_bbobfgs_i = Optimization.solve(optprob, BFGS(), maxiters=maxiters)
train_bbobfgs_i = Array(solve(ODEProblem(I_mod, u0, testspan, result_bbobfgs_i.u), Tsit5(),saveat = tsteps))
test_bbobfgs_i = Array(solve(ODEProblem(I_mod, u0, testspan, result_bbobfgs_i.u), Tsit5(),saveat = teststeps))
print("optimize i mod\n")

###BBO IT
cost_function = build_loss_objective(IT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB3, ub=UB3) 
result_bbo_it = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_it = Array(solve(ODEProblem(IT_mod, u0, testspan, result_bbo_it.u), Tsit5(),saveat = tsteps))
test_bbo_it = Array(solve(ODEProblem(IT_mod, u0, testspan, result_bbo_it.u), Tsit5(),saveat = teststeps))
###BBOBFGS IT
function loss(p)
    sol = solve(IT_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_it.u , lb=vec(LB3), ub=vec(UB3))
result_bbobfgs_it = Optimization.solve(optprob, BFGS(), maxiters=maxiters) #,reltol = 1e-8
train_bbobfgs_it = Array(solve(ODEProblem(IT_mod, u0, testspan, result_bbobfgs_it.u), Tsit5(),saveat = tsteps))
test_bbobfgs_it = Array(solve(ODEProblem(IT_mod, u0, testspan, result_bbobfgs_it.u), Tsit5(),saveat = teststeps))
print("optimize iT mod\n")

###BBO C
cost_function = build_loss_objective(C_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB3, ub=UB3) 
result_bbo_c = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_c = Array(solve(ODEProblem(C_mod, u0, testspan, result_bbo_c.u), Tsit5(),saveat = tsteps))
test_bbo_c = Array(solve(ODEProblem(C_mod, u0, testspan, result_bbo_c.u), Tsit5(),saveat = teststeps))
###BBOBFGS C
function loss(p)
    sol = solve(C_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_c.u , lb=vec(LB3), ub=vec(UB3))
result_bbobfgs_c = Optimization.solve(optprob, BFGS(), maxiters=maxiters)
train_bbobfgs_c = Array(solve(ODEProblem(C_mod, u0, testspan, result_bbobfgs_c.u), Tsit5(),saveat = tsteps))
test_bbobfgs_c = Array(solve(ODEProblem(C_mod, u0, testspan, result_bbobfgs_c.u), Tsit5(),saveat = teststeps))
print("optimize c mod\n")

###BBO CT
cost_function = build_loss_objective(CT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB4, ub=UB4) 
result_bbo_ct = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_ct = Array(solve(ODEProblem(CT_mod, u0, testspan, result_bbo_ct.u), Tsit5(),saveat = tsteps))
test_bbo_ct = Array(solve(ODEProblem(CT_mod, u0, testspan, result_bbo_ct.u), Tsit5(),saveat = teststeps))

###BBOBFGS CT
function loss(p)
    sol = solve(CT_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_ct.u , lb=vec(LB4), ub=vec(UB4))
result_bbobfgs_ct = Optimization.solve(optprob, BFGS(), maxiters=maxiters) #,reltol = 1e-8
train_bbobfgs_ct = Array(solve(ODEProblem(CT_mod, u0, testspan, result_bbobfgs_ct.u), Tsit5(),saveat = tsteps))
test_bbobfgs_ct = Array(solve(ODEProblem(CT_mod, u0, testspan, result_bbobfgs_ct.u), Tsit5(),saveat = teststeps))
print("optimize cT mod\n")

###BBO S
cost_function = build_loss_objective(S_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB3, ub=UB3) 
result_bbo_s = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_s = Array(solve(ODEProblem(S_mod, u0, testspan, result_bbo_s.u), Tsit5(),saveat = tsteps))
test_bbo_s = Array(solve(ODEProblem(S_mod, u0, testspan, result_bbo_s.u), Tsit5(),saveat = teststeps))

###BBOBFGS S
function loss(p)
    sol = solve(S_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_s.u , lb=vec(LB3), ub=vec(UB3))
result_bbobfgs_s = Optimization.solve(optprob, BFGS(), maxiters=maxiters)
train_bbobfgs_s = Array(solve(ODEProblem(S_mod, u0, testspan, result_bbobfgs_s.u), Tsit5(),saveat = tsteps))
test_bbobfgs_s = Array(solve(ODEProblem(S_mod, u0, testspan, result_bbobfgs_s.u), Tsit5(),saveat = teststeps))
print("optimize s mod\n")

###BBO ST
cost_function = build_loss_objective(ST_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LB4, ub=UB4) 
result_bbo_st = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_st = Array(solve(ODEProblem(ST_mod, u0, testspan, result_bbo_st.u), Tsit5(),saveat = tsteps))
test_bbo_st = Array(solve(ODEProblem(ST_mod, u0, testspan, result_bbo_st.u), Tsit5(),saveat = teststeps))
###BBOBFGS ST
function loss(p)
    sol = solve(ST_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_st.u , lb=vec(LB4), ub=vec(UB4))
result_bbobfgs_st = Optimization.solve(optprob, BFGS(), maxiters=maxiters)
train_bbobfgs_st = Array(solve(ODEProblem(ST_mod, u0, testspan, result_bbobfgs_st.u), Tsit5(),saveat = tsteps))
test_bbobfgs_st = Array(solve(ODEProblem(ST_mod, u0, testspan, result_bbobfgs_st.u), Tsit5(),saveat = teststeps))
print("optimize sT mod\n")

if isempty(gdf_herb)
    print("no h\n")
else   
###BBO H
cost_function = build_loss_objective(H_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBH3, ub=UB3) 
result_bbo_h = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) 
train_bbo_h = Array(solve(ODEProblem(H_mod, u0, testspan, result_bbo_h.u), Tsit5(),saveat = tsteps))
test_bbo_h = Array(solve(ODEProblem(H_mod, u0, testspan, result_bbo_h.u), Tsit5(),saveat = teststeps))
###BBOBFGS H
function loss(p)
    sol = solve(H_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_h.u , lb=vec(LBH3), ub=vec(UB3))
result_bbobfgs_h = Optimization.solve(optprob, BFGS(initial_stepnorm=0.01), maxiters=maxiters, reltol=1e-6)
train_bbobfgs_h = Array(solve(ODEProblem(H_mod, u0, testspan, result_bbobfgs_h.u), Tsit5(),saveat = tsteps))
test_bbobfgs_h = Array(solve(ODEProblem(H_mod, u0, testspan, result_bbobfgs_h.u), Tsit5(),saveat = teststeps))
  
print("optimize h mod\n")
end

if isempty(gdf_herb)
    print("no h\n")
else ###BBO HT
cost_function = build_loss_objective(HT_prob, Tsit5(), L2Loss(tsteps, Data, differ_weight=0.5,data_weight=0.5),Optimization.AutoForwardDiff(),maxiters=maxiters,verbose=true)
optprob = Optimization.OptimizationProblem(cost_function, u0, lb=LBH4, ub=UB4) 
result_bbo_ht = solve(optprob, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxiters=maxiters) # callback=callback,
train_bbo_ht = Array(solve(ODEProblem(HT_mod, u0, testspan, result_bbo_ht.u), Tsit5(),saveat = tsteps))
test_bbo_ht = Array(solve(ODEProblem(HT_mod, u0, testspan, result_bbo_ht.u), Tsit5(),saveat = teststeps))


###BBOBFGS HT
function loss(p)
    sol = solve(HT_prob, Tsit5(), p = p, saveat = tsteps, abstol=1e-6, reltol = 1e-6)
    if size(sol) == size(Data)
        return sum(abs2, sol .- Data)
    else
        return Inf
    end
end
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, result_bbo_ht.u , lb=vec(LBH4), ub=vec(UB4))
result_bbobfgs_ht = Optimization.solve(optprob, BFGS(initial_stepnorm=0.01),maxiters=maxiters, reltol=1e-6)
train_bbobfgs_ht = Array(solve(ODEProblem(HT_mod, u0, testspan, result_bbobfgs_ht.u), Tsit5(),saveat = tsteps))
test_bbobfgs_ht = Array(solve(ODEProblem(HT_mod, u0, testspan, result_bbobfgs_ht.u), Tsit5(),saveat = teststeps))
end

###Retain best optimisation method for each model based on SSError...likely very small difference
###id of best model bbo vs bfgs
if isempty(gdf_herb)
train_i_name = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ? "train_bbo_i" : "train_bbobfgs_i"    
train_it_name = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ? "train_bbo_it" : "train_bbobfgs_it"   
train_c_name = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ? "train_bbo_c" : "train_bbobfgs_c"
train_ct_name = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ? "train_bbo_ct" : "train_bbobfgs_ct"
train_s_name = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ? "train_bbo_s" : "train_bbobfgs_s"    
train_st_name = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ? "train_bbo_st" : "train_bbobfgs_st"    
  
else
train_i_name = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ? "train_bbo_i" : "train_bbobfgs_i"    
train_it_name = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ? "train_bbo_it" : "train_bbobfgs_it"   
train_c_name = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ? "train_bbo_c" : "train_bbobfgs_c"
train_ct_name = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ? "train_bbo_ct" : "train_bbobfgs_ct"
train_s_name = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ? "train_bbo_s" : "train_bbobfgs_s"    
train_st_name = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ? "train_bbo_st" : "train_bbobfgs_st"    
train_h_name = sum(vec(sum((Data-train_bbo_h).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_h).^2, dims=2))) ? "train_bbo_h" : "train_bbobfgs_h"    
train_ht_name = sum(vec(sum((Data-train_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ht).^2, dims=2))) ? "train_bbo_ht" : "train_bbobfgs_ht"      
end


####trained values of best model by taxa
if isempty(gdf_herb)
train_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?  train_bbo_i  :  train_bbobfgs_i     
train_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?  train_bbo_it  :  train_bbobfgs_it         
train_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?  train_bbo_c  :  train_bbobfgs_c 
train_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?  train_bbo_ct  :  train_bbobfgs_ct 
train_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?  train_bbo_s  :  train_bbobfgs_s     
train_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?  train_bbo_st  :  train_bbobfgs_st     
else    
train_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?  train_bbo_i  :  train_bbobfgs_i     
train_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?  train_bbo_it  :  train_bbobfgs_it    
train_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?  train_bbo_c  :  train_bbobfgs_c 
train_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?  train_bbo_ct  :  train_bbobfgs_ct 
train_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?  train_bbo_s  :  train_bbobfgs_s     
train_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?  train_bbo_st  :  train_bbobfgs_st     
train_h = sum(vec(sum((Data-train_bbo_h).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_h).^2, dims=2))) ?  train_bbo_h  :  train_bbobfgs_h     
train_ht = sum(vec(sum((Data-train_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ht).^2, dims=2))) ?  train_bbo_ht  :  train_bbobfgs_ht       
end

####test taxa values of best model (all datapoints, not just the last 5...)
if isempty(gdf_herb)
test_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?  test_bbo_i  :  test_bbobfgs_i     
test_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?  test_bbo_it  :  test_bbobfgs_it         
test_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?  test_bbo_c  :  test_bbobfgs_c 
test_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?  test_bbo_ct  :  test_bbobfgs_ct 
test_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?  test_bbo_s  :  test_bbobfgs_s     
test_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?  test_bbo_st  :  test_bbobfgs_st     
else    
test_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?  test_bbo_i  :  test_bbobfgs_i     
test_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?  test_bbo_it  :  test_bbobfgs_it    
test_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?  test_bbo_c  :  test_bbobfgs_c 
test_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?  test_bbo_ct  :  test_bbobfgs_ct 
test_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?  test_bbo_s  :  test_bbobfgs_s     
test_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?  test_bbo_st  :  test_bbobfgs_st     
test_h = sum(vec(sum((Data-train_bbo_h).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_h).^2, dims=2))) ?  test_bbo_h  :  test_bbobfgs_h     
test_ht = sum(vec(sum((Data-train_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ht).^2, dims=2))) ?  test_bbo_ht  :  test_bbobfgs_ht       
end

####Parameters of best model
if isempty(gdf_herb)
result_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?   result_bbo_i  :   result_bbobfgs_i     
result_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?   result_bbo_it  :   result_bbobfgs_it          
result_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?   result_bbo_c  :   result_bbobfgs_c 
result_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?   result_bbo_ct  :   result_bbobfgs_ct 
result_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?   result_bbo_s  :   result_bbobfgs_s     
result_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?   result_bbo_st  :   result_bbobfgs_st     
else   
result_i = sum(vec(sum((Data-train_bbo_i).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_i).^2, dims=2))) ?  result_bbo_i  :  result_bbobfgs_i     
result_it = sum(vec(sum((Data-train_bbo_it).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_it).^2, dims=2))) ?  result_bbo_it  :  result_bbobfgs_it    
result_c = sum(vec(sum((Data-train_bbo_c).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_c).^2, dims=2))) ?   result_bbo_c  :   result_bbobfgs_c 
result_ct = sum(vec(sum((Data-train_bbo_ct).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ct).^2, dims=2))) ?   result_bbo_ct  :   result_bbobfgs_ct 
result_s = sum(vec(sum((Data-train_bbo_s).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_s).^2, dims=2))) ?   result_bbo_s  :  result_bbobfgs_s     
result_st = sum(vec(sum((Data-train_bbo_st).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_st).^2, dims=2))) ?  result_bbo_st  :  result_bbobfgs_st     
result_h = sum(vec(sum((Data-train_bbo_h).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_h).^2, dims=2))) ?  result_bbo_h  :  result_bbobfgs_h     
result_ht = sum(vec(sum((Data-train_bbo_ht).^2, dims=2))) < sum(vec(sum((Data-train_bbobfgs_ht).^2, dims=2))) ?  result_bbo_ht  :  result_bbobfgs_ht       
end

###Retain best optim method for each model , compare SSERROR

if isempty(gdf_herb)    
modelname=[train_i_name, train_it_name, train_c_name, train_ct_name,  train_s_name, train_st_name]
names=pushfirst!(modelname, "model")
else        
modelname=[train_i_name, train_it_name, train_c_name, train_ct_name,  train_s_name, train_st_name,  train_h_name, train_ht_name]
names=pushfirst!(modelname, "model")
end
    
if isempty(gdf_herb)    
df=DataFrame(
    a=taxa, 
    d=vec(sum((Data-train_c).^2, dims=2)),
    e=vec(sum((Data-train_ct).^2, dims=2)),    
    f=vec(sum((Data-train_s).^2, dims=2)),    
    g=vec(sum((Data-train_st).^2, dims=2)),
    h=vec(sum((Data-train_i).^2, dims=2)),
    i=vec(sum((Data-train_it).^2, dims=2)))
df=permutedims(rename!(df, names),1)
df.mean = sum(eachcol(df[!,2:(n+1)]))./size(df[!,2:(n+1)])[2] #./size(tsteps)[1] #divide by tsteps to correct for sites with more or less samples 
df.lake.=lake
df=sort(df, :mean)
CSV.write(string("Output/shortruns/new6/",lake, "_", run, "_modelerror.csv"), df)
else
df=DataFrame(
    a=taxa, 
    d=vec(sum((Data-train_c).^2, dims=2)),
    e=vec(sum((Data-train_ct).^2, dims=2)),    
    f=vec(sum((Data-train_s).^2, dims=2)),    
    g=vec(sum((Data-train_st).^2, dims=2)),
    h=vec(sum((Data-train_i).^2, dims=2)),
    i=vec(sum((Data-train_it).^2, dims=2)),
    j=vec(sum((Data-train_h).^2, dims=2)),
    k=vec(sum((Data-train_ht).^2, dims=2)))
df=permutedims(rename!(df, names),1)
df.mean = sum(eachcol(df[!,2:(n+1)]))./size(df[!,2:(n+1)])[2] #./size(tsteps)[1] #divide by tsteps to correct for sites with more or less samples 
df.lake.=lake
df=sort(df, :mean)
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_modelerror.csv"), df)
end


###Predictions (including testing values [i.e. predictions of 5 last timepoints]
if isempty(gdf_herb) 
CSV.write(string("Output/shortruns/new6/",lake,"_", run,"_pred.csv"),
        outerjoin(  
            stack(DataFrame(hcat(taxa[1:n], test_c), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:c), 
            stack(DataFrame(hcat(taxa[1:n], test_ct), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ct), 
            stack(DataFrame(hcat(taxa[1:n], test_s), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:s),
            stack(DataFrame(hcat(taxa[1:n], test_st), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:st), 
            stack(DataFrame(hcat(taxa[1:n], test_i), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:i), 
            stack(DataFrame(hcat(taxa[1:n], test_it), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:it), 
            on=[:taxa; :MedCalAge]))
else
CSV.write(string("Output/shortruns/new6/",lake,"_", run,"_pred.csv"),
        outerjoin(
            stack(DataFrame(hcat(taxa[1:n], test_c), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:c), 
            stack(DataFrame(hcat(taxa[1:n], test_ct), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ct), 
            stack(DataFrame(hcat(taxa[1:n], test_s), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:s),
            stack(DataFrame(hcat(taxa[1:n], test_st), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:st), 
            stack(DataFrame(hcat(taxa[1:n], test_i), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:i), 
            stack(DataFrame(hcat(taxa[1:n], test_it), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:it), 
            stack(DataFrame(hcat(taxa[1:n], test_h), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:h), 
            stack(DataFrame(hcat(taxa[1:n], test_ht), ["taxa"; string.(gdf[1].MedCalAge)]), 2:size(test_matrix)[2]+1, variable_name=:MedCalAge, value_name=:ht), 
            on=[:taxa; :MedCalAge]))   
end

###Parameters - Growth
if isempty(gdf_herb)    
series = [result_i.u[1:n], result_it.u[1:n], result_c.u[1:n], result_ct.u[1:n], result_s.u[1:n], result_st.u[1:n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[ train_i_name, train_it_name, train_c_name, train_ct_name, train_s_name, train_st_name], s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run,"_g.csv"), df)
else
series = [result_i.u[1:n], result_it.u[1:n], result_c.u[1:n], result_ct.u[1:n], result_s.u[1:n], result_st.u[1:n], result_h.u[1:n], result_ht.u[1:n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[train_i_name, train_it_name, train_c_name, train_ct_name, train_s_name, train_st_name, train_h_name, train_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_g.csv"), df)
end

###Parameters - c
if isempty(gdf_herb)    
series = [result_i.u[n+1:2n], result_it.u[n+1:2n], result_c.u[n+1:2n], result_ct.u[n+1:2n], result_s.u[n+1:2n], result_st.u[n+1:2n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[ train_i_name, train_it_name, train_c_name, train_ct_name, train_s_name, train_st_name], s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run,"_c.csv"), df)
else
series = [result_i.u[n+1:2n], result_it.u[n+1:2n], result_c.u[n+1:2n], result_ct.u[n+1:2n], result_s.u[n+1:2n], result_st.u[n+1:2n], result_h.u[n+1:2n], result_ht.u[n+1:2n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[train_i_name, train_it_name, train_c_name, train_ct_name, train_s_name, train_st_name, train_h_name, train_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_c.csv"), df)
end

###Parameters - i og a
if isempty(gdf_herb)   
series = [result_c.u[2n+1:3n], result_ct.u[2n+1:3n], result_s.u[2n+1:3n], result_st.u[2n+1:3n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(c=[train_c_name, train_ct_name, train_s_name, train_st_name], s=series, r=rows), [:s, :r])
df=unstack(df, :c, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_ia.csv"), df)
else
series = [result_c.u[2n+1:3n], result_ct.u[2n+1:3n], result_s.u[2n+1:3n], result_st.u[2n+1:3n], result_h.u[2n+1:3n], result_ht.u[2n+1:3n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(c=[train_c_name, train_ct_name, train_s_name, train_st_name, train_h_name, train_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :c, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_ia.csv"), df)
end

###Parameters - R
if isempty(gdf_herb)    
series = [result_it.u[2n+1:3n], result_ct.u[3n+1:4n], result_st.u[3n+1:4n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[train_it_name, train_ct_name, train_st_name], s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run,"_R.csv"), df)
else
series = [result_it.u[2n+1:3n], result_ct.u[3n+1:4n], result_st.u[3n+1:4n],  result_ht.u[3n+1:4n]]
rows = [[1:length(s);] for s in series]
df = DataFrames.flatten(DataFrame(g=[train_it_name, train_ct_name, train_st_name, train_ht_name], 
            s=series, r=rows), [:s, :r])
df=unstack(df, :g, :s)
df.lake.=lake
df[!, "taxa"] .=  taxa[1:n]
CSV.write(string("Output/shortruns/new6/",lake,"_", run, "_R.csv"), df)
end
