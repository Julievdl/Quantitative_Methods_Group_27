# -*- coding: utf-8 -*-
#Created on Sun Nov 29 18:46:52 2026 """
#@author: Freek

#Vehicle Routing Proble
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from gurobipy import *
import pandas as pd
from matplotlib import cm
import builtins
#Model built up

model = Model('QML Assignment Q2')


#--- Data unpacking---

geo =np.loadtxt('geo_data.txt')
data_range=pd.read_csv('range_data.txt', sep=r'\s+', names=['Month', 'Values'])
print(geo)
print(data_range)
#---Parameters-----
geo = np.loadtxt('geo_data.txt')
loc_id =geo[:,0]        # id of all the locations
loc_id =list(loc_id)
xcoord=geo[:,1]        #x-coordinates of location       
ycoord=geo[:,2]        #y-coordinates of the location
#demand=geo[:,3]        #demand per location
readytime=geo[:,3]     #Delivery open time per location
duetime=geo[:,4]       #Delivery due time per location
servicetime=geo[:,5]   #Service time per location

assert(readytime<=duetime).all(),"ready time is later than due time; check the columns"



print("inputs")
print("xcoord", xcoord)
print()


M = 10**6               #Large number for big M
n_vehicles_A=3         #Number of Vehicles
capacity_A=100          #Capacity of vehicle_A
cost_A=100              #Cost of vehicle A
n_vehicles_B= 0        #Number of vehicles
capacity_B=100          #Capacity of a vehicle
cost_B=100                  #Cost of Vehicle_B
TIME_LIMIT = 300       # seconds per solve
PLOT_MONTH = 'January'
CASES = ['With time windows', 'Without time windows']



def windows(case):
    if case == CASES[0]:
        return geo[:, 3], geo[:, 4]
    return np.zeros(len(geo)), np.full(len(geo), 10000.0)





n_locations = len(geo)        # number of rows = number of locations
n_vehicles= n_vehicles_A  # + n_vehicles_B

demand=np.zeros(n_locations)
vehicle_costs=np.zeros(n_vehicles)
#vehicle_costs= np.zeros(n_locations,n_vehicles)
#vehicle_costs = np.zeros((len(n_locations), len(n_vehicles)))
capacity = np.zeros(n_vehicles)

print("n_locations:", type(n_locations), getattr(n_locations, "shape", None), n_locations)
print("n_vehicles:", type(n_vehicles), getattr(n_vehicles, "shape", None), n_vehicles)

for A in range(n_vehicles_A):
    vehicle_costs[A]= cost_A
    capacity[A]= capacity_A
    
for B in range(n_vehicles_A, n_vehicles):
       vehicle_costs[B]=cost_B
       capacity[B] =capacity_B
print(vehicle_costs)
print(capacity)


#----Define Sets---

N = range(len(geo))              # all locations, including the depot
N_star = [i for i in N if i != 0]     # customers
S=[]    #Set of Delivery locations
D=[]    #Set of Depots
V=[]   #Set of available Vehicles
T=[]   #Set of Months
ranges = pd.read_csv('range_data.txt', sep=r'\s+', names=['Month', 'Range'])
x_c, y_c, s = geo[:, 1], geo[:, 2], geo[:, 5]
N = range(len(geo))
N_star = [i for i in N if i != 0]
A = [(i, j) for i in N for j in N if i != j]
c = {(i, j): math.hypot(x_c[i] - x_c[j], y_c[i] - y_c[j]) for i, j in A}







#---Create Sets
model.update()


N= range(len(loc_id))
for i in N:
    if demand[i]>0:
        S.append(i)
D=[0] # the depot
        
V = range(n_vehicles)

ranges = data_range.rename(columns={'Values': 'Range'})  
print(N)
#Create distance matrix from coordinates.
lat,lon= np.radians(geo[:,0]),np.radians(geo[:,1])
d=np.zeros((len(N),len(N)))
for i in N:
    for j in N:
          a = np.sin((lat[j] - lat[i]) / 2)**2 + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2)**2
          d[i,j] = 2 * 6371 * np.arcsin(np.sqrt(a))
            

print('c')
#---Variables---

c = {(i,j): d[i,j] for i in N for j in N if i != j}
print('c')
#Binary variable indicating if truck travels between location i and j
#If vehicle v travels from node i to node j, 0= otherwise
arcs =[(i,j,v) for i in N for j in N for v in V if i!=j]
x = model.addVars(arcs, vtype=GRB.BINARY,name="x")
# x= {}
#  for i in N:
#    # for j in N:
#      #   for v in V:
#       #      x[i,j,v] = model.addVar(lb= 0, vtype=GRB.BINARY)

# Binary route in route for vehicle v
#if  vehicle v visits node i, 0=otherwise
z={}
for i in N:
    for v in V:
        z[i,v]= model.addVar(lb=0, vtype=GRB.BINARY)
 
#Vehicle is used
y ={}
for v in V:
      y[v] = model.addVar(lb=0, vtype= GRB.BINARY)      


# Arrival time of truck v at location i.
T={}
for v in V:
    for i in N:
        T[v,i]= model.addVar(lb=readytime[i], ub= duetime[i], vtype =GRB.CONTINUOUS)


def solve(case, R):
    e, l = windows(case)


model.update()
#names used in the time-window constraints
t={(i,v):T[v,i] for i in N for v in V}
e,l,s = readytime, duetime, servicetime


print('vehicle_cost')
#Objective function

model.setParam('NumObj', 2)
model.setObjectiveN(quicksum(c[i,j]*x[i,j,v] for i in N for j in N if i!=j for v in V),0,1)
model.setObjectiveN(quicksum(vehicle_costs[v]*y[v] for v in V),1,1)
model.ModelSense = GRB.MINIMIZE
model.update()

#Section0 Constraints
#Each pickup location is visited exactly once
#This constraint ensures that every pickup location is visited by exactly one vehicle.
con1={}
for i in N_star:
    con1[i]=model.addConstr(quicksum(z[i,v] for v in V)==1,name=f"visit_once_{i}")
    
  
#con2 Linking visits and outgoing arcs
#con2 If vehicle v visits node i, it must leave that node exactly once.  
con2 = {}
for i in N_star:
    for v in V:
        con2[i, v] = model.addConstr(
            quicksum(x[i, j, v] for j in N if j != i) == z[i, v],name=f"out_arc_{i}_{v}")

##con3 Linking visits and incoming arcs
##con3 If vehicle v visits node i, it must enter that node exactly once.
con11={}
for i in N_star:
    for v in V:
        con11[i, v] = model.addConstr(quicksum(x[j, i, v] for j in N if j != i) == z[i, v],name=f"in_arc_{i}_{v}")

print('customers:', N_star)
print('visit constraints:', len(con1))
# con4 Vehicles leave the depot
# con4 Every used vehicle must leave the depot exactly once. Unused vehicles do not leave the depot.
con4 = {}
for v in V:
    con4[v] = model.addConstr(quicksum(x[0, j, v] for j in N_star) == y[v],name=f"leave_depot_{v}")


# Vehicles leave the depot
# Every used vehicle must leave the depot exactly once. Unused vehicles do not leave the depot.
con5= {}
for v in V:
    con5[v] = model.addConstr(quicksum(x[i, 0, v] for i in N_star) == y[v],name=f"return_depot_{v}")

import math

c = {}
for i in N:
    for j in N:
        if i != j:
            c[i, j] = math.hypot(xcoord[i] - xcoord[j], ycoord[i] - ycoord[j])

#Deterministic vehicle range
#The total distance travelled by each vehicle, including the journey from and back to the depot, cannot exceed the deterministic vehicle range.
R= data_range['Values'].iloc[0]
con6 = {}
for v in V:
    con6[v] = model.addConstr(quicksum(c[i, j] * x[i, j, v] for i in N for j in N if j != i) <= R,name=f"veh_range_{v}")


#Earliest service start time
#If vehicle v visits node i, its service cannot start before the earliest permitted time. If the vehicle does not
#visit the node, the constraint is relaxed.
con7={}
for i in N:
    for v in V:
        con7[i,v]=model.addConstr(t[i,v]>= e[i]-M*(1-z[i,v]))


#Latest service start time
# If vehicle v visits node i, its service must start before the latest permitted time. If the vehicle does not
# visit the node, the costraint is relaxed.
con8={}
for i in N_star:
    for v in V:
        con8[i,v]=model.addConstr(t[i,v]<=l[i]+ M*(1-z[i,v]))

#Time propagation between consecutive nodes
# If vehicle v travels directly from node i to node j, its service at node j cannot start before it has completed
# the service at node i and travelled to node j. The constraint is relaxed if the vehicle does not travel along
# that arc.
con9={}
for i in N:
    for j in N_star:
        if i !=j:
            for v in V:
                con9[i,j,v]=model.addConstr(t[j,v]>=t[i,v]+s[i] +c[i,j]- M*(1-x[i,j,v]))
                
# Departure from the depot
# Every vehicle departs from the depot at or after its opening time.
con10={}
for v in V:
    con10[v]=model.addConstr(t[0,v] >= e[0])
    
# Return to the depot
# If vehicle v returns to the depot from node i, it must arrive before the depot closes. The constraint is
# relaxed if the vehicle does not travel along that arc.
con11={}
for i in N_star:
    for v in V:
        con11[i,v]=model.addConstr((t[i,v]+s[i]+c[i,0])<= l[0]+M*(1-x[i,0,v]))
      
##---Solve---

model.setParam('OutputFlag', True)#silencing gurobi output or not
#model.Params.timeLimit =1800
model.setParam('MIPGap',0); #find the optimal solution
model.write("output.lp");   #print the model .lp format file

model.optimize()
#---Output---
if model.status== GRB.Status.OPTIMAL:#If optimal solution is found

    print('')
    print('---Solutions---')
    print('')
    print('Total distance:', sum(x[i,j,v].x*c[i,j] for i in N for j in N if i != j for v in V),2),'km'
    print('Total costs', sum(y[v].x*vehicle_costs[v]for v in V))
    print('Check Validity')

print('cost per vehicle:', vehicle_costs)
print('y values:', [y[v].x for v in V])
print('vehicles used:', sum(y[v].x > 0.5 for v in V))
print()

dist = sum(c[i,j]*x[i,j,v].x for i,j,v in arcs)
cost = sum(vehicle_costs[v]*y[v].x for v in V)
print('Total distance (km):', round(dist, 2))
print('Total vehicle cost:', round(cost, 2))

if model.Status == GRB.INFEASIBLE:
    print("Model is infeasible! Computing IIS...")
    model.computeIIS()
    model.write("infeasible_model.ilp")
    
    print("\n--- Conflicting Constraints ---")
    for c in model.getConstrs():
        if c.IISConstr:
            print(f"Constraint: {c.ConstrName}")
            
    print("\n--- Conflicting Variable Bounds ---")
    for v in model.getVars():
        if v.IISLB or v.IISUB:
            print(f"Variable: {v.VarName} (LB={v.LB}, UB={v.UB})")

