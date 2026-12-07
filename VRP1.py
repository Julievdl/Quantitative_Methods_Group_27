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

#Model built up

model = Model('QML Assignment Q2')


#--- Data unpacking---

data_geo =np.loadtxt('geo_data.txt')
data_range=pd.read_csv('range_data.txt', sep=r'\s+', names=['Month', 'Values'])
print(data_geo)
print(data_range)
#---Parameters-----

loc_id =data_geo[:,090]        # id of all the locations
loc_id =list(loc_id)
xcoord=data_geo[:,1]        #x-coordinates of location       
ycoord=data_geo[:,2]        #y-coordinates of the location
demand=data_geo[:,3]        #demand per location
readytime=data_geo[:,4]     #Delivery open time per location
duetime=data_geo[:,5]       #Delivery due time per location
servicetime=data_geo[:,3]   #Service time per location

M = 10**6               #Large number for big M
n_vehicles_A=10         #Number of Vehicles
capacity_A=100          #Capacity of vehicle_A
cost_A=100              #Cost of vehicle A
n_vehicles_B= 15        #Number of vehicles
capacity_B=100          #Capacity of a vehicle
cost_B=100                  #Cost of Vehicle_B

n_locations = len(data_geo)        # number of rows = number of locations
n_vehicles= n_vehicles_A+ n_vehicles_B

demand_array=np.zeros(n_locations)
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

N=[]    #Set of locations, including the depot
N_star=[i for i in N if i !=0]  #Set of pickup locations, N*=N\{0}
S=[]    #Set of Delivery locations
D=[]    #Set of Depots
V=[]   #Set of Vehicles
T=[]   #Set of Months

#---Create Sets

N= range(len(loc_id))

for i in N:
    if demand[i]>0:
        S.append(i)
    else:
        D.append(i)
        
V = range(n_vehicles)

print(N)
#Create distance matrix from coordinates.
d= np.zeros((len(N),len(N)))
for i in N:
        for j in N:
            d[i,j]=np.sqrt(np.abs(xcoord[i]-xcoord[j])**2 + np.abs(ycoord[i]-ycoord[j])**2)
            


#---Variables---

#Binary variable indicating if truck travels between location i and j
#If vehicle v travels from node i to node j, 0= otherwise
arcs =[(i,j,v) for i in nodes for j in nodes for v in vehicles if i!]
x = model.addVars(arcs, vtype=GRB.BINARY,name="x")
#x= {}
#for i in N:
   # for j in N:
     #   for v in V:
      #      x[i,j,v] = model.addVar(lb= 0, vtype=GRB.BINARY)

# Binary route in route for vehicle v
#if  vehicle v visits node i, 0=otherwise

z={}
for i in N:
    for v in V:
        z[i,v]= model.addVar(lb=0, vtype=GRB.BINARY)

# Arrival time of truck v at location i.

T={}
for v in V:
    for i in N:
        T[v,i]= model.addVar(lb=readytime[i], ub= duetime[i], vtype =GRB.CONTINUOUS)

#Load of truck (v) at location i.

c = {}
for v in V:
    for i in N:
        c[v,i] = model.addVar(lb= 0, ub= capacity[v], vtype =GRB.CONTINUOUS)

#Vehicle is used

y ={}
for v in V:
    y[v] = model.addVar(lb=0, vtype= GRB.BINARY)

model.update()

print('vehicle_cost')
#Objective function

model.setParam('NumObj', 2)
model.setObjectiveN(quicksum(d[i,j]*x[i,j,v] for i in N for j in N for v in V),0,1)
model.setObjectiveN(quicksum(vehicle_costs[v]*y[v] for v in V),1,1)
model.ModelSense = GRB.MINIMIZE
model.update()

#Section0 Constraints

#Constraint : Arrival time of nextlocation

con3 ={}
for v in V:
    for i in N:
        for j in S:
            con3[v,i,j]= model.addConstr(T[v,j]>= T[v,i]+ d[i,j] + servicetime[i]-M*(1-x[i,j,v]))

#Constraint: Every vehicle starts at a depot
con4 ={}
for i in D:
    for v in V:
        con4[i,v] = model.addConstr(quicksum(x[i,j,v] for j in N)==y[v])

#Constraint: Every vehicle ends at a depot
con5 ={}
for j in D:
    for v in V:
        con5[j,v] = model.addConstr(quicksum(x[i,j,v]for i in N)== y[v])

#Constraint; Vehicke can not travel to its current position
con6 ={}
for i in N:
    for v in V:
        con6[i,v]= model.addConstr(x[i,i,v]==0)

# Flow conservation.
con7 ={}
for j in S:
    for v in V:
        con7[i,j] = model.addConstr(quicksum(x[i,j,v]for i in N)==quicksum(x[j,i,v]for i in N))

#assign a range limit to each vehicle (adjust based on how)
vehicle_range=np.full(n_vehicles,data_range['Values'].iloc[0])
#RANGE of the vehicle.
con8 ={}
for v in V:
    con8[v]=model.addConstr(quicksum(c[v,i]*z[i,v] for i in S)<=range[v])

#Demand constraint
con9 ={}
for i in S: 
    con9[i]=model.addConstr(quicksum(c[v,i]*z[i,v ]for v in V)==demand[i])

#Flow conservation
con10={}
for i in S:
    for v in V:
        con10[i,v]=model.addConstr(quicksum(x[i,j,v] for j in N)== z[i,v])
        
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
    print('Total distance:', sum(x[i,j,v].x*d[i,j] for i in N for j in N for v in V),2),'km'
    print('Total costs', sum(u[v].x*vehicle_costs[v]for v in V))
    print('Check Validity')

print()







