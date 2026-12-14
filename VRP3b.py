#Vehicle Routing Proble
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from gurobipy import *
import pandas as pd
from matplotlib import cm
import builtins
from statistics import NormalDist

#Model built up




#--- Data unpacking---

geo =np.loadtxt('geo_data.txt')
data_range=pd.read_csv('range_data.txt', sep=r'\s+', names=['Month', 'Values'])
print(geo)
print(data_range)
print(np.shape(data_range))
print(range(len(data_range['Month'])))


#---Data-----
geo = np.loadtxt('geo_data.txt')
loc_id =geo[:,0]        # id of all the locations
loc_id =list(loc_id)
xcoord=geo[:,1]        #x-coordinates of location       
ycoord=geo[:,2]        #y-coordinates of the location
readytime=geo[:,3]     #Delivery open time per location
duetime=geo[:,4]       #Delivery due time per location
servicetime=geo[:,5]   #Service time per location

assert(readytime<=duetime).all(),"ready time is later than due time; check the columns"
n_vehicles= 3       #Number of Vehicles
TIME_LIMIT = 300       # seconds per solve
PLOT_MONTH = 'January'
CASES = ['With time windows', 'Without time windows']

def windows(case):
    if case == CASES[0]:
        return geo[:, 3], geo[:, 4]
    return np.zeros(len(geo)), np.full(len(geo), 10000.0)

n_locations = len(geo)        # number of rows = number of locations

print("n_locations:", type(n_locations), getattr(n_locations, "shape", None), n_locations)
print("n_vehicles:", type(n_vehicles), getattr(n_vehicles, "shape", None), n_vehicles)

#Probability per scenario
P = 1/12

#----Define Sets---

N = range(len(geo))              # all locations, including the depot
N_star = [i for i in N if i != 0]     # customers
V= range(n_vehicles)  #Set of available Vehicles
T= range(len(data_range['Month']))   #Set of Months
S = T #Set of range scenarios

#model.update()


#---parameters---

#names used in the time-window constraints
e,l,s = readytime, duetime, servicetime

#Euclidean distance determination
A = [(i, j) for i in N for j in N]
x_c, y_c, s = geo[:, 1], geo[:, 2], geo[:, 5]
c = {(i, j): math.hypot(x_c[i] - x_c[j], y_c[i] - y_c[j]) for i, j in A}

#Range per month and mean range
R = data_range['Values']

#print("\n R: \n", R[0])
M = 10**6  #Large number for Big-M



def run_model(e, l, C_recharge):   
    model = Model('QML Assignment Q2')
    
     
    #---Decision Variables---

    #Binary variable indicating if truck travels between location i and j
    #If vehicle v travels from node i to node j, 0= otherwise
    arcs =[(i,j,v) for i in N for j in N for v in V]
    x = model.addVars(arcs, vtype=GRB.BINARY,name="x")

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
    t={}
    for i in N:
        for v in V:
            t[i,v]= model.addVar(lb=e[i], ub= l[i], vtype =GRB.CONTINUOUS)

    #Number of recharges of vehicle v in month t under scenario s
    eta = {}
    for v in V:
        for w in S:
            eta[v,w] = model.addVar(lb=0, vtype=GRB.INTEGER) 
    model.update()

    #---Objective function---

    model.setObjectiveN(quicksum(c[i,j]*x[i,j,v] for i in N for j in N if i!=j for v in V) 
                        + C_recharge * quicksum(P * quicksum(eta[v,w] for v in V) for w in S) ,0,1)
    
    model.ModelSense = GRB.MINIMIZE
    model.update()

    #---Constraints---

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
    con3={}
    for i in N_star:
        for v in V:
            con3[i, v] = model.addConstr(quicksum(x[j, i, v] for j in N if j != i) == z[i, v],name=f"in_arc_{i}_{v}")

    print('customers:', N_star)
    print('visit constraints:', len(con1))
    # con4 Vehicles leave the depot
    # con4 Every used vehicle must leave the depot exactly once. Unused vehicles do not leave the depot.
    con4 = {}
    for v in V:
        con4[v] = model.addConstr(quicksum(x[0, j, v] for j in N_star) == y[v],name=f"leave_depot_{v}")


    # Vehicles return to the depot
    # Every used vehicle must return to the depot exactly once. Unused vehicles do not return to the depot.
    con5= {}
    for v in V:
        con5[v] = model.addConstr(quicksum(x[i, 0, v] for i in N_star) == y[v],name=f"return_depot_{v}")


    #Randomly distributed vehicle range
    #The total distance travelled by each vehicle, including the journey from and back to the depot, cannot exceed the deterministic vehicle range.
    con6 = {}
    for v in V:
        for w in S:
            con6[v] = model.addConstr(quicksum(c[i, j] * x[i, j, v] for i in N for j in N if j != i) <= R[w]*(eta[v,w]+1) ,name=f"veh_range_{v}")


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

    model.setParam('OutputFlag', False) #silencing gurobi output or not
    model.Params.timeLimit =1800
    model.setParam('MIPGap',0); #find the optimal solution
    model.write("output.lp");   #print the model .lp format file

    print(t[1, 0].LB, t[1, 0].UB)
    
    model.optimize()

    #---Output---

    if model.status== GRB.Status.OPTIMAL:#If optimal solution is found

        print('')
        print('---Solutions---')
        print('')
        print('Total distance:', sum(x[i,j,v].x*c[i,j] for i in N for j in N if i != j for v in V),2,'km')
        #print('Total costs', sum(y[v].x*vehicle_costs[v]for v in V))
        #print("charges: ", sum(eta[v,m,w] for v in V for m in T for w in S))
        print('Check paths: x\n')

        if model.SolCount > 0:
            vals = model.getAttr('X', x)         
            X = np.zeros((len(N), len(N), len(V)))
            for (i, j, v), val in vals.items():
                X[i, j, v] = round(val)
        
        # for v in V:
        #     print(f"Vehicle {v}:")
        #     print(X[:, :, v].astype(int))

        routes = []
        for v in V:
            rows = [[xcoord[0], ycoord[0], 0, 0, 0, 0, 0]]          # start row, sorts first
            for i in N:
                for j in N:
                    if X[i,j,v] == 1:
                        time = 10000 if j == 0 else t[j, v].X        # return arc sorts last
                        rows.append([xcoord[j], ycoord[j], time, i, j, e[j], l[j]])
            routes.append(np.array(rows))
        #print(routes)

        charges = []
        
        for v in V:
            v_charge = []
            for w in S:
                v_charge.append(eta[v,w].X)
            charges.append(v_charge)
            
        #Ordered lists of distnce between points and remaining range
        distances = []
        #R_rem = []

        d_sum = 0
        for v in V:
            if y[v].X != 0:
                print(f"vehicle choice var is: {y[v].X}")
                routes[v] = routes[v][routes[v][:,2].argsort()]
                d = []

                for i in range(np.size(routes[v],axis=0)):
                    d.append(c[routes[v][i,3],routes[v][i,4]])
                d = np.array(d)
                distances.append(d)
                d_sum += np.sum(d)
                
                print(f"\nTotal distance for vehicle {v} is: {np.sum(d)}")
                for w in S:
                    print(f"In {data_range['Month'][w]}, range is: {data_range['Values'][w]}" +
                            f", nr of charges: {charges[v][w]}, expected: {max(math.ceil((np.sum(d) / data_range['Values'][w])-1),0)}")
                
                
                print(f"\nDistances for vehicle {v} are: {d}")
                print(f"Route for vehicle {v}: {routes[v][:,4]}")
                print(f"Time at node for vehicle {v}: {routes[v][:,2]}")
                # print(f"Opening time at node: {routes[v][:,5]}")
                # print(f"Closing time at node: {routes[v][:,6]}")
        
        print(f"Total charge cost is: {sum([sum(charges[i]) for i in range(len(charges))])*C_recharge}")
        print(f"Total distance check: {d_sum}")
        #print(f"Total remaining range: {2 * R - d_sum}, sum of remaining ranges: {R_rem[1][-1] + R_rem[2][-1]}")

    if model.Status == GRB.INFEASIBLE:
        print("Model is infeasible! Computing IIS...")
        model.computeIIS()
        model.write("infeasible_model.ilp")
        
        print("\n--- Conflicting Constraints ---")
        for cr in model.getConstrs():
            if cr.IISConstr:
                print(f"Constraint: {cr.ConstrName}")
                
        print("\n--- Conflicting Variable Bounds ---")
        for v in model.getVars():
            if v.IISLB or v.IISUB:
                print(f"Variable: {v.VarName} (LB={v.LB}, UB={v.UB})")
        routes=[np.array([[xcoord[0],ycoord[0],0,0,0,0,0]])]
                
    print('Solve time (s):', round(model.Runtime, 2))
    
    return routes, charges

e, l = windows(CASES[1])

C_recharge = [0, 5, 60, 140]

droutes = []
dcharges = []
for C in C_recharge:
    print(f"\n-----------------------\nwindowed for charge cost {C}")
    routes_win, charge_win = run_model(readytime, duetime, C)
    print(f"\n-----------------------\nunwindowed for charge cost {C}")
    routes_nowin, charge_nowin = run_model(e, l, C)

    droutes.append([routes_nowin, routes_win])
    dcharges.append([charge_nowin, charge_win])

#---Print charges---
nms = ['no windows', 'windows']


# print(f"len dcharges {len(dcharges)}")
# for i in range(len(dcharges)):
#     print(f"\nFor the charge penalty of: {C_recharge[i]}\n")
#     for j in range(len(nms)):
#         print(f"And the case with {nms[j]}:\n")
        
#         part_sum = []
        
#         for v in V:
#             print(f"For vehicle {v}:")
#             for w in S:
#                 print(f"In {data_range['Month'][w]}, the number of charges is {dcharges[i][j][v][w]}")
            
#             vsum = sum(dcharges[i][j][v])
#             part_sum.append(vsum)
#             print(f"\nThe charge sum is {vsum}, with a cost of {vsum * C_recharge[i]}\n")
        
#         total_sum = sum(part_sum)
#         print(f"\nThe total sum for this case is {total_sum} with a cost of {total_sum * C_recharge[i]}\n")
                
  




#---Plot vehicle routes---
for C in range(len(C_recharge)):
    for r in range(len(droutes[0])):
        plt.scatter(xcoord[1:],ycoord[1:],color='red')
        plt.scatter(xcoord[0],ycoord[0],color='black')

        for v in V:    
            plt.plot(droutes[C][r][v][:,0], droutes[C][r][v][:,1],linestyle="--")
            
        for k in N:
            plt.annotate(str(k),(xcoord[k]+1,ycoord[k]))
            
        plt.xlabel("x coordinate [m]")
        plt.ylabel("y coordinate [m]")
        plt.tight_layout()
        plt.savefig(f"Paths-Q3b-{str(C_recharge[C]).replace('.','')}-{r}",dpi=600)
        plt.show()

#---Plot delivery times---

plt.figure(figsize=(9, 5))

nodes = list(range(1, len(loc_id))) 
         
plt.barh(nodes, duetime[1:] - readytime[1:], left=readytime[1:], height=0.5,label='Node time windows')

colors=['black','red','green','yellow']
names=['Results without windows','Results with windows']
for c in range(len(C_recharge)):
    for v in V:
        plt.barh(droutes[c][1][v][:,4], 90, left=droutes[c][1][v][:,2], height=0.2, color=colors[c],alpha=0.5)
        
plt.barh(1, 0, left=100, height=0.2, color=colors[0],alpha=0.5,label=names[0])
plt.barh(1, 0, left=100, height=0.2, color=colors[1],alpha=0.5,label=names[1])

plt.yticks(nodes, [f'Node {i}' for i in nodes])
plt.ylim(len(loc_id) - 0.5, 0.5)            
plt.xlim(0, duetime[0])                      
plt.xlabel('Time (min)')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.legend()
plt.savefig("Time_window_results_full", dpi=600)
plt.show()


# #used vehicles
# print('y values:', [y[v].x for v in V])
# print('vehicles used:', sum(y[v].x > 0.5 for v in V))

# #Total vehicle distance
# dist = sum(c[i,j]*x[i,j,v].x for i,j,v in arcs)
# print('Total distance (km):', round(dist, 2))

# if model.Status == GRB.INFEASIBLE:
#     print("Model is infeasible! Computing IIS...")
#     model.computeIIS()
#     model.write("infeasible_model.ilp")
    
#     print("\n--- Conflicting Constraints ---")
#     for c in model.getConstrs():
#         if c.IISConstr:
#             print(f"Constraint: {c.ConstrName}")
            
#     print("\n--- Conflicting Variable Bounds ---")
#     for v in model.getVars():
#         if v.IISLB or v.IISUB:
#             print(f"Variable: {v.VarName} (LB={v.LB}, UB={v.UB})")


