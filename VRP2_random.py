# -*- coding: utf-8 -*-
# Vehicle Routing Problem with time windows and a random vehicle range
# @author: Freek
from statistics import NormalDist

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB, quicksum

# --- Data ---------------------------------------------------------------
data_geo = np.loadtxt('geo_data.txt')
data_range = pd.read_csv('range_data.txt', sep=r'\s+', names=['Month', 'Values'])
# drop a header line, if the file has one
data_range['Values'] = pd.to_numeric(data_range['Values'], errors='coerce')
data_range = data_range.dropna(subset=['Values'])

# columns: id, x, y, ready time, due time, service time. First row = depot.
COL_X, COL_Y, COL_READY, COL_DUE, COL_SERVICE = 1, 2, 3, 4, 5

xcoord = data_geo[:, COL_X]
ycoord = data_geo[:, COL_Y]
e = data_geo[:, COL_READY]      # earliest start of service
l = data_geo[:, COL_DUE]        # latest start of service
s = data_geo[:, COL_SERVICE]    # service time

# --- Parameters ---------------------------------------------------------
n_vehicles = 10                 # type A vehicles
cost_vehicle = 100

# Random range R ~ N(mu, sigma^2), estimated from the monthly data
mu = float(data_range['Values'].mean())
sigma = float(data_range['Values'].std(ddof=1))   # sample standard deviation
alphas = [0.50, 0.80, 0.90, 0.95, 0.99]           # confidence levels


def range_limit(alpha):
    """P(Dv >= R) <= 1 - alpha  <=>  Dv <= mu + sigma * Phi^-1(1 - alpha)"""
    return mu + sigma * NormalDist().inv_cdf(1 - alpha)

# --- Sets ---------------------------------------------------------------
N = range(len(data_geo))        # all locations, 0 = depot
N_star = range(1, len(data_geo))  # customers
V = range(n_vehicles)

d = {(i, j): float(np.hypot(xcoord[i] - xcoord[j], ycoord[i] - ycoord[j]))
     for i in N for j in N if i != j}

# --- Sanity checks (find impossible data before solving) ------------------
bad = [i for i in N if e[i] > l[i]]
if bad:
    raise ValueError(f"Ready time > due time at rows {bad[:10]}. "
                     "Check COL_READY and COL_DUE.")
for i in N_star:
    start = max(e[i], e[0] + d[0, i])
    if start > l[i]:
        raise ValueError(f"Location {i} cannot be reached before its due time.")
    if start + s[i] + d[i, 0] > l[0]:
        raise ValueError(f"No time to return to the depot after location {i}.")

# --- Model --------------------------------------------------------------
model = gp.Model('QML_Assignment_Q2')

x = model.addVars([(i, j, v) for (i, j) in d for v in V], vtype=GRB.BINARY, name="x")
z = model.addVars(N_star, V, vtype=GRB.BINARY, name="z")   # v visits i
y = model.addVars(V, vtype=GRB.BINARY, name="y")           # v is used
# start of service at i by v (depot: departure time)
t = model.addVars(N, V, lb=0.0, name="t")
for i in N:
    for v in V:
        t[i, v].LB = e[i]
        t[i, v].UB = l[i]

# Two objectives with equal priority: Gurobi minimises distance + cost
model.ModelSense = GRB.MINIMIZE
model.setObjectiveN(quicksum(d[i, j] * x[i, j, v] for (i, j) in d for v in V),
                    index=0, priority=1, name="distance")
model.setObjectiveN(quicksum(cost_vehicle * y[v] for v in V),
                    index=1, priority=1, name="vehicle_cost")

# --- Constraints ----------------------------------------------------------
# every customer visited exactly once
model.addConstrs((z.sum(i, '*') == 1 for i in N_star), name="visit_once")

# leave and enter a customer once if v visits it (flow conservation)
model.addConstrs((quicksum(x[i, j, v] for j in N if j != i) == z[i, v]
                  for i in N_star for v in V), name="out_arc")
model.addConstrs((quicksum(x[j, i, v] for j in N if j != i) == z[i, v]
                  for i in N_star for v in V), name="in_arc")

# a used vehicle leaves and returns to the depot once
model.addConstrs((quicksum(x[0, j, v] for j in N_star) == y[v] for v in V),
                 name="leave_depot")
model.addConstrs((quicksum(x[i, 0, v] for i in N_star) == y[v] for v in V),
                 name="return_depot")

# chance constraint on range, deterministic equivalent (replaces constraint 7)
range_con = model.addConstrs((quicksum(d[i, j] * x[i, j, v] for (i, j) in d) <= range_limit(alphas[0]) for v in V),
                 name="veh_range")

# time propagation (also prevents subtours); not for arcs INTO the depot
for (i, j) in d:
    if j == 0:
        continue
    M = max(0.0, l[i] + s[i] + d[i, j] - e[j])   # tight big-M
    for v in V:
        model.addConstr(t[j, v] >= t[i, v] + s[i] + d[i, j] - M * (1 - x[i, j, v]),
                        name=f"time_{i}_{j}_{v}")

# be back before the depot closes
for i in N_star:
    M = max(0.0, l[i] + s[i] + d[i, 0] - l[0])
    for v in V:
        model.addConstr(t[i, v] + s[i] + d[i, 0] <= l[0] + M * (1 - x[i, 0, v]),
                        name=f"back_{i}_{v}")

# symmetry breaking: identical vehicles are used in order
model.addConstrs((y[v] >= y[v + 1] for v in range(n_vehicles - 1)), name="symmetry")

# --- Solve for each confidence level -----------------------------------------
model.Params.OutputFlag = 0
model.Params.MIPGap = 0
model.Params.TimeLimit = 1800

print(f"mu = {mu:.3f}, sigma = {sigma:.3f}")
summary = []
for alpha in alphas:
    R_alpha = range_limit(alpha)
    for v in V:
        range_con[v].RHS = R_alpha
    model.reset()
    model.optimize()

    print(f"\n--- alpha = {alpha:.2f} (Dv <= {R_alpha:.2f} km) ---")
    if model.SolCount == 0:
        print("No solution found, Gurobi status", model.Status)
        continue
    if model.Status != GRB.OPTIMAL:
        print("Note: best solution found, not proven optimal")

    total, used = 0.0, 0
    for v in V:
        if y[v].X < 0.5:
            continue
        route, i = [0], 0
        while True:
            i = next(j for j in N if j != i and x[i, j, v].X > 0.5)
            route.append(i)
            if i == 0:
                break
        dist = sum(d[a, b] for a, b in zip(route, route[1:]))
        risk = NormalDist(mu, sigma).cdf(dist)     # P(R <= Dv)
        total += dist
        used += 1
        print(f"Vehicle {used}: {' -> '.join(map(str, route))}  "
              f"({dist:.2f} km, P(Dv >= R) = {risk:.3f})")
    summary.append((alpha, round(R_alpha, 2), used, round(total, 2),
                    used * cost_vehicle, round(total + used * cost_vehicle, 2)))

print()
print(pd.DataFrame(summary, columns=["alpha", "Limit", "Vehicles", "Distance",
                                     "Cost", "Objective"]).to_string(index=False))
