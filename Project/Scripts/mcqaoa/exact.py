"""Gurobi solves behind the penalty thresholds (proposal Section 2.9), for instances too large to enumerate.

All models minimize or maximize the instance cost C(x) over binary x, optionally with |x| = m, and the penalty
range needs max_x C_rho(x), which uses an integer s = |x| so the penalty is one quadratic term. Products of binaries
and the convex term maximized are nonconvex; Gurobi handles both exactly. Every solve reports its status, best
value, best bound and gap, so a time limit never passes silently.

gurobipy is imported on first use, so the rest of the package works without it.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcqaoa.instances import QKPInstance


@dataclass(frozen=True)
class Solve:
    value: float      # best objective found
    bound: float      # best proven bound (a lower bound when minimizing)
    optimal: bool
    gap: float
    runtime: float
    solution: tuple[int, ...]  # occupied junctions of the best solution


def gurobi_available() -> bool:
    """True when gurobipy imports and a license accepts a tiny model."""
    try:
        import gurobipy as gp

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as m:
                m.addVar(vtype="B")
                m.optimize()
        return True
    except Exception:  # noqa: BLE001  (any import or license failure means "not available")
        return False


def _model(instance: QKPInstance, cardinality: int | None, maximize: bool, rho: float | None,
           time_limit: float, threads: int, mip_gap: float):
    import gurobipy as gp

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    m = gp.Model(env=env)
    m.Params.TimeLimit = time_limit
    m.Params.Threads = threads
    m.Params.MIPGap = mip_gap
    x = [m.addVar(vtype="B", name=f"x{i}") for i in range(instance.n)]
    obj = gp.QuadExpr(instance.constant)
    obj.add(gp.LinExpr(instance.linear.tolist(), x))
    for (a, b), w in zip(instance.edges.tolist(), instance.weights.tolist()):
        obj.add(x[a] * x[b], w)
    if cardinality is not None:
        m.addConstr(gp.quicksum(x) == cardinality)
    if rho is not None:
        s = m.addVar(lb=0, ub=instance.n, vtype="I", name="s")
        m.addConstr(s == gp.quicksum(x))
        obj.add((s - instance.k) * (s - instance.k), rho)
    m.setObjective(obj, gp.GRB.MAXIMIZE if maximize else gp.GRB.MINIMIZE)
    return env, m, x


def solve(instance: QKPInstance, cardinality: int | None = None, maximize: bool = False, rho: float | None = None,
          time_limit: float = 300.0, threads: int = 8, mip_gap: float = 1e-7) -> Solve:
    """Optimize C (or C_rho when rho is given) over {0,1}^n, with |x| = cardinality when given."""
    import gurobipy as gp

    env, m, x = _model(instance, cardinality, maximize, rho, time_limit, threads, mip_gap)
    try:
        m.optimize()
        if m.SolCount == 0:
            raise RuntimeError(f"{instance.name}: Gurobi found no solution (status {m.Status})")
        sol = tuple(i for i, v in enumerate(x) if v.X > 0.5)
        return Solve(value=float(m.ObjVal), bound=float(m.ObjBound), optimal=m.Status == gp.GRB.OPTIMAL,
                     gap=float(m.MIPGap) if m.IsMIP else 0.0, runtime=float(m.Runtime), solution=sol)
    finally:
        m.dispose()
        env.dispose()
