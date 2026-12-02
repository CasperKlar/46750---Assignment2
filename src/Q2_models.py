"""Question 2: uniform-price Stackelberg model DP, reusable in Question 3.

Requires gurobipy (Gurobi). Uses the existing src.data_loader CommunityData.

The follower LP is replaced by its KKT conditions. Gurobi indicator
constraints enforce complementary slackness exactly, avoiding guessed
big-M constants. The leader chooses the best follower optimum (optimistic DP).

Model variants:
    'DP0'   : price only, no budget-balance or individual-rationality rule
    'DPBB'  : price plus daily budget balance
    'DPBBIR': budget balance and (soft or hard) individual rationality

All times are one-hour slots, so kWh and kW have the same numerical value.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import gurobipy as gp
from gurobipy import GRB
from src.config import END_OF_DAY_CHARGE


@dataclass
class PricingResult:
    status: int
    objective_DKK: float
    grid_cost_DKK: float
    prices_DKK_per_kWh: np.ndarray
    import_kWh: np.ndarray
    export_kWh: np.ndarray
    exceedance_kWh: np.ndarray
    net_by_member_kWh: dict[str, np.ndarray]
    payments_DKK: dict[str, float]
    member_costs_DKK: dict[str, float]
    ir_slacks_DKK: dict[str, float]


def build_pricing_problem(
    community,
    variant: str = 'DP0',
    benchmark_R: Mapping[str, float] | None = None,
    benchmark_I: Mapping[str, float] | None = None,
    ir_soft: bool = False,
    ir_penalty_DKK: float = 1e4,
    ir_tolerance_DKK: float = 1e-5,
    price_lower: np.ndarray | None = None,
    price_upper: np.ndarray | None = None,
    end_E_bat_rule: str = 'final',
):
    """Build a Gurobi MILP for the deterministic Q2 pricing problem.

    Parameters
    ----------
    community : CommunityData
        `load_community('base', day='d1')` or a Q3 scenario copy.
    variant : {'DP0', 'DPBB', 'DPBBIR'}
        Adds budget balance and optionally individual rationality.
    benchmark_R / benchmark_I : dict[str, float]
        Each member's *full* cost in benchmark R and I, required for DPBBIR.
    ir_soft : bool
        If True, permit penalized IR violations. Otherwise enforce hard IR.
    end_E_bat_rule : {'final', 'initial', 'none'}
        'final' requires final SOC >= battery_final_soc_kWh,
        or END_OF_DAY_CHARGE if the value is None.
        'initial' requires final SOC >= initial SOC.
        'none' leaves final SOC subject only to physical bounds.

    Returns
    -------
    (model, variables)
        Build once, call model.optimize(), then extract_pricing_result(...).
    """
    if variant not in {'DP0', 'DPBB', 'DPBBIR'}:
        raise ValueError('variant must be DP0, DPBB or DPBBIR')
    if end_E_bat_rule not in {'final', 'initial', 'none'}:
        raise ValueError(
            "end_E_bat_rule must be 'final', 'initial' or 'none'"
        )
    if variant == 'DPBBIR' and (benchmark_R is None or benchmark_I is None):
        raise ValueError('DPBBIR requires per-member benchmark_R and benchmark_I costs')

    members = community.members
    T = len(community.energy_price)
    hours = range(T)
    IDs = [m.consumer_id for m in members]
    contract = community.contract

    spot = np.asarray(community.energy_price, dtype=float)
    beta = float(contract.tariff_discount_ratio)
    alpha = float(contract.penalty_DKK_per_kWh)
    cap = np.asarray(contract.capacity_limit_kW, dtype=float)
    p_imp = spot + (1 - beta) * community.import_tariff
    p_exp = spot - (1 - beta) * community.export_tariff
    low = p_exp if price_lower is None else np.asarray(price_lower, dtype=float)
    high = p_imp + alpha if price_upper is None else np.asarray(price_upper, dtype=float)
    if len(low) != T or len(high) != T or np.any(low > high):
        raise ValueError('Invalid price bounds')

    model = gp.Model(f'Pricing_{variant}_{community.day}')

    x = model.addVars(hours, lb={t: float(low[t]) for t in hours},
                      ub={t: float(high[t]) for t in hours}, name='x')
    P_imp = model.addVars(hours, lb=0, name='P_imp')
    P_exp = model.addVars(hours, lb=0, name='P_exp')
    P_exc = model.addVars(hours, lb=0, name='P_exc')

    # Each complementary pair (slack >= 0, multiplier >= 0) is enforced by
    # binary z: z=1 => slack=0; z=0 => multiplier=0.
    pair_counter = [0]
    def perp(slack, multiplier, prefix):
        pair_counter[0] += 1
        z = model.addVar(vtype=GRB.BINARY, name=f'{prefix}_z{pair_counter[0]}')
        model.addGenConstrIndicator(z, 1, slack == 0, name=f'{prefix}_slack')
        model.addGenConstrIndicator(z, 0, multiplier == 0, name=f'{prefix}_dual')

    net = {}
    D = {}
    Pi = {}
    follower_variables = {}
    physical_cost_terms = []

    for m in members:
        i = m.consumer_id
        l_ref = np.asarray(m.reference_load, dtype=float)
        l_lower = np.asarray(m.load_lower_kWh, dtype=float)
        l_upper = np.asarray(m.load_upper_kWh, dtype=float)
        pv_avail = np.asarray(m.pv_available, dtype=float)
        c_L = float(m.linear_disutility)
        c_PV = float(m.pv_marginal_cost)
        has_pv = bool(m.has_pv)
        has_battery = bool(m.has_battery)

        l = model.addVars(hours, lb=0, name=f'{i}_l')
        d_pos = model.addVars(hours, lb=0, name=f'{i}_dplus')
        d_neg = model.addVars(hours, lb=0, name=f'{i}_dminus')
        q = model.addVars(hours, lb=-GRB.INFINITY, name=f'{i}_q')
        g = model.addVars(hours, lb=0, name=f'{i}_pv') if has_pv else None
        net[i] = q

        # Dual variables of the two deviation constraints and load bounds.
        xi_pos = model.addVars(hours, lb=0, name=f'{i}_xiPlus')
        xi_neg = model.addVars(hours, lb=0, name=f'{i}_xiMinus')
        mu_L_min = model.addVars(hours, lb=0, name=f'{i}_muLoadMin')
        mu_L_max = model.addVars(hours, lb=0, name=f'{i}_muLoadMax')
        mu_E_min = model.addVar(lb=0, name=f'{i}_muEnergyMin')
        mu_PV_min = model.addVars(hours, lb=0, name=f'{i}_muPvMin') if has_pv else None
        mu_PV_max = model.addVars(hours, lb=0, name=f'{i}_muPvMax') if has_pv else None

        if has_battery:
            s_ch = model.addVars(hours, lb=0, name=f'{i}_s_ch')
            s_dis = model.addVars(hours, lb=0, name=f'{i}_s_dis')
            E_bat = model.addVars(hours, lb=0, name=f'{i}_E_bat')
            rho = model.addVars(hours, lb=-GRB.INFINITY, name=f'{i}_rho')
            mu_bat_min = model.addVars(hours, lb=0, name=f'{i}_muSocMin')
            mu_bat_max = model.addVars(hours, lb=0, name=f'{i}_muSocMax')
            mu_ch_min = model.addVars(hours, lb=0, name=f'{i}_muChargeMin')
            mu_ch_max = model.addVars(hours, lb=0, name=f'{i}_muChargeMax')
            mu_dis_min = model.addVars(hours, lb=0, name=f'{i}_muDischargeMin')
            mu_dis_max = model.addVars(hours, lb=0, name=f'{i}_muDischargeMax')
            S = float(m.battery_capacity_kWh)
            P_ch = float(m.battery_max_charge_kW)
            P_dis = float(m.battery_max_discharge_kW)
            eta_ch = float(m.battery_charging_efficiency)
            eta_dis = float(m.battery_discharging_efficiency)
            initial = float(m.battery_initial_soc_kWh)
            final_soc = float(
                m.battery_final_soc_kWh
                if m.battery_final_soc_kWh is not None
                else END_OF_DAY_CHARGE
                )
        else:
            s_ch = s_dis = E_bat = rho = None
            mu_bat_min = mu_bat_max = mu_ch_min = mu_ch_max = mu_dis_min = mu_dis_max = None
            S = P_ch = P_dis = initial = 0.0
            final_soc = 0.0
            initial = 0.0
            final_soc = 0.0

        def soc_lower_bound(t):
            if t != T - 1:
                return 0.0
            if end_E_bat_rule == 'final':
                return final_soc
            if end_E_bat_rule == 'initial':
                return initial
            return 0.0

        for t in hours:
            # Primal feasibility and complementarity.
            a = d_pos[t] - l[t] + float(l_ref[t])
            b = d_neg[t] + l[t] - float(l_ref[t])
            model.addConstr(a >= 0, name=f'{i}_devPlus[{t}]')
            model.addConstr(b >= 0, name=f'{i}_devMinus[{t}]')
            perp(a, xi_pos[t], f'{i}_devPlus[{t}]')  # Only one can be positive using perp() below.
            perp(b, xi_neg[t], f'{i}_devMinus[{t}]')
            model.addConstr(l[t] >= float(l_lower[t]))
            model.addConstr(l[t] <= float(l_upper[t]))
            perp(l[t] - float(l_lower[t]), mu_L_min[t], f'{i}_lmin[{t}]')
            perp(float(l_upper[t]) - l[t], mu_L_max[t], f'{i}_lmax[{t}]')
            perp(d_pos[t], c_L - xi_pos[t], f'{i}_dplus[{t}]')
            perp(d_neg[t], c_L - xi_neg[t], f'{i}_dminus[{t}]')
            model.addConstr(xi_pos[t] <= c_L)
            model.addConstr(xi_neg[t] <= c_L)

            # Load stationarity, with lambda_{i,t} = x_t.
            model.addConstr(xi_pos[t] - xi_neg[t] - mu_L_min[t] + mu_L_max[t] - mu_E_min + x[t] == 0,  #xi_pos, xi_neg (deviation constraints), mu_L_min, mu_L_max (upper and lower load limits), mu_E_min (min daily energy), x[t] member energy balance (see Table 4 in LateX)
                            name=f'{i}_station_l[{t}]')
            pv_term = g[t] if has_pv else 0
            ch_term = s_ch[t] if has_battery else 0
            dis_term = s_dis[t] if has_battery else 0
            model.addConstr(q[t] - l[t] + pv_term - ch_term + dis_term == 0,
                            name=f'{i}_balance[{t}]')

            if has_pv:
                model.addConstr(g[t] <= float(pv_avail[t]))
                perp(g[t], mu_PV_min[t], f'{i}_pvmin[{t}]')
                perp(float(pv_avail[t]) - g[t], mu_PV_max[t], f'{i}_pvmax[{t}]')
                model.addConstr(c_PV == mu_PV_min[t] - mu_PV_max[t] + x[t],
                                name=f'{i}_station_pv[{t}]')

            if has_battery:
                prev_E_bat = initial if t == 0 else E_bat[t - 1]
                model.addConstr(E_bat[t] - prev_E_bat - eta_ch * s_ch[t]
                                + s_dis[t] / eta_dis == 0, name=f'{i}_soc_balance[{t}]')
                
                min_E_bat = soc_lower_bound(t)
                
                model.addConstr(E_bat[t] >= min_E_bat)
                model.addConstr(E_bat[t] <= S)
                model.addConstr(s_ch[t] <= P_ch)
                model.addConstr(s_dis[t] <= P_dis)
                perp(E_bat[t] - min_E_bat, mu_bat_min[t], f'{i}_socmin[{t}]')
                perp(S - E_bat[t], mu_bat_max[t], f'{i}_socmax[{t}]')
                perp(s_ch[t], mu_ch_min[t], f'{i}_chmin[{t}]')
                perp(P_ch - s_ch[t], mu_ch_max[t], f'{i}_chmax[{t}]')
                perp(s_dis[t], mu_dis_min[t], f'{i}_dismin[{t}]')
                perp(P_dis - s_dis[t], mu_dis_max[t], f'{i}_dismax[{t}]')
                model.addConstr(-mu_ch_min[t] + mu_ch_max[t] + x[t] - eta_ch * rho[t] == 0,
                                name=f'{i}_station_charge[{t}]')
                model.addConstr(-mu_dis_min[t] + mu_dis_max[t] - x[t] + rho[t] / eta_dis == 0,

                                name=f'{i}_station_discharge[{t}]')
                next_rho = rho[t + 1] if t + 1 < T else 0
                model.addConstr(rho[t] - next_rho - mu_bat_min[t] + mu_bat_max[t] == 0,
                                name=f'{i}_station_soc[{t}]')

        E_min = float(m.min_daily_energy_kWh)
        total_load = gp.quicksum(l[t] for t in hours)
        model.addConstr(total_load >= E_min, name=f'{i}_daily_energy')
        perp(total_load - E_min, mu_E_min, f'{i}_dailyEnergy')

        # Strong-duality RHS D_i; avoids bilinear posted-price x net-energy.
        dual = gp.LinExpr(E_min * mu_E_min)
        for t in hours:
            dual += (-float(l_ref[t]) * xi_pos[t] + float(l_ref[t]) * xi_neg[t]
                     + float(l_lower[t]) * mu_L_min[t] - float(l_upper[t]) * mu_L_max[t])
            if has_pv:
                dual += -float(pv_avail[t]) * mu_PV_max[t]
            if has_battery:
                min_E_bat = soc_lower_bound(t)

                dual += (
                    min_E_bat * mu_bat_min[t]
                    - S * mu_bat_max[t]
                    - P_ch * mu_ch_max[t]
                    - P_dis * mu_dis_max[t]
                )
        if has_battery:
            dual -= initial * rho[0]
        D[i] = dual

        internal_cost = gp.quicksum(c_L * (d_pos[t] + d_neg[t])
                                    + (c_PV * g[t] if has_pv else 0)
                                    for t in hours)
        physical_cost_terms.append(internal_cost)
        Pi[i] = dual - internal_cost
        follower_variables[i] = dict(load=l, dplus=d_pos, dminus=d_neg, pv=g,
                                     s_ch=s_ch, s_dis=s_dis, E_bat=E_bat, net=q)

    # Upper-level community meter and DSO contract.
    for t in hours:
        model.addConstr(gp.quicksum(net[i][t] for i in IDs) == P_imp[t] - P_exp[t],
                        name=f'community_balance[{t}]')
        model.addConstr(P_exc[t] >= P_imp[t] - float(cap[t]),
                        name=f'cap_exceedance[{t}]')
        if contract.export_capacity_limit_kW is not None:
            model.addConstr(P_exp[t] <= float(contract.export_capacity_limit_kW))

    grid_cost = gp.quicksum(float(p_imp[t]) * P_imp[t]
                            - float(p_exp[t]) * P_exp[t]
                            + alpha * P_exc[t] for t in hours)
    ir_slack = {}

    if variant in {'DPBB', 'DPBBIR'}: # Extra scenarios in Question 2
        model.addConstr(gp.quicksum(Pi[i] for i in IDs) == grid_cost,
                        name='daily_budget_balance')
    if variant == 'DPBBIR':
        for i in IDs:
            limit = min(float(benchmark_R[i]), float(benchmark_I[i]))
            if ir_soft:
                ir_slack[i] = model.addVar(lb=0, name=f'{i}_ir_slack')
                model.addConstr(D[i] <= limit + ir_tolerance_DKK + ir_slack[i],
                                name=f'{i}_IR')
            else:
                model.addConstr(D[i] <= limit + ir_tolerance_DKK, name=f'{i}_IR')

    #objective = grid_cost + gp.quicksum(physical_cost_terms)
    #if ir_soft and variant == 'DPBBIR':
    #    objective += ir_penalty_DKK * gp.quicksum(ir_slack.values())
    #model.setObjective(objective, GRB.MINIMIZE)
    
    community_cost = grid_cost + gp.quicksum(physical_cost_terms)

    model.setObjective(community_cost, GRB.MINIMIZE)


    variables = dict(x=x, P_imp=P_imp, P_exp=P_exp, P_exc=P_exc, net=net,
                     dual_cost=D, payment=Pi, grid_cost=grid_cost, 
                     community_cost=community_cost, physical_cost_terms=physical_cost_terms,
                     ir_slack=ir_slack, follower=follower_variables, ids=IDs,
                     hours=hours)
    return model, variables


def extract_pricing_result(model, v):
    """Extract numeric results after optimize() has found a feasible solution."""
    if model.SolCount == 0:
        raise RuntimeError(f'No solution found. Gurobi status: {model.Status}')
    return PricingResult(
        status=model.Status,
        objective_DKK=v["community_cost"].getValue(),
        grid_cost_DKK=v['grid_cost'].getValue(),
        prices_DKK_per_kWh=np.array([v['x'][t].X for t in v['hours']]),
        import_kWh=np.array([v['P_imp'][t].X for t in v['hours']]),
        export_kWh=np.array([v['P_exp'][t].X for t in v['hours']]),
        exceedance_kWh=np.array([v['P_exc'][t].X for t in v['hours']]),
        net_by_member_kWh={i: np.array([v['net'][i][t].X for t in v['hours']])
                           for i in v['ids']},
        payments_DKK={i: v['payment'][i].getValue() for i in v['ids']},
        member_costs_DKK={i: v['dual_cost'][i].getValue() for i in v['ids']},
        ir_slacks_DKK={i: v['ir_slack'][i].X for i in v['ir_slack']},
    )


if __name__ == '__main__':
    from src.data_loader import load_community

    community = load_community('base', day='d1')
    model, vars_ = build_pricing_problem(community, variant='DP0')
    model.Params.TimeLimit = 300  # optional, seconds
    model.Params.MIPGap = 0.01
    model.optimize()
    if model.SolCount:
        result = extract_pricing_result(model, vars_)
        print('Community cost [DKK]:', round(result.objective_DKK, 2))
        print('Internal prices [DKK/kWh]:', np.round(result.prices_DKK_per_kWh, 3))
        print('Grid cost [DKK]:', round(result.grid_cost_DKK, 2))

"""
def solve_lexicographic_ir(
    model,
    variables,
    ir_tolerance=1e-5,
    mip_gap=1e-5,
):

#    Solve the relaxed IR model lexicographically.

#    Stage 1:
#        Minimize total IR violation.

#    Stage 2:
#        Minimize community cost while preserving
#        the Stage 1 minimum IR violation.

    if not variables["ir_slack"]:
        raise ValueError("Model has no IR slack variables.")

    total_slack = gp.quicksum(
        variables["ir_slack"].values()
    )

    community_cost = variables["community_cost"]

    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 1e-5

    # ----- Stage 1: minimum IR violation -----
    model.setObjective(total_slack, GRB.MINIMIZE)
    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            "Stage 1 was not proven optimal. "
            f"Status: {model.Status}"
        )

    min_violation = float(total_slack.getValue())

    # ----- Stage 2: minimum community cost -----
    model.addConstr(
        total_slack <= min_violation + ir_tolerance,
        name="lexicographic_ir_limit"
    )

    model.setObjective(community_cost, GRB.MINIMIZE)
    model.optimize()

    if model.SolCount == 0:
        raise RuntimeError(
            "No feasible Stage 2 solution found."
        )

    return {
        "min_ir_violation_DKK": min_violation,
        "final_ir_violation_DKK": float(
            total_slack.getValue()
        ),
        "community_cost_DKK": float(
            community_cost.getValue()
        ),
        "stage2_status": model.Status,
        "stage2_gap": (
            model.MIPGap if model.IsMIP else 0.0
        ),
    }
"""
def solve_lexicographic_ir(
    model,
    variables,
    ir_tolerance=1e-4,
    mip_gap=1e-5,
    allow_provisional=True,
):
    """
    Solve the relaxed-IR problem in two stages.

    Stage 1:
        Minimize the sum of IR slack variables.

    Stage 2:
        Minimize physical community cost, subject to
        keeping total IR slack within ir_tolerance
        of the best feasible Stage 1 solution.

    If Stage 1 reaches its time limit, Stage 2 may
    proceed provisionally when allow_provisional=True.

    Returns solver statuses and certification flags.
    """

    if not variables["ir_slack"]:
        raise ValueError(
            "Lexicographic IR requires slack variables."
        )

    total_slack = gp.quicksum(
        variables["ir_slack"].values()
    )

    community_cost = variables["community_cost"]

    # --------------------------------------------
    # Stage 1: minimize total IR violation
    # --------------------------------------------
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 1e-5

    model.setObjective(total_slack, GRB.MINIMIZE)
    model.optimize()

    stage1_status = model.Status
    stage1_runtime = model.Runtime

    if model.SolCount == 0:
        raise RuntimeError(
            "Stage 1 found no feasible solution. "
            f"Gurobi status: {stage1_status}"
        )

    stage1_best_slack = float(
        total_slack.getValue()
    )

    stage1_best_bound = float(
        model.ObjBound
    )

    stage1_gap = float(
        model.MIPGap
    )

    stage1_certified = (
        stage1_status == GRB.OPTIMAL
    )

    if not stage1_certified and not allow_provisional:
        raise RuntimeError(
            "Stage 1 was not proven optimal. "
            f"Status: {stage1_status}"
        )

    print("\n--- Lexicographic Stage 1 ---")
    print(
        f"Best IR slack: "
        f"{stage1_best_slack:.6f} DKK"
    )
    print(
        f"Best lower bound: "
        f"{stage1_best_bound:.6f} DKK"
    )
    print(
        f"Stage 1 certified: {stage1_certified}"
    )

    # Preserve the best feasible Stage 1 solution
    # as a MIP start for Stage 2.
    stage1_start = {
        var.VarName: var.X
        for var in model.getVars()
    }

    # --------------------------------------------
    # Stage 2: minimize community cost
    # --------------------------------------------
    slack_limit = (
        stage1_best_slack + ir_tolerance
    )

    model.addConstr(
        total_slack <= slack_limit,
        name="lexicographic_ir_limit"
    )

    model.setObjective(
        community_cost,
        GRB.MINIMIZE
    )

    # Return to a relative MIP gap for Stage 2.
    model.Params.MIPGap = mip_gap
    model.Params.MIPGapAbs = 1e-5

    model.update()

    for var in model.getVars():
        if var.VarName in stage1_start:
            var.Start = stage1_start[var.VarName]

    print("\n--- Lexicographic Stage 2 ---")
    print(
        f"IR slack limit: "
        f"{slack_limit:.6f} DKK"
    )

    if stage1_certified:
        print("Stage 1 minimum was certified.")
    else:
        print(
            "PROVISIONAL: Stage 1 minimum "
            "was not certified."
        )

    model.optimize()

    stage2_status = model.Status
    stage2_runtime = model.Runtime

    if model.SolCount == 0:
        raise RuntimeError(
            "Stage 2 found no feasible solution. "
            f"Gurobi status: {stage2_status}"
        )

    final_slack = float(
        total_slack.getValue()
    )

    final_cost = float(
        community_cost.getValue()
    )

    stage2_certified = (
        stage2_status == GRB.OPTIMAL
    )

    print("\n--- Lexicographic Results ---")
    print(
        f"Stage 1 best IR slack: "
        f"{stage1_best_slack:.6f} DKK"
    )
    print(
        f"Stage 2 IR slack: "
        f"{final_slack:.6f} DKK"
    )
    print(
        f"Community cost: "
        f"{final_cost:.6f} DKK"
    )

    print(
        f"Stage 2 optimality gap: "
        f"{model.MIPGap:.4%}"
    )

    print(
        f"Fully certified lexicographic result: "
        f"{stage1_certified and stage2_certified}"
    )

    return {
        "min_ir_violation_DKK":
            stage1_best_slack,

        "stage1_best_slack_DKK":
            stage1_best_slack,

        "stage1_best_bound_DKK":
            stage1_best_bound,

        "stage1_status":
            stage1_status,

        "stage1_gap":
            stage1_gap,

        "stage1_runtime_s":
            stage1_runtime,

        "stage1_certified":
            stage1_certified,

        "ir_slack_limit_DKK":
            slack_limit,

        "final_ir_violation_DKK":
            final_slack,

        "community_cost_DKK":
            final_cost,

        "stage2_status":
            stage2_status,

        "stage2_gap":
            float(model.MIPGap),

        "stage2_runtime_s":
            stage2_runtime,

        "stage2_certified":
            stage2_certified,

        "fully_certified":
            stage1_certified and stage2_certified,

        "provisional":
            not stage1_certified,
    }


def diagnose_infeasibility(model, output_path):
    """
    Export a Gurobi IIS for an infeasible model.
    """
    if model.Status == GRB.INF_OR_UNBD:
        model.Params.DualReductions = 0
        model.optimize()

    if model.Status != GRB.INFEASIBLE:
        print(
            "IIS unavailable: model status is",
            model.Status
        )
        return

    model.computeIIS()
    model.write(str(output_path))

    print("IIS saved to:", output_path)

    print("\nConstraints belonging to the IIS:")
    for constr in model.getConstrs():
        if constr.IISConstr:
            print(" ", constr.ConstrName)

    print("\nIndicator constraints belonging to IIS:")
    for constr in model.getGenConstrs():
        if constr.IISGenConstr:
            print(" ", constr.GenConstrName)



def community_metrics(result, community, objective_C=None):
    import numpy as np

    imp = result.import_kWh
    exp = result.export_kWh

    cap = np.asarray(
        community.contract.capacity_limit_kW,
        dtype=float
    )

    exceedance = np.maximum(imp - cap, 0.0)

    metrics = {
        "community_cost_DKK": result.objective_DKK,
        "grid_cost_DKK": result.grid_cost_DKK,
        "total_import_kWh": float(np.sum(imp)),
        "total_export_kWh": float(np.sum(exp)),
        "peak_import_kW": float(np.max(imp)),
        "cap_exceedance_kWh": float(np.sum(exceedance)),
        "hours_above_cap": int(
            np.count_nonzero(exceedance > 1e-6)
        ),
        "budget_residual_DKK": (
            sum(result.payments_DKK.values())
            - result.grid_cost_DKK
        ),
        "total_ir_violation_DKK": sum(
            result.ir_slacks_DKK.values()
        ),
    }

    if objective_C is not None:
        metrics["efficiency_loss_DKK"] = (
            result.objective_DKK - objective_C
        )

    return metrics



def validate_payments(result, tolerance=1e-4):
    """Verify strong-duality payments against x_t * q_i,t."""
    errors = {}

    for i, quantities in result.net_by_member_kWh.items():
        direct = float(np.dot(
            result.prices_DKK_per_kWh, quantities
        ))

        dual = result.payments_DKK[i]
        errors[i] = abs(direct - dual)

    max_error = max(errors.values(), default=0.0)

    if max_error > tolerance:
        raise ValueError(
            f"Payment validation failed: {max_error:.6g} DKK"
        )

    return max_error


def individual_ir_metrics(result, benchmark_R, benchmark_I):
    """Calculate actual IR violations for every DP variant."""
    violations = {}
    benefits = {}

    for i, cost in result.member_costs_DKK.items():
        outside_option = min(
            benchmark_R[i],
            benchmark_I[i]
        )

        benefits[i] = outside_option - cost
        violations[i] = max(0.0, cost - outside_option)

    return {
        "benefits_by_member_DKK": benefits,
        "violations_by_member_DKK": violations,
        "total_ir_violation_DKK": sum(violations.values()),
        "number_violating_ir": sum(
            v > 1e-5 for v in violations.values()
        ),
    }

def plot_DP0_vs_C_prices(model_C, pricing_result, output_path):
    """
    Plot Model C dual prices against DP0 posted prices.

    model_C:
        Solved ModelC instance from Q1_models.py.

    pricing_result:
        PricingResult from a solved DP0 model.

    output_path:
        Path where the PNG figure should be saved.
    """

    # Model C dual prices, already extracted by ModelC.solve()
    lambda_C = model_C.duals["lambda"].to_numpy()

    # DP0 posted prices, already extracted from the solved model
    x_DP0 = pricing_result.prices_DKK_per_kWh

    if len(lambda_C) != len(x_DP0):
        raise ValueError(
            "Model C and DP0 have different time horizons."
        )

    hours = np.arange(len(x_DP0))

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(
        hours,
        lambda_C,
        where="mid",
        linewidth=2,
        label=r"Model C: dual price $\lambda_t$",
    )

    ax.step(
        hours,
        x_DP0,
        where="mid",
        linewidth=2,
        linestyle="--",
        label=r"Model DP0: posted price $x_t$",
    )

    ax.set_xlabel("Hour", fontsize=13)
    ax.set_ylabel("Price [DKK/kWh]", fontsize=13)
    ax.set_title(
        "Centralized dual prices vs. dynamic posted prices",
        fontsize=15,
    )

    ax.set_xticks(hours)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=12)

    fig.tight_layout()

    # Save the figure
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Optional numerical comparison
    difference = np.abs(lambda_C - x_DP0)

    print(f"\nPrice comparison saved to: {output_path}")
    print(
        f"Maximum price difference: "
        f"{np.max(difference):.6f} DKK/kWh"
    )
    print(
        f"Matching hours: "
        f"{np.sum(difference < 1e-5)} out of {len(hours)}"
    )

    return output_path
