#!/usr/bin/env python3
"""
Standalone Symbolic & Numerical Verification Script for:
  'Ghost Instabilities, Lorentzian Krein Obstructions, Unstable de Sitter
   Saddles, and Perturbed Black Holes in Logarithmic Entropic Gravity'

Independently checks the symbolic identities and numerical values reported in
Theorems 1--5 and Appendices A--B, separating exact symbolic zero-checks from
high-precision numerical tolerance checks.

Run cleanly under: python3 -B -W error verify_entropic_gravity_audit.py
"""

from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np
import scipy.linalg as la
import sympy as sp

SYMBOLIC_PASSED = 0
NUMERIC_PASSED = 0


def verify_symbolic(cond: bool, msg: str) -> None:
    global SYMBOLIC_PASSED
    if not cond:
        raise AssertionError(f"[SYMBOLIC FAIL] {msg}")
    SYMBOLIC_PASSED += 1


def verify_numeric(cond: bool, msg: str) -> None:
    global NUMERIC_PASSED
    if not cond:
        raise AssertionError(f"[NUMERIC FAIL] {msg}")
    NUMERIC_PASSED += 1


def compute_desitter_constants() -> dict[str, float]:
    """Compute x_*, s_+/H_*, s_-/H_*, z_*, G_N H_*^2, and Lambda_G(x_*) to 50 digits."""
    mp.mp.dps = 50

    def F_mp(xv: mp.mpf) -> mp.mpf:
        L = -mp.log(1 - 12 * xv) - 4 * mp.log(1 - 3 * xv) - 6 * mp.log(1 - 2 * xv)
        xLp = 12 * xv / (1 - 12 * xv) + 12 * xv / (1 - 3 * xv) + 12 * xv / (1 - 2 * xv)
        return xLp - 2 * L

    x_star = mp.re(mp.findroot(F_mp, mp.mpf("0.06")))
    if abs(F_mp(x_star)) >= mp.mpf("1e-45"):
        raise AssertionError("de Sitter root failed 45-digit residual check")
    Lp = 12 / (1 - 12 * x_star) + 12 / (1 - 3 * x_star) + 12 / (1 - 2 * x_star)
    Lpp = 144 / (1 - 12 * x_star) ** 2 + 36 / (1 - 3 * x_star) ** 2 + 24 / (1 - 2 * x_star) ** 2
    Q_val = 36 / (1 - 12 * x_star) ** 2 + 12 / (1 - 3 * x_star) ** 2 + 12 / (1 - 2 * x_star) ** 2
    z_star = (Lp - x_star * Lpp) / (x_star * Q_val)
    y_plus = (-3 + mp.sqrt(9 - 4 * z_star)) / 2
    y_minus = (-3 - mp.sqrt(9 - 4 * z_star)) / 2
    lam_g_star = (
        1 / (1 - 12 * x_star) + 4 / (1 - 3 * x_star) + 6 / (1 - 2 * x_star) - 11
        + mp.log(1 - 12 * x_star) + 4 * mp.log(1 - 3 * x_star) + 6 * mp.log(1 - 2 * x_star)
    ) / 2
    return {
        "x_star": float(x_star),
        "z_star": float(z_star),
        "s_plus_over_H": float(y_plus),
        "s_minus_over_H": float(y_minus),
        "GN_Hstar_sq": float(48 * mp.pi * x_star),
        "beta_Lambda_eff": float(3 * x_star),
        "beta_Lambda_G": float(lam_g_star),
    }


def build_spherical_geometry() -> dict:
    """Exact symbolic geometry for ds^2 = -A(r)dt^2 + B(r)dr^2 + C(r)(dtheta^2 + sin^2(theta)dphi^2)."""
    t, th, ph = sp.symbols("t theta phi", real=True)
    r = sp.Symbol("r", positive=True)
    A = sp.Function("A")(r)
    B = sp.Function("B")(r)
    C = sp.Function("C")(r)
    coords = [t, r, th, ph]
    g = sp.diag(-A, B, C, C * sp.sin(th) ** 2)
    ginv = g.inv()
    sqrt_mg = sp.sqrt(A * B) * C  # divided by sin(theta)

    Gamma = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                s = sum(
                    ginv[a, d]
                    * (
                        sp.diff(g[d, b], coords[c])
                        + sp.diff(g[d, c], coords[b])
                        - sp.diff(g[b, c], coords[d])
                    )
                    for d in range(4)
                )
                if s != 0:
                    Gamma[a][b][c] = sp.simplify(sp.Rational(1, 2) * s)

    R_up = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    val = sp.diff(Gamma[a][d][b], coords[c]) - sp.diff(Gamma[a][c][b], coords[d])
                    val += sum(
                        Gamma[a][c][e] * Gamma[e][d][b] - Gamma[a][d][e] * Gamma[e][c][b]
                        for e in range(4)
                    )
                    if val != 0:
                        R_up[a][b][c][d] = sp.simplify(val)

    R_down = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    val = sum(g[a, e] * R_up[e][b][c][d] for e in range(4))
                    if val != 0:
                        R_down[a][b][c][d] = sp.simplify(val)

    Ric = sp.Matrix(4, 4, lambda b, d: sp.simplify(sum(R_up[a][b][a][d] for a in range(4))))
    R_sc = sp.simplify(sum(ginv[b, d] * Ric[b, d] for b in range(4) for d in range(4)))
    return {
        "coords": coords,
        "r": r,
        "th": th,
        "A": A,
        "B": B,
        "C": C,
        "g": g,
        "ginv": ginv,
        "sqrt_mg": sqrt_mg,
        "Gamma": Gamma,
        "R_down": R_down,
        "Ric": Ric,
        "R_sc": R_sc,
    }


def el_1d(L_dens: sp.Expr, f: sp.Expr, var: sp.Symbol) -> sp.Expr:
    return (
        sp.diff(L_dens, f)
        - sp.diff(sp.diff(L_dens, sp.diff(f, var)), var)
        + sp.diff(sp.diff(L_dens, sp.diff(f, var, 2)), var, 2)
    )


def fast_el_eval(L_dens: sp.Expr, f: sp.Expr, var: sp.Symbol, subs_dict: dict) -> sp.Expr:
    p0 = sp.diff(L_dens, f).subs(subs_dict).doit()
    p1 = sp.diff(L_dens, sp.diff(f, var)).subs(subs_dict).doit()
    p2 = sp.diff(L_dens, sp.diff(f, var, 2)).subs(subs_dict).doit()
    return p0 - sp.diff(p1, var) + sp.diff(p2, var, 2)


# =============================================================================
# SECTION 2: ACTION NORMALIZATION & VARIATIONAL CONSISTENCY CHECKS
# =============================================================================
def verify_action_and_variations(geom: dict) -> None:
    print("\n[Section 2] Action Normalization, Legendre Elimination & Variational Consistency")
    alpha, beta = sp.symbols("alpha beta", positive=True)
    Th, Gf, M_sc, R_sym = sp.symbols("Theta G_f M R", positive=True)

    # 1. Legendre elimination of Theta -> G-field reformulation
    L_tilde = -sp.log(Th) - Gf * (1 + alpha * M_sc - beta * R_sym - Th)
    Th_sol = sp.solve(sp.diff(L_tilde, Th), Th)[0]
    verify_symbolic(sp.simplify(Th_sol - 1 / Gf) == 0, "Theta = 1/G_f failed")
    L_after = sp.simplify(L_tilde.subs(Th, Th_sol))
    Lambda_G_1 = (Gf - 1 - sp.log(Gf)) / (2 * beta)
    verify_symbolic(sp.simplify(L_after - (beta * (Gf * R_sym - 2 * Lambda_G_1) - alpha * Gf * M_sc)) == 0, "Legendre mismatch")

    # 2. Explicit Planck normalization: 3*beta / l_P^4 = 1 / (16 pi G_N)
    lP, GN, bp = sp.symbols("l_P G_N beta_prime", positive=True)
    GN_from_lP = sp.solve(3 * beta / lP**4 - 1 / (16 * sp.pi * GN), GN)[0]
    verify_symbolic(sp.simplify(GN_from_lP - lP**4 / (48 * sp.pi * beta)) == 0, "G_N matching failed")
    GN_self = sp.solve((3 * beta / GN**2) - 1 / (16 * sp.pi * GN), GN)[0]
    verify_symbolic(sp.simplify(GN_self - 48 * sp.pi * beta) == 0, "G_N = 48*pi*beta failed")
    bp_sol = sp.solve(GN_from_lP.subs(beta, bp * lP**2) - lP**2, bp)[0]
    verify_symbolic(sp.simplify(bp_sol - 1 / (48 * sp.pi)) == 0, "beta' = 1/(48*pi) failed")

    # 3. Exact variational check of modified Einstein equations across Sectors 0, 1, 2
    r, th = geom["r"], geom["th"]
    A, B, C = geom["A"], geom["B"], geom["C"]
    g, ginv, sqrt_mg = geom["g"], geom["ginv"], geom["sqrt_mg"]
    Gamma, Rd, Ric, R_sc = geom["Gamma"], geom["R_down"], geom["Ric"], geom["R_sc"]
    coords = geom["coords"]

    # Sector 0
    G0 = sp.Function("G0")(r)
    L0 = sqrt_mg * G0 * R_sc
    E0_00_ex = sp.simplify(A**2 * el_1d(L0, A, r) / sqrt_mg)
    E0_11_ex = sp.simplify(-B**2 * el_1d(L0, B, r) / sqrt_mg)
    dG0 = [sp.diff(G0, c) for c in coords]
    ddG0 = [
        [sp.simplify(sp.diff(dG0[b], coords[a]) - sum(Gamma[e][a][b] * dG0[e] for e in range(4))) for b in range(4)]
        for a in range(4)
    ]
    boxG0 = sp.simplify(sum(ginv[a, b] * ddG0[a][b] for a in range(4) for b in range(4)))
    verify_symbolic(sp.simplify(E0_00_ex - (G0 * (Ric[0, 0] - sp.Rational(1, 2) * g[0, 0] * R_sc) + (g[0, 0] * boxG0 - ddG0[0][0]))) == 0, "Sec 0 E00")
    verify_symbolic(sp.simplify(E0_11_ex - (G0 * (Ric[1, 1] - sp.Rational(1, 2) * g[1, 1] * R_sc) + (g[1, 1] * boxG0 - ddG0[1][1]))) == 0, "Sec 0 E11")

    # Sector 1
    u0, u1, u2 = sp.Function("u0")(r), sp.Function("u1")(r), sp.Function("u2")(r)
    u_diag = [u0, u1, u2, u2]
    RG1 = sum(u_diag[i] * Ric[i, i] * ginv[i, i] for i in range(4))
    L1 = sqrt_mg * RG1
    E1_00_ex = sp.simplify(A**2 * el_1d(L1, A, r) / sqrt_mg)
    E1_11_ex = sp.simplify(-B**2 * el_1d(L1, B, r) / sqrt_mg)
    G1_cov = [[u_diag[a] * g[a, b] if a == b else sp.Integer(0) for b in range(4)] for a in range(4)]
    dG1 = [
        [
            [
                sp.simplify(
                    sp.diff(G1_cov[b][c], coords[a])
                    - sum(Gamma[e][a][b] * G1_cov[e][c] + Gamma[e][a][c] * G1_cov[b][e] for e in range(4))
                )
                for c in range(4)
            ]
            for b in range(4)
        ]
        for a in range(4)
    ]
    ddG1 = [
        [
            [
                [
                    sp.simplify(
                        sp.diff(dG1[b][c][d], coords[a])
                        - sum(
                            Gamma[e][a][b] * dG1[e][c][d]
                            + Gamma[e][a][c] * dG1[b][e][d]
                            + Gamma[e][a][d] * dG1[b][c][e]
                            for e in range(4)
                        )
                    )
                    for d in range(4)
                ]
                for c in range(4)
            ]
            for b in range(4)
        ]
        for a in range(4)
    ]

    def D1_bian(m: int, n: int) -> sp.Expr:
        t1a = -sum(ginv[rho, a] * ddG1[a][n][rho][m] for rho in range(4) for a in range(4))
        t1b = -sum(ginv[rho, a] * ddG1[a][m][rho][n] for rho in range(4) for a in range(4))
        t2 = sp.Rational(1, 2) * sum(ginv[rho, a] * ddG1[a][rho][m][n] for rho in range(4) for a in range(4))
        t3 = sp.Rational(1, 2) * g[m, n] * sum(
            ginv[rho, a] * ginv[eta, b] * ddG1[a][b][rho][eta]
            for rho in range(4) for eta in range(4) for a in range(4) for b in range(4)
        )
        return sp.simplify(sp.Rational(1, 2) * (t1a + t1b) + t2 + t3)

    verify_symbolic(sp.simplify(E1_00_ex - (u0 * Ric[0, 0] - sp.Rational(1, 2) * g[0, 0] * RG1 + D1_bian(0, 0))) == 0, "Sec 1 E00")
    verify_symbolic(sp.simplify(E1_11_ex - (u1 * Ric[1, 1] - sp.Rational(1, 2) * g[1, 1] * RG1 + D1_bian(1, 1))) == 0, "Sec 1 E11")

    # Sector 2 at generic non-flat spherical point (r=3, theta=pi/3)
    v01, v02, v12, v23 = sp.Function("v01")(r), sp.Function("v02")(r), sp.Function("v12")(r), sp.Function("v23")(r)
    v_map = {
        (0, 1): v01, (1, 0): v01,
        (0, 2): v02, (2, 0): v02, (0, 3): v02, (3, 0): v02,
        (1, 2): v12, (2, 1): v12, (1, 3): v12, (3, 1): v12,
        (2, 3): v23, (3, 2): v23,
    }
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    RG2 = sp.simplify(sum(v_map[p] * 2 * Rd[p[0]][p[1]][p[0]][p[1]] * ginv[p[0], p[0]] * ginv[p[1], p[1]] for p in pairs))
    L2 = sqrt_mg * RG2
    subs_fn = {
        A: 1 + 2 / r + 3 / r**2, B: 1 + 5 / r, C: r**2 + r,
        v01: 1 + 7 / r, v02: 2 + 11 / r**2, v12: 3 + 13 / r, v23: 5 + 17 / r**3,
    }
    pt = {r: sp.Integer(3), th: sp.pi / 3}
    E2_00_ex = sp.simplify((A.subs(subs_fn) ** 2 * fast_el_eval(L2, A, r, subs_fn) / sqrt_mg.subs(subs_fn)).subs(pt))
    E2_11_ex = sp.simplify((-B.subs(subs_fn) ** 2 * fast_el_eval(L2, B, r, subs_fn) / sqrt_mg.subs(subs_fn)).subs(pt))
    g_s = g.subs(subs_fn).doit()
    ginv_s = g_s.inv()
    Gamma_s = [[[sp.simplify(Gamma[a][b][c].subs(subs_fn).doit()) for c in range(4)] for b in range(4)] for a in range(4)]
    Rd_p = [[[[sp.simplify(Rd[a][b][c][d].subs(subs_fn).doit().subs(pt)) for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]
    G2_s = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            if a != b:
                vs = v_map[(a, b)].subs(subs_fn)
                G2_s[a][b][a][b] = sp.simplify(sp.Rational(1, 2) * vs * g_s[a, a] * g_s[b, b])
                G2_s[a][b][b][a] = -G2_s[a][b][a][b]
    g_p, ginv_p = g_s.subs(pt), ginv_s.subs(pt)
    G2_p = [[[[G2_s[a][b][c][d].subs(pt) for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]
    Gamma_p = [[[Gamma_s[a][b][c].subs(pt) for c in range(4)] for b in range(4)] for a in range(4)]
    RG2_p = sp.simplify(RG2.subs(subs_fn).doit().subs(pt))
    dG2 = [[[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for k in range(4):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    for d in range(4):
                        val = sp.diff(G2_s[a][b][c][d], coords[k]) - sum(
                            Gamma_s[e][k][a] * G2_s[e][b][c][d]
                            + Gamma_s[e][k][b] * G2_s[a][e][c][d]
                            + Gamma_s[e][k][c] * G2_s[a][b][e][d]
                            + Gamma_s[e][k][d] * G2_s[a][b][c][e]
                            for e in range(4)
                        )
                        if val != 0:
                            dG2[k][a][b][c][d] = val

    def ddG2_at(m: int, k: int, a: int, b: int, c: int, d: int) -> sp.Expr:
        return sp.diff(dG2[k][a][b][c][d], coords[m]).subs(pt) - sum(
            Gamma_p[e][m][k] * dG2[e][a][b][c][d].subs(pt)
            + Gamma_p[e][m][a] * dG2[k][e][b][c][d].subs(pt)
            + Gamma_p[e][m][b] * dG2[k][a][e][c][d].subs(pt)
            + Gamma_p[e][m][c] * dG2[k][a][b][e][d].subs(pt)
            + Gamma_p[e][m][d] * dG2[k][a][b][c][e].subs(pt)
            for e in range(4)
        )

    for idx, ex_val in [(0, E2_00_ex), (1, E2_11_ex)]:
        rg2_b = sp.Integer(0)
        for r1 in range(4):
            for r2 in range(4):
                for eta in range(4):
                    R_n_upp = ginv_p[eta, eta] * ginv_p[r1, r1] * ginv_p[r2, r2] * Rd_p[idx][eta][r1][r2]
                    G2_m_upp = ginv_p[eta, eta] * ginv_p[r1, r1] * ginv_p[r2, r2] * G2_p[idx][eta][r1][r2]
                    rg2_b += -G2_p[r1][r2][idx][eta] * R_n_upp + 2 * G2_m_upp * Rd_p[r1][r2][idx][eta]
        d2_b = sum(
            ginv_p[eta, eta] * ginv_p[rho, rho] * (ddG2_at(eta, rho, idx, rho, idx, eta) + ddG2_at(rho, eta, eta, idx, rho, idx))
            for eta in range(4) for rho in range(4)
        )
        e2_b = sp.simplify(rg2_b - sp.Rational(1, 2) * g_p[idx, idx] * RG2_p + d2_b)
        verify_symbolic(sp.simplify(ex_val - e2_b) == 0, f"Sec 2 mismatch at ({idx},{idx})")

    # 4. Jacobi's formula for Tr ln(M) vs Frechet gap for Tr(A ln M) when [A,M] != 0
    rng = np.random.default_rng(2025)
    X0 = rng.normal(size=(4, 4))
    M_mat = X0 @ X0.T + 2.0 * np.eye(4)
    Y0 = rng.normal(size=(4, 4))
    dM = 0.5 * (Y0 + Y0.T)
    Z0 = rng.normal(size=(4, 4))
    A_mat = Z0 @ Z0.T + np.eye(4)
    evals_M, U_M = np.linalg.eigh(M_mat)
    dM_eig = U_M.T @ dM @ U_M
    L_loew = np.array(
        [[1.0 / evals_M[i] if abs(evals_M[i] - evals_M[j]) < 1e-12 else (math.log(evals_M[i]) - math.log(evals_M[j])) / (evals_M[i] - evals_M[j]) for j in range(4)] for i in range(4)]
    )
    DlogM = U_M @ (L_loew * dM_eig) @ U_M.T
    verify_numeric(abs(float(np.trace(DlogM)) - float(np.trace(np.linalg.inv(M_mat) @ dM))) < 1e-14, "Jacobi failed")
    verify_numeric(abs(float(np.trace(A_mat @ DlogM)) - float(np.trace(A_mat @ np.linalg.inv(M_mat) @ dM))) > 1e-2, "Expected Frechet gap")

    print("  [OK] Legendre elimination, G_N = 48*pi*beta, Sectors 0/1/2 variations, and Jacobi's formula checked.")


# =============================================================================
# THEOREM 1: QUADRATIC CURVATURE EXPANSION, FULL-LOG EQUIVALENCE & SPIN-2 GHOST
# =============================================================================
def verify_theorem_1() -> None:
    print("\n[Theorem 1] Quadratic Expansion, Full-Logarithm Equivalence & Tachyonic Spin-2 Ghost")
    R2_s, Ric2_s, K_s = sp.symbols("R2 Ric2 K", real=True)
    C2_expr = K_s - 2 * Ric2_s + sp.Rational(1, 3) * R2_s
    GB_expr = K_s - 4 * Ric2_s + R2_s
    L2_raw = sp.Rational(1, 2) * (R2_s + Ric2_s + K_s)
    L2_basis = sp.Rational(5, 4) * C2_expr + sp.Rational(5, 6) * R2_s - sp.Rational(3, 4) * GB_expr
    verify_symbolic(sp.simplify(L2_raw - L2_basis) == 0, "4D quadratic curvature decomposition failed")

    t, x, y, z, eps, beta, w, k, p2 = sp.symbols("t x y z eps beta w k p2", real=True)
    coords = [t, x, y, z]

    def taylor_eps(expr: sp.Expr, order: int) -> sp.Expr:
        expr = sp.sympify(expr)
        if expr == 0:
            return sp.Integer(0)
        s = sp.Integer(0)
        cur = expr
        for n in range(order + 1):
            s += sp.expand(cur.subs(eps, 0)) / sp.factorial(n) * eps**n
            if n < order:
                cur = sp.diff(cur, eps)
        return sp.expand(s)

    def analyze_perturbation(g_pert: sp.Matrix, field_fn: sp.Expr) -> sp.Expr:
        ginv = g_pert.inv().applyfunc(lambda e: taylor_eps(e, 2))
        sqrt_mg = taylor_eps(sp.sqrt(-g_pert.det()), 2)
        Gam = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    s = sum(
                        ginv[a, d]
                        * (sp.diff(g_pert[d, b], coords[c]) + sp.diff(g_pert[d, c], coords[b]) - sp.diff(g_pert[b, c], coords[d]))
                        for d in range(4)
                    )
                    if s != 0:
                        Gam[a][b][c] = taylor_eps(sp.Rational(1, 2) * s, 2)
        Rup = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    for d in range(4):
                        val = sp.diff(Gam[a][d][b], coords[c]) - sp.diff(Gam[a][c][b], coords[d])
                        val += sum(Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b] for e in range(4))
                        if val != 0:
                            Rup[a][b][c][d] = taylor_eps(val, 2)
        Rdn = [[[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
        nz_rdn = []
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    for d in range(4):
                        val = sum(g_pert[a, e] * Rup[e][b][c][d] for e in range(4))
                        if val != 0:
                            tval = taylor_eps(val, 2)
                            if tval != 0:
                                Rdn[a][b][c][d] = tval
                                nz_rdn.append((a, b, c, d, tval))
        Ric = sp.Matrix(4, 4, lambda b, d: taylor_eps(sum(Rup[a][b][a][d] for a in range(4)), 2))
        Rsc = taylor_eps(sum(ginv[b, d] * Ric[b, d] for b in range(4) for d in range(4)), 2)
        Ric2 = taylor_eps(
            sum(ginv[a, c] * ginv[b, d] * Ric[a, b] * Ric[c, d] for a in range(4) for b in range(4) for c in range(4) for d in range(4) if Ric[a, b] != 0 and Ric[c, d] != 0),
            2,
        )
        K_sc = taylor_eps(
            sum(
                ginv[a, e] * ginv[b, f] * ginv[c, m] * ginv[d, n] * v1 * v2
                for (a, b, c, d, v1) in nz_rdn
                for (e, f, m, n, v2) in nz_rdn
                if ginv[a, e] != 0 and ginv[b, f] != 0 and ginv[c, m] != 0 and ginv[d, n] != 0
            ),
            2,
        )
        R2_sc = taylor_eps(Rsc**2, 2)

        def el_2d(L_d: sp.Expr) -> sp.Expr:
            eq = sp.diff(L_d, field_fn)
            for c in [t, z]:
                eq -= sp.diff(sp.diff(L_d, sp.diff(field_fn, c)), c)
            for i, c1 in enumerate([t, z]):
                for j, c2 in enumerate([t, z]):
                    if i <= j:
                        eq += sp.diff(sp.diff(L_d, sp.diff(field_fn, c1, c2)), c1, c2)
            return sp.expand(eq)

        L_EH = taylor_eps(sqrt_mg * (3 * beta * Rsc), 2).coeff(eps, 2)
        L_B2 = taylor_eps(sqrt_mg * (sp.Rational(1, 2) * beta**2 * (R2_sc + Ric2 + K_sc)), 2).coeff(eps, 2)
        L_GB = taylor_eps(sqrt_mg * (R2_sc - 4 * Ric2 + K_sc), 2).coeff(eps, 2)
        verify_symbolic(el_2d(L_GB) == 0, "4D Gauss-Bonnet variation must vanish")

        # Full-logarithm quadratic equivalence check
        R1_op = sp.Matrix(4, 4, lambda a, b: taylor_eps(sum(Ric[a, c] * ginv[c, b] for c in range(4)), 2))
        pairs_ord = [(a, b) for a in range(4) for b in range(a + 1, 4)]
        R2_op = sp.Matrix(
            6, 6,
            lambda i, j: taylor_eps(
                2 * sum(
                    (
                        Rdn[pairs_ord[i][0]][pairs_ord[i][1]][e][f] * ginv[e, pairs_ord[j][0]] * ginv[f, pairs_ord[j][1]]
                        for e in range(4) for f in range(4)
                        if Rdn[pairs_ord[i][0]][pairs_ord[i][1]][e][f] != 0
                    ),
                    sp.Integer(0),
                ),
                2,
            ),
        )
        verify_symbolic(Rsc.subs(eps, 0) == 0 and R1_op.subs(eps, 0) == sp.zeros(4, 4) and R2_op.subs(eps, 0) == sp.zeros(6, 6), "Flat bg failed")
        verify_symbolic(sp.expand(Rsc + R1_op.trace() + R2_op.trace() - 3 * Rsc) == 0, "Tr(R_op) = 3R failed")
        mul2 = lambda A_m, B_m: (A_m * B_m).applyfunc(lambda e: taylor_eps(e, 2))
        R1_2, R2_2 = mul2(R1_op, R1_op), mul2(R2_op, R2_op)
        verify_symbolic(sp.expand(taylor_eps(Rsc**2 + R1_2.trace() + R2_2.trace(), 2) - (R2_sc + Ric2 + K_sc)) == 0, "Tr(R_op^2) failed")
        R1_3, R2_3 = mul2(R1_2, R1_op), mul2(R2_2, R2_op)
        verify_symbolic(taylor_eps(sqrt_mg * (Rsc**3 + R1_3.trace() + R2_3.trace()), 2) == 0, "Tr(R_op^3) must be O(h^3)")

        def det_o2(M_op: sp.Matrix) -> sp.Expr:
            n_m = M_op.rows
            tr_1 = sum((M_op[i, i] for i in range(n_m)), sp.Integer(0))
            pr_2 = sum((M_op[i, i] * M_op[j, j] - M_op[i, j] * M_op[j, i] for i in range(n_m) for j in range(i + 1, n_m)), sp.Integer(0))
            return taylor_eps(1 - beta * tr_1 + beta**2 * pr_2, 2)

        L_full_log_quad = taylor_eps(-sqrt_mg * (sp.log(1 - beta * Rsc) + sp.log(det_o2(R1_op)) + sp.log(det_o2(R2_op))), 2).coeff(eps, 2)
        verify_symbolic(sp.expand(L_full_log_quad - (L_EH + L_B2)) == 0, "Full-log quadratic equivalence failed")

        el_tot = el_2d(L_EH + L_B2)
        pw = sp.exp(sp.I * (-w * t + k * z))
        return sp.factor(sp.simplify(el_tot.subs(field_fn, pw).doit() / pw).subs(w**2, k**2 - p2))

    h_fn = sp.Function("h")(t, z)
    g_TT = sp.Matrix([[-1, 0, 0, 0], [0, 1, eps * h_fn, 0], [0, eps * h_fn, 1, 0], [0, 0, 0, 1]])
    disp_TT = analyze_perturbation(g_TT, h_fn)
    verify_symbolic(sp.simplify(disp_TT - beta * p2 * (5 * beta * p2 - 6) / 2) == 0, "TT spin-2 dispersion failed")

    # Partial-fraction residue sign check for spin-2 propagator: opposite signs => Ostrogradsky ghost
    prop_TT = sp.apart(1 / disp_TT, p2)
    res_TT_massless = sp.simplify(sp.limit(p2 * prop_TT, p2, 0))
    res_TT_massive = sp.simplify(sp.limit((p2 - sp.Rational(6, 5) / beta) * prop_TT, p2, sp.Rational(6, 5) / beta))
    verify_symbolic(
        sp.simplify(res_TT_massless + 1 / (3 * beta)) == 0
        and sp.simplify(res_TT_massive - 1 / (3 * beta)) == 0
        and sp.simplify(res_TT_massless + res_TT_massive) == 0,
        "Spin-2 opposite-sign ghost residue failed",
    )

    psi_fn = sp.Function("psi")(t, z)
    g_conf = (1 + eps * psi_fn) * sp.diag(-1, 1, 1, 1)
    disp_S0 = analyze_perturbation(g_conf, psi_fn)
    verify_symbolic(sp.simplify(disp_S0 - 3 * beta * p2 * (5 * beta * p2 + 3)) == 0, "Spin-0 dispersion failed")

    # Spin-0 trace propagator: 1 / (5*beta*p2 + 3) has healthy positive residue at p2 = -3/(5*beta)
    res_S0_massive = sp.simplify(sp.limit((p2 + sp.Rational(3, 5) / beta) / (5 * beta * p2 + 3), p2, -sp.Rational(3, 5) / beta))
    verify_symbolic(sp.simplify(res_S0_massive - 1 / (5 * beta)) == 0, "Spin-0 healthy residue check failed")

    # Mass poles, UV scale ratios under G_N = 48*pi*beta, and sign-flip obstruction
    b_abs = sp.Symbol("b_abs", positive=True)
    m2_sq = sp.solve((5 * b_abs * p2 - 6).subs(p2, -sp.Symbol("m2sq")), sp.Symbol("m2sq"))[0]
    m0_sq = sp.solve((5 * b_abs * p2 + 3).subs(p2, -sp.Symbol("m0sq")), sp.Symbol("m0sq"))[0]
    verify_symbolic(m2_sq == -sp.Rational(6, 5) / b_abs and m0_sq == sp.Rational(3, 5) / b_abs, "Mass poles mismatch")
    verify_symbolic(m2_sq.subs(b_abs, -b_abs) == sp.Rational(6, 5) / b_abs and m0_sq.subs(b_abs, -b_abs) == -sp.Rational(3, 5) / b_abs, "Sign-flip check failed")
    verify_numeric(abs(math.sqrt(6.0 / 5.0 * 48.0 * math.pi) - 13.4520) < 1e-3, "|m_2|/M_P scale check")
    verify_numeric(abs(math.sqrt(3.0 / 5.0 * 48.0 * math.pi) - 9.5120) < 1e-3, "m_0/M_P scale check")

    # Direct expansion of auxiliary G-field Gcal = I + X on the TT perturbation (deriving K_aux from action)
    htt, htz, hzz = sp.symbols("htt htz hzz", real=True)
    x1, u_aux, v_aux, w_aux = sp.symbols("x1 u_aux v_aux w_aux", real=True)
    Boxh = -htt + hzz
    R1_tt = sp.zeros(4, 4)
    R1_tt[1, 2] = -sp.Rational(1, 2) * Boxh
    R1_tt[2, 1] = -sp.Rational(1, 2) * Boxh
    R2_tt = sp.Matrix([
        [0, htt, 0, 0, 0, htz],
        [htt, 0, 0, 0, htz, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, -htz, 0, 0, 0, -hzz],
        [-htz, 0, 0, 0, -hzz, 0],
    ])
    X1_tt = sp.zeros(4, 4)
    X1_tt[1, 2] = x1
    X1_tt[2, 1] = x1
    X2_tt = sp.Matrix([
        [0, u_aux, 0, 0, 0, w_aux],
        [u_aux, 0, 0, 0, w_aux, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, -w_aux, 0, 0, 0, v_aux],
        [-w_aux, 0, 0, 0, v_aux, 0],
    ])
    L_X_quad = beta * ((X1_tt * R1_tt).trace() + (X2_tt * R2_tt).trace()) - sp.Rational(1, 2) * ((X1_tt * X1_tt).trace() + (X2_tt * X2_tt).trace())
    sol_X = sp.solve([sp.diff(L_X_quad, s) for s in (x1, u_aux, v_aux, w_aux)], [x1, u_aux, v_aux, w_aux])
    L_X_int = sp.expand(L_X_quad.subs(sol_X)).subs(htz**2, htt * hzz)  # IBP: int htz^2 = int htt*hzz
    verify_symbolic(sp.simplify(L_X_int - sp.Rational(5, 4) * beta**2 * Boxh**2) == 0, "Auxiliary Gcal=I+X TT reduction failed")

    # Derive 2x2 kinetic matrix K_aux directly by Hessian of reduced TT auxiliary Lagrangian
    dh, dchi, chi_s, dh_t = sp.symbols("dh dchi chi dh_t", real=True)
    L_aux = -sp.Rational(3, 2) * beta * dh**2 - sp.sqrt(sp.Rational(5, 2)) * beta * dh * dchi - sp.Rational(1, 2) * chi_s**2
    K_aux = sp.hessian(L_aux, [dh, dchi])
    verify_symbolic(sp.simplify(K_aux.det() + sp.Rational(5, 2) * beta**2) == 0, "det(K_aux) != -5/2 beta^2")
    L_diag = sp.expand(L_aux.subs(dh, dh_t - sp.Rational(1, 3) * sp.sqrt(sp.Rational(5, 2)) * dchi))
    verify_symbolic(sp.simplify(L_diag - (-sp.Rational(3, 2) * beta * dh_t**2 + sp.Rational(5, 12) * beta * dchi**2 - sp.Rational(1, 2) * chi_s**2)) == 0, "Aux diag failed")

    print("  [OK] 4D quadratic basis, full-log S^(2) equivalence, residues, Gcal=I+X reduction, and det(K) = -5/2*beta^2 checked.")


# =============================================================================
# THEOREM 2: LORENTZIAN POSITIVITY BREAKDOWN & KREIN OBSTRUCTIONS
# =============================================================================
def verify_theorem_2() -> None:
    print("\n[Theorem 2] Lorentzian Positivity Breakdown & Krein-Space Obstructions")
    b = sp.Symbol("b", positive=True)
    eta = sp.diag(-1, 1, 1, 1)

    # 1. Boost-type Hawking-Ellis type IV perturbation dG_01 = dG_10 = b > 0 (vs spatial shear dG_12)
    dG_boost = sp.Matrix([[0, b, 0, 0], [b, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    N_boost = (eta + dG_boost) * eta
    ev_boost = N_boost.eigenvals()
    verify_symbolic(ev_boost == {1 + sp.I * b: 1, 1 - sp.I * b: 1, 1: 2}, f"Unexpected boost evals: {ev_boost}")
    verify_symbolic(sp.simplify(N_boost.det() - (1 + b**2)) == 0, "det(N_boost) != 1+b^2")
    dG_star = eta * dG_boost * eta
    krein_tr = sp.simplify((dG_boost * dG_star).trace())
    verify_symbolic(krein_tr == -2 * b**2, f"Expected -2*b^2, got {krein_tr}")
    # Contrast: true spatial shear dG_12 = b has real eigenvalues 1 +- b
    dG_spat = sp.Matrix([[0, 0, 0, 0], [0, 0, b, 0], [0, b, 0, 0], [0, 0, 0, 0]])
    verify_symbolic(((eta + dG_spat) * eta).eigenvals() == {1 + b: 1, 1 - b: 1, 1: 2}, "Spatial shear should be real")

    # Classical matrix log regularity check (precise scope)
    b_num = 0.7
    J_mat = np.array([[0.0, 1.0], [-1.0, 0.0]])
    verify_numeric(float(np.linalg.norm(la.logm(np.eye(2) + b_num * J_mat) - (0.5 * math.log(1 + b_num**2) * np.eye(2) + math.atan(b_num) * J_mat))) < 1e-14, "Boost classical logm")
    N_nilp = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    verify_numeric(float(np.linalg.norm(N_nilp @ N_nilp)) < 1e-15 and float(np.linalg.norm(la.logm(np.eye(2) + N_nilp) - N_nilp)) < 1e-14, "Null Jordan classical logm")

    # 2. Timelike scalar gradient & null wave
    alpha, phidot, omega = sp.symbols("alpha phidot omega", positive=True)
    dphi_tl = sp.Matrix([phidot, 0, 0, 0])
    N_tl = (eta + alpha * (dphi_tl * dphi_tl.T)) * eta
    verify_symbolic(N_tl.eigenvals() == {1 - alpha * phidot**2: 1, 1: 3}, "Timelike scalar evals failed")
    dphi_null = sp.Matrix([omega, omega, 0, 0])
    N_null = (eta + alpha * (dphi_null * dphi_null.T)) * eta
    verify_symbolic((N_null - sp.eye(4)) ** 2 == sp.zeros(4, 4) and (N_null - sp.eye(4)).rank() == 1, "Null Jordan block failed")

    # 3. Electromagnetic 2-form eigenvalue
    Ex, Ey, Ez, Bx, By, Bz = sp.symbols("E_x E_y E_z B_x B_y B_z", real=True)
    F_mat = sp.Matrix([[0, -Ex, -Ey, -Ez], [Ex, 0, Bz, -By], [Ey, -Bz, 0, Bx], [Ez, By, -Bx, 0]])
    pairs_4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    g2F_eta = sp.diag(*[eta[i, i] * eta[j, j] for (i, j) in pairs_4])
    f_vec = sp.Matrix([F_mat[i, j] for (i, j) in pairs_4])
    N2_em = 2 * (f_vec * f_vec.T) * g2F_eta.inv()
    verify_symbolic(sp.simplify(N2_em.trace() - 2 * (Bx**2 + By**2 + Bz**2 - Ex**2 - Ey**2 - Ez**2)) == 0, "EM eigenvalue mismatch")

    print("  [OK] Type-IV boost evals 1 +- i*b, spatial shear contrast, Krein -2*b^2, timelike/null/EM checks passed.")


# =============================================================================
# THEOREM 3: FLRW, UNIQUE CUTOFF DE SITTER ROOT, NO-ADS PROOF & SADDLE INSTABILITY
# =============================================================================
def verify_theorem_3() -> float:
    print("\n[Theorem 3] FLRW Expansion, Unique Cutoff de Sitter Root, No-AdS Proof & Saddle Instability")
    t_s, beta_s = sp.symbols("t beta", positive=True)
    N_f, a_f = sp.Function("N")(t_s), sp.Function("a")(t_s)
    H_p = sp.diff(a_f, t_s) / (N_f * a_f)
    Hd_p = sp.diff(H_p, t_s) / N_f
    lams_flrw = [
        (12 * H_p**2 + 6 * Hd_p, 1),
        (3 * H_p**2 + 3 * Hd_p, 1),
        (3 * H_p**2 + Hd_p, 3),
        (2 * H_p**2 + 2 * Hd_p, 3),
        (2 * H_p**2, 3),
    ]

    # Perturbative Friedmann lapse equation through relative O(beta^2)
    L_flrw_exp = N_f * a_f**3 * sum(
        sp.Rational(1, m) * beta_s**m * sum(mult * lam**m for lam, mult in lams_flrw)
        for m in range(1, 4)
    )
    EL_N_exp = (sp.diff(L_flrw_exp, N_f) - sp.diff(sp.diff(L_flrw_exp, sp.diff(N_f, t_s)), t_s)).subs(
        {sp.diff(N_f, t_s, 2): 0, sp.diff(N_f, t_s): 0, N_f: 1}
    )
    Hs, Hds, Hdds = sp.symbols("H Hdot Hddot", real=True)
    subs_a = {
        sp.diff(a_f, t_s, 3): (Hdds + 3 * Hs * Hds + Hs**3) * a_f,
        sp.diff(a_f, t_s, 2): (Hds + Hs**2) * a_f,
        sp.diff(a_f, t_s): Hs * a_f,
    }
    E00_flrw = sp.expand(sp.simplify((EL_N_exp / (2 * a_f**3 * beta_s)).subs(subs_a)))
    verify_symbolic(sp.simplify(E00_flrw.coeff(beta_s, 0) - 9 * Hs**2) == 0, "FLRW O(beta^0) mismatch")
    verify_symbolic(sp.simplify(E00_flrw.coeff(beta_s, 1) - 15 * (6 * Hs**2 * Hds + 2 * Hs * Hdds - Hds**2)) == 0, "FLRW O(beta^1) mismatch")
    verify_symbolic(
        sp.simplify(
            E00_flrw.coeff(beta_s, 2)
            - (-157 * Hs**6 + 1476 * Hs**4 * Hds + 492 * Hs**3 * Hdds + 651 * Hs**2 * Hds**2 + 270 * Hs * Hds * Hdds - 90 * Hds**3)
        ) == 0,
        "FLRW O(beta^2) mismatch",
    )

    # Running Lambda_G(H, Hdot)
    lams_H = [(12 * Hs**2 + 6 * Hds, 1), (3 * Hs**2 + 3 * Hds, 1), (3 * Hs**2 + Hds, 3), (2 * Hs**2 + 2 * Hds, 3), (2 * Hs**2, 3)]
    LamG_1 = sp.expand(sp.Rational(1, 4) * sum(mult * lam**2 for lam, mult in lams_H))
    verify_symbolic(LamG_1 == 51 * Hs**4 + 51 * Hs**2 * Hds + 15 * Hds**2, "Lambda_G(H, Hdot) mismatch")

    # Analytic uniqueness on (0, 1/12) and no-AdS on (-inf, 0)
    x_s, y_s, u_s = sp.symbols("x y u", positive=True)
    L_dS = -sp.log(1 - 12 * x_s) - 4 * sp.log(1 - 3 * x_s) - 6 * sp.log(1 - 2 * x_s)
    F_dS_sp = x_s * sp.diff(L_dS, x_s) - 2 * L_dS
    ser_F = sp.series(F_dS_sp / x_s, x_s, 0, 9).removeO()
    exact_ser = -36 + sum((k_i - 2) * (12**k_i + 4 * 3**k_i + 6 * 2**k_i) * x_s ** (k_i - 1) / sp.Integer(k_i) for k_i in range(3, 10))
    verify_symbolic(sp.expand(ser_F - exact_ser) == 0, "F(x)/x power series mismatch")

    g_ads = 2 * sp.log(1 + y_s) - y_s / (1 + y_s)
    verify_symbolic(g_ads.subs(y_s, 0) == 0 and sp.simplify(sp.diff(g_ads, y_s) - (1 + 2 * y_s) / (1 + y_s) ** 2) == 0, "g_ads derivative mismatch")
    verify_symbolic(sp.simplify(F_dS_sp.subs(x_s, -u_s) - (g_ads.subs(y_s, 12 * u_s) + 4 * g_ads.subs(y_s, 3 * u_s) + 6 * g_ads.subs(y_s, 2 * u_s))) == 0, "No-AdS identity failed")

    # High-precision constants and FLRW vanishing at H_*
    ds = compute_desitter_constants()
    x_star_f = ds["x_star"]
    verify_numeric(abs(x_star_f - 0.07023363800758448) < 1e-14, "x_* mismatch")
    verify_numeric(abs(ds["GN_Hstar_sq"] - 10.5909830976) < 1e-8, "G_N H_*^2 mismatch")
    verify_numeric(abs(ds["beta_Lambda_G"] - 1.8524489055) < 1e-7 and abs(ds["beta_Lambda_eff"] - 0.2107009140) < 1e-7, "Lambda_G vs Lambda_eff mismatch")

    # Full nonlinear FLRW lapse equation: verify it vanishes at H_* and verify linearized ODE
    L_flrw_exact = N_f * a_f**3 * sum(-mult * sp.log(1 - beta_s * lam) for lam, mult in lams_flrw)
    EL_N_ex = (sp.diff(L_flrw_exact, N_f) - sp.diff(sp.diff(L_flrw_exact, sp.diff(N_f, t_s)), t_s)).subs(
        {sp.diff(N_f, t_s, 2): 0, sp.diff(N_f, t_s): 0, N_f: 1}
    )
    E00_ex = (EL_N_ex / (2 * a_f**3)).subs(subs_a)
    H_star_f = math.sqrt(x_star_f)
    verify_numeric(abs(float(E00_ex.subs({Hds: 0, Hdds: 0, beta_s: 1, Hs: H_star_f}))) < 1e-14, "Exact FLRW eq does not vanish at H_*")
    c0 = float(sp.diff(E00_ex, Hs).subs({Hds: 0, Hdds: 0, beta_s: 1, Hs: H_star_f}))
    c1 = float(sp.diff(E00_ex, Hds).subs({Hds: 0, Hdds: 0, beta_s: 1, Hs: H_star_f}))
    c2 = float(sp.diff(E00_ex, Hdds).subs({Hds: 0, Hdds: 0, beta_s: 1, Hs: H_star_f}))
    s_plus = (-c1 + math.sqrt(c1**2 - 4 * c2 * c0)) / (2 * c2)
    s_minus = (-c1 - math.sqrt(c1**2 - 4 * c2 * c0)) / (2 * c2)
    verify_numeric(abs(ds["s_plus_over_H"] - s_plus / H_star_f) < 1e-13 and abs(ds["s_minus_over_H"] - s_minus / H_star_f) < 1e-13, "Closed-form z_* mismatch")
    verify_numeric(abs((s_plus + s_minus) / H_star_f + 3.0) < 1e-12 and ds["s_plus_over_H"] > 0.78, "Saddle eigenvalues failed")

    # Late-time Lambda_G/(3 H_0^2) at H_0*sqrt(G_N) = 1.2e-61 under G_N = 48*pi*beta
    H0_sqrtG = 1.2e-61
    lam_ratio = 17.0 * (1.0 / (48.0 * math.pi)) * (H0_sqrtG**2)
    verify_numeric(abs(lam_ratio - 1.6233804195e-123) < 1e-128, "Late-time Lambda_G ratio mismatch")

    print(f"  [OK] x_* = {x_star_f:.12f}, G_N H_*^2 = {ds['GN_Hstar_sq']:.6f}, z_* = {ds['z_star']:.6f}, s_+/H_* = {ds['s_plus_over_H']:+.6f}.")
    return x_star_f


# =============================================================================
# THEOREM 4: PERTURBATIVE O(beta^2) SCHWARZSCHILD BLACK-HOLE SOLUTION
# =============================================================================
def verify_theorem_4(geom: dict, x_star_val: float) -> None:
    print("\n[Theorem 4] Perturbative O(beta^2) Schwarzschild Black Hole, Horizon & Hawking Shifts")
    r, th = geom["r"], geom["th"]
    M, beta_s, H_sym = sp.symbols("M beta H", positive=True)
    A, B, C = geom["A"], geom["B"], geom["C"]
    Ap, App = sp.diff(A, r), sp.diff(A, r, 2)
    Bp = sp.diff(B, r)
    Cp, Cpp = sp.diff(C, r), sp.diff(C, r, 2)
    sqrt_mg = sp.sqrt(A * B) * C

    lam01 = (-2 * A * B * App + A * Ap * Bp + B * Ap**2) / (2 * A**2 * B**2)
    lam02 = -Ap * Cp / (2 * A * B * C)
    lam12 = (-2 * B * C * Cpp + B * Cp**2 + C * Bp * Cp) / (2 * B**2 * C**2)
    lam23 = 2 / C - Cp**2 / (2 * B * C**2)

    # Off-shell cross-check of sectional curvature formulas against geom["R_down"]
    ginv, Rd = geom["ginv"], geom["R_down"]
    verify_symbolic(sp.simplify(2 * Rd[0][1][0][1] * ginv[0, 0] * ginv[1, 1] - lam01) == 0, "Off-shell lam01 vs R_down")
    verify_symbolic(sp.simplify(2 * Rd[0][2][0][2] * ginv[0, 0] * ginv[2, 2] - lam02) == 0, "Off-shell lam02 vs R_down")
    verify_symbolic(sp.simplify(2 * Rd[1][2][1][2] * ginv[1, 1] * ginv[2, 2] - lam12) == 0, "Off-shell lam12 vs R_down")
    verify_symbolic(sp.simplify(2 * Rd[2][3][2][3] * ginv[2, 2] * ginv[3, 3] - lam23) == 0, "Off-shell lam23 vs R_down")

    N1_0 = sp.Rational(1, 2) * (lam01 + 2 * lam02)
    N1_1 = sp.Rational(1, 2) * (lam01 + 2 * lam12)
    N1_2 = sp.Rational(1, 2) * (lam02 + lam12 + lam23)
    R_sc = lam01 + 2 * lam02 + 2 * lam12 + lam23
    verify_symbolic(sp.simplify(R_sc - geom["R_sc"]) == 0, "Off-shell R_sc mismatch")

    lams_mult = [(R_sc, 1), (N1_0, 1), (N1_1, 1), (N1_2, 2), (lam01, 1), (lam02, 2), (lam12, 2), (lam23, 1)]
    L_d = sqrt_mg * sum(-m * sp.log(1 - beta_s * lam) for lam, m in lams_mult)

    # Non-circular zeroth-order normalization check: O(beta^0) of E^mu_nu equals 3 * G^mu_nu off-shell!
    G_tt_exact = sp.simplify(ginv[0, 0] * geom["Ric"][0, 0] - sp.Rational(1, 2) * geom["R_sc"])
    G_rr_exact = sp.simplify(ginv[1, 1] * geom["Ric"][1, 1] - sp.Rational(1, 2) * geom["R_sc"])
    G_thth_exact = sp.simplify(ginv[2, 2] * geom["Ric"][2, 2] - sp.Rational(1, 2) * geom["R_sc"])
    L_eh_3 = sqrt_mg * (3 * R_sc)
    verify_symbolic(sp.simplify(-A * el_1d(L_eh_3, A, r) / sqrt_mg - 3 * G_tt_exact) == 0, "Off-shell E^t_t != 3 G^t_t")
    verify_symbolic(sp.simplify(-B * el_1d(L_eh_3, B, r) / sqrt_mg - 3 * G_rr_exact) == 0, "Off-shell E^r_r != 3 G^r_r")
    verify_symbolic(sp.simplify(-C * el_1d(L_eh_3, C, r) / (2 * sqrt_mg) - 3 * G_thth_exact) == 0, "Off-shell E^th_th != 3 G^th_th")

    f_S = 1 - 2 * M / r
    subs_S = {A: f_S, B: 1 / f_S, C: r**2}
    verify_symbolic(sp.simplify(lam01.subs(subs_S).doit() - 4 * M / r**3) == 0, "Schwarzschild lam01")
    verify_symbolic(sp.simplify(lam02.subs(subs_S).doit() + 2 * M / r**3) == 0, "Schwarzschild lam02")
    K_Schw = sp.simplify((lam01**2 + 2 * lam02**2 + 2 * lam12**2 + lam23**2).subs(subs_S).doit())
    verify_symbolic(K_Schw == 48 * M**2 / r**6, "Kretschmann mismatch")
    r_crit = (4 * beta_s * M) ** sp.Rational(1, 3)
    verify_symbolic(sp.simplify(K_Schw.subs(r, r_crit) - 3 / beta_s**2) == 0, "Planck curvature at r_crit")
    # Solar-mass numerical check under Planck lock beta = l_P^2 / (48*pi)
    lP_m = 1.616255e-35
    GM_sun_m = 1476.625
    r_crit_sun_m = (4.0 * (lP_m**2 / (48.0 * math.pi)) * GM_sun_m) ** (1.0 / 3.0)
    verify_numeric(abs(r_crit_sun_m / 2.171e-23 - 1.0) < 1e-2 and abs((r_crit_sun_m / lP_m) / 1.343e12 - 1.0) < 1e-2, "Solar-mass r_crit under beta = G_N/(48*pi)")

    # Perturbative residuals through relative O(beta^2)
    L_pow = sqrt_mg * sum(sp.Rational(1, k_p) * beta_s**k_p * sum(m * lam**k_p for lam, m in lams_mult) for k_p in range(1, 4))
    E0_p = sp.expand(sp.cancel(-f_S * fast_el_eval(L_pow, A, r, subs_S) / (beta_s * r**2)))
    E1_p = sp.expand(sp.cancel(-(1 / f_S) * fast_el_eval(L_pow, B, r, subs_S) / (beta_s * r**2)))
    E2_p = sp.expand(sp.cancel(-r**2 * fast_el_eval(L_pow, C, r, subs_S) / (2 * beta_s * r**2)))
    for E_c in [E0_p, E1_p, E2_p]:
        verify_symbolic(E_c.coeff(beta_s, 0) == 0 and E_c.coeff(beta_s, 1) == 0, "Bach-flat O(beta^0,1) cancellation failed")

    E0_2 = sp.factor(E0_p.coeff(beta_s, 2))
    E1_2 = sp.factor(E1_p.coeff(beta_s, 2))
    E2_2 = sp.factor(E2_p.coeff(beta_s, 2))
    verify_symbolic(sp.simplify(E0_2 - 8 * M**2 * (45 * r - 98 * M) / r**9) == 0, "E^t_t O(beta^2)")
    verify_symbolic(sp.simplify(E1_2 - 8 * M**2 * (-9 * r + 10 * M) / r**9) == 0, "E^r_r O(beta^2)")
    verify_symbolic(sp.simplify(E2_2 - 8 * M**2 * (27 * r - 62 * M) / r**9) == 0, "E^th_th O(beta^2)")

    # Exact symbolic contracted Bianchi identity at O(beta^2) + multi-point full-log numerical check
    bianchi_2 = sp.simplify(sp.diff(E1_2, r) + (sp.diff(f_S, r) / (2 * f_S)) * (E1_2 - E0_2) + (2 / r) * (E1_2 - E2_2))
    verify_symbolic(bianchi_2 == 0, "Symbolic O(beta^2) contracted Bianchi failed")
    E0_full = -f_S * fast_el_eval(L_d, A, r, subs_S) / (beta_s * r**2)
    E1_full = -(1 / f_S) * fast_el_eval(L_d, B, r, subs_S) / (beta_s * r**2)
    E2_full = -r**2 * fast_el_eval(L_d, C, r, subs_S) / (2 * beta_s * r**2)
    bianchi_full = sp.diff(E1_full, r) + (sp.diff(f_S, r) / (2 * f_S)) * (E1_full - E0_full) + (2 / r) * (E1_full - E2_full)
    for r_val, b_val in [(sp.Rational(5, 2), sp.Rational(1, 100)), (sp.Integer(4), sp.Rational(1, 50))]:
        bianchi_err = abs(complex(sp.N(bianchi_full.subs({M: 1, beta_s: b_val, r: r_val}), 50)))
        verify_numeric(bianchi_err < 1e-45, f"Full-log Bianchi failed at r={r_val}: {bianchi_err}")

    # Solve 3 * delta G^mu_nu + E_(2)^mu_nu = 0 and verify ALL THREE components independently from geom["Ric"]
    dm = sp.simplify(sp.integrate(sp.simplify(r**2 * E0_2 / 6), r))
    dPhi = sp.simplify(sp.integrate(sp.simplify(-r * (E1_2 - E0_2) / (6 * f_S)), r))
    verify_symbolic(sp.simplify(dm - M**2 * (196 * M - 108 * r) / (9 * r**6)) == 0, "dm(r) mismatch")
    verify_symbolic(sp.simplify(dPhi + 12 * M**2 / r**6) == 0, "dPhi(r) mismatch")

    eps_bh = sp.Symbol("eps_bh", real=True)
    f_pert = 1 - 2 * (M + eps_bh * dm) / r
    A_pert = sp.exp(2 * eps_bh * dPhi) * f_pert
    B_pert = 1 / f_pert
    subs_pert = {A: A_pert, B: B_pert, C: r**2}
    dG_tt = sp.simplify(sp.diff(G_tt_exact.subs(subs_pert).doit(), eps_bh).subs(eps_bh, 0))
    dG_rr = sp.simplify(sp.diff(G_rr_exact.subs(subs_pert).doit(), eps_bh).subs(eps_bh, 0))
    dG_thth = sp.simplify(sp.diff(G_thth_exact.subs(subs_pert).doit(), eps_bh).subs(eps_bh, 0))
    verify_symbolic(sp.simplify(3 * dG_tt + E0_2) == 0, "Independent 3 dG^t_t + E^t_t != 0")
    verify_symbolic(sp.simplify(3 * dG_rr + E1_2) == 0, "Independent 3 dG^r_r + E^r_r != 0")
    verify_symbolic(sp.simplify(3 * dG_thth + E2_2) == 0, "Independent 3 dG^th_th + E^th_th != 0")

    # Horizon shift & Hawking temperature shift
    drH = sp.simplify(2 * dm.subs(r, 2 * M))
    kappa_eps = (sp.Rational(1, 2) * sp.exp(eps_bh * dPhi) * sp.diff(f_pert, r)).subs(r, 2 * M + eps_bh * drH)
    dTH_rel = sp.simplify(sp.diff(kappa_eps, eps_bh).subs(eps_bh, 0) / (1 / (4 * M)))
    verify_symbolic(drH == -5 / (72 * M**3), "dr_H != -5/(72 M^3)")
    verify_symbolic(dTH_rel == 1 / (72 * M**4), "dT_H/T_H != +1/(72 M^4)")

    # Verify static spherical de Sitter (M=0, f = 1 - H_*^2 r^2) solves full equations at x_*,
    # while Schwarzschild-de Sitter (M > 0) leaves a nonzero residual
    f_dS_stat = 1 - H_sym**2 * r**2
    E0_dS_stat = -f_dS_stat * fast_el_eval(L_d, A, r, {A: f_dS_stat, B: 1 / f_dS_stat, C: r**2}) / (beta_s * r**2)
    E0_dS_val = abs(float(sp.N(E0_dS_stat.subs({beta_s: 1, H_sym: math.sqrt(x_star_val), r: 1}), 25)))
    verify_numeric(E0_dS_val < 1e-13, f"Static dS spherical equation failed at x_*: {E0_dS_val}")

    f_SdS = 1 - 2 * M / r - H_sym**2 * r**2
    E0_SdS = -f_SdS * fast_el_eval(L_d, A, r, {A: f_SdS, B: 1 / f_SdS, C: r**2}) / (beta_s * r**2)
    E0_SdS_val = abs(float(sp.N(E0_SdS.subs({M: sp.Rational(1, 1000), beta_s: 1, H_sym: math.sqrt(x_star_val), r: 1}), 25)))
    verify_numeric(E0_SdS_val > 1e-4, "Expected nonzero SdS residual")

    print("  [OK] Off-shell E=3G, independent (t,t)/(r,r)/(th,th) solution, dr_H, dT_H/T_H, symbolic Bianchi, and static dS checked.")


# =============================================================================
# THEOREM 5 & APPENDIX B: VANISHING LINEAR TERM, NORMALIZATION DICHOTOMY & LATTICE
# =============================================================================
def verify_theorem_5_and_lattice() -> None:
    print("\n[Theorem 5 & Appendix B] Schur Vanishing Linear Term, Normalization Dichotomy & Lattice Check")
    k, a0, c0, b1, b2 = sp.symbols("k a0 c0 b1 b2", positive=True)
    # 1. General 2x2 symbolic Schur mixing with non-even B(k) = b1*k + b2*k^2 (verifies O(k^2) without false evenness)
    M_blk = sp.Matrix([[a0, b1 * k + b2 * k**2], [b1 * k + b2 * k**2, c0]])
    S_mix = -sp.log(M_blk.det() / (a0 * c0))
    ser_mix = sp.series(S_mix, k, 0, 5).removeO()
    verify_symbolic(ser_mix.coeff(k, 1) == 0 and sp.simplify(ser_mix.coeff(k, 2) - b1**2 / (a0 * c0)) == 0, "Schur O(k^2) failed")
    verify_symbolic(sp.simplify(ser_mix.coeff(k, 3) - 2 * b1 * b2 / (a0 * c0)) == 0, "Schur cubic cross-term check failed")

    # 2. Trace-corrected & normalized relative-entropy dichotomy + unnormalized Klein
    eps, x1, x2 = sp.symbols("eps x1 x2", real=True)
    q1, q2 = 1 - eps * x1, 1 - eps * x2
    D_ext = sp.series(-sp.log(q1 * q2) + (q1 + q2) - 2, eps, 0, 4).removeO()
    D_norm = sp.series(-sp.Rational(1, 2) * sp.log(q1 * q2) + sp.log((q1 + q2) / 2), eps, 0, 4).removeO()
    verify_symbolic(D_ext.coeff(eps, 1) == 0 and D_norm.coeff(eps, 1) == 0, "Positive relative-entropy O(eps) must vanish")
    verify_symbolic(sp.expand(D_norm.coeff(eps, 2) - sp.Rational(1, 8) * (x1 - x2) ** 2) == 0, "Normalized D O(eps^2) mismatch")
    for cv in [0.25, 0.5, 1.0, 2.0, math.e, 10.0]:
        verify_numeric(-11.0 * math.log(cv) >= 11.0 * (1.0 - cv) - 1e-12, "Unnormalized Klein inequality failed")

    # 3. Domain-restricted 2x2 diagonal relative-entropy existence remark
    f_pos = sp.Symbol("f", positive=True)
    q_expr = sp.Rational(1, 2) * (1 - sp.sqrt(1 - sp.exp(-2 * f_pos)))
    prod_4q = sp.simplify(sp.expand(4 * q_expr * (1 - q_expr)))
    verify_symbolic(sp.simplify(prod_4q - sp.exp(-2 * f_pos)) == 0, f"4q(1-q) != exp(-2f): {prod_4q}")
    D_esc = sp.simplify(-sp.Rational(1, 2) * sp.log(prod_4q))
    verify_symbolic(sp.simplify(D_esc - f_pos) == 0, f"2x2 diagonal escape identity failed: {D_esc}")
    for lam_val, r_val in [(-1.5, -2.0), (0.0, 0.4), (0.8, 2.5)]:
        f_v = 0.7 * (r_val - 2.0 * lam_val)
        q_v = 0.5 * (1.0 - math.sqrt(1.0 - math.exp(-2.0 * f_v)))
        verify_numeric(0.0 < q_v < 0.5 and abs(-0.5 * math.log(4.0 * q_v * (1.0 - q_v)) - f_v) < 1e-14, "Numeric 2x2 escape check failed")

    # 4. Appendix B discrete lattice gauge-coupling check + explicit B1^T B2^T = 0 on a 3D cube cell complex
    g_f, Phi_f, a_em = sp.symbols("g_f Phi_f alpha_EM", positive=True)
    S_mult = g_f * sp.cos(Phi_f) - 1 - sp.log(g_f * sp.cos(Phi_f))
    dS_mult_dPhi = sp.simplify(sp.diff(S_mult, Phi_f))
    verify_symbolic(sp.simplify(dS_mult_dPhi - (sp.tan(Phi_f) - g_f * sp.sin(Phi_f))) == 0, "Multiplicative toy dS/dPhi")
    verify_symbolic(sp.series(dS_mult_dPhi.subs(g_f, 1), Phi_f, 0, 5).removeO() == sp.Rational(1, 2) * Phi_f**3, "Cubic-only Maxwell failure")
    verify_symbolic(sp.simplify(sp.diff(S_mult, Phi_f, 2).subs(Phi_f, 0) - (1 - g_f)) == 0, "Multiplicative toy ghost at g>1")
    g_mult_star = sp.solve(sp.diff(S_mult, g_f), g_f)[0]
    verify_symbolic(sp.simplify(g_mult_star - 1 / sp.cos(Phi_f)) == 0, "Multiplicative toy expansive g^*")

    S_lat = (g_f - 1 - sp.log(g_f)) + a_em * g_f * (1 - sp.cos(Phi_f))
    verify_symbolic(sp.simplify(sp.diff(S_lat, Phi_f) - a_em * g_f * sp.sin(Phi_f)) == 0, "Additive lattice Maxwell term")
    verify_symbolic(sp.simplify(sp.diff(S_lat, Phi_f, 2).subs(Phi_f, 0) - a_em * g_f) == 0, "Additive lattice convexity")
    g_lat_star = sp.solve(sp.diff(S_lat, g_f), g_f)[0]
    verify_symbolic(sp.simplify(g_lat_star - 1 / (1 + a_em * (1 - sp.cos(Phi_f)))) == 0, "Additive lattice contractive g^*")

    # Concrete 2x2x2 periodic 3-torus cochain check: B2 * B1 = 0 and B1^T * B2^T = 0
    L = 2
    def vid(x: int, y: int, z: int) -> int:
        return ((x % L) * L + (y % L)) * L + (z % L)
    n0 = L**3
    edges = [(vid(x, y, z), vid(x + (d == 0), y + (d == 1), z + (d == 2)), d) for x in range(L) for y in range(L) for z in range(L) for d in range(3)]
    edge_idx = {(u, v, d): i for i, (u, v, d) in enumerate(edges)}
    B1 = np.zeros((len(edges), n0), dtype=int)
    for i, (u, v, _) in enumerate(edges):
        B1[i, v] += 1
        B1[i, u] -= 1
    faces = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for d1, d2 in [(0, 1), (0, 2), (1, 2)]:
                    p0 = vid(x, y, z)
                    p1 = vid(x + (d1 == 0), y + (d1 == 1), z + (d1 == 2))
                    p2 = vid(x + (d2 == 0), y + (d2 == 1), z + (d2 == 2))
                    p3 = vid(x + (d1 == 0) + (d2 == 0), y + (d1 == 1) + (d2 == 1), z + (d1 == 2) + (d2 == 2))
                    faces.append((edge_idx[(p0, p1, d1)], edge_idx[(p1, p3, d2)], edge_idx[(p2, p3, d1)], edge_idx[(p0, p2, d2)]))
    B2 = np.zeros((len(faces), len(edges)), dtype=int)
    for fi, (e0, e1, e2, e3) in enumerate(faces):
        B2[fi, e0] += 1
        B2[fi, e1] += 1
        B2[fi, e2] -= 1
        B2[fi, e3] -= 1
    verify_symbolic(bool(np.all(B2 @ B1 == 0)) and bool(np.all(B1.T @ B2.T == 0)), "Discrete cochain B2*B1 = 0 failed")

    print("  [OK] Schur vanishing linear term, normalization dichotomy, 2x2 remark, and discrete cochain identity checked.")


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("Standalone Symbolic & Numerical Verification: Logarithmic Entropic Gravity")
    print("=" * 78)
    geom = build_spherical_geometry()
    verify_action_and_variations(geom)
    verify_theorem_1()
    verify_theorem_2()
    x_star_val = verify_theorem_3()
    verify_theorem_4(geom, x_star_val)
    verify_theorem_5_and_lattice()
    dt = time.time() - t0
    print("\n" + "=" * 78)
    print(f"VERIFICATION SUMMARY: {SYMBOLIC_PASSED} symbolic identities + {NUMERIC_PASSED} numerical checks passed ({dt:.2f} s)")
    print("=" * 78)


if __name__ == "__main__":
    main()
