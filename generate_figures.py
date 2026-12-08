#!/usr/bin/env python3
"""Generate 2 vector PDF figures for Paper 3:
  'Ghost Instabilities, Lorentzian Krein Obstructions, Unstable de Sitter
   Saddles, and Perturbed Black Holes in Logarithmic Entropic Gravity'

All plotted curves are computed from the analytical expressions and
high-precision de Sitter constants produced by verify_entropic_gravity_audit.py.
Run cleanly under: python3 -B -W error generate_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from verify_entropic_gravity_audit import compute_desitter_constants

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe palette (PRD / CQG aesthetic)
C_NAVY = "#1B3B6F"
C_TEAL = "#137A63"
C_AMBER = "#D97706"
C_CRIMSON = "#B8323A"
C_SLATE = "#475569"
C_PURPLE = "#6D28D9"
C_BG_LIGHT = "#F8FAFC"
C_BG_TEAL = "#E6F4F1"
C_BG_RED = "#FDECEC"
C_BG_NAVY = "#EBF2FA"
C_BG_AMBER = "#FEF3C7"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "cm",
            "font.size": 8.4,
            "axes.titlesize": 8.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.50,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", color="#CBD5E0", alpha=0.65, zorder=0)


def make_fig1(ds: dict[str, float]) -> None:
    """Figure 1: Tachyonic Spin-2 Ghost, Unique de Sitter Root & No-AdS, and Saddle Instability."""
    x_star = ds["x_star"]
    s_plus = ds["s_plus_over_H"]
    s_minus = ds["s_minus_over_H"]
    z_star = ds["z_star"]
    gn_h2 = ds["GN_Hstar_sq"]
    lam_eff = ds["beta_Lambda_eff"]
    lam_g = ds["beta_Lambda_G"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.50), constrained_layout=True)

    # --- Panel (a): Linearized Minkowski Dispersion & Tachyonic Spin-2 Ghost ---
    ax = axes[0]
    _clean_axes(ax)
    bp2 = np.linspace(-1.05, 1.55, 320)
    f_spin2 = 5.0 * bp2 - 6.0
    f_spin0 = 5.0 * bp2 + 3.0

    ax.axvspan(0.0, 1.60, color=C_BG_RED, alpha=0.45, zorder=0)
    ax.axhline(0.0, color=C_SLATE, lw=0.85, linestyle=":", zorder=1)
    ax.axvline(0.0, color=C_SLATE, lw=0.85, linestyle=":", zorder=1)
    ax.plot(bp2, f_spin2, color=C_CRIMSON, lw=2.0, label=r"Spin-2 TT: $5\beta p^2 - 6$", zorder=3)
    ax.plot(bp2, f_spin0, color=C_TEAL, lw=1.9, linestyle="--", label=r"Spin-0 scalar: $5\beta p^2 + 3$", zorder=3)

    ax.scatter([1.2], [0.0], s=68, color=C_CRIMSON, edgecolors="white", lw=1.0, zorder=5)
    ax.scatter([-0.6], [0.0], s=60, color=C_TEAL, edgecolors="white", lw=1.0, zorder=5)

    m2_mp = math.sqrt(6.0 / 5.0 * 48.0 * math.pi)
    m0_mp = math.sqrt(3.0 / 5.0 * 48.0 * math.pi)

    ax.annotate(
        r"Tachyonic ghost:" + "\n" + r"$m_2^2 = -6/(5\beta) < 0$" + "\n" + rf"($|m_2| \approx {m2_mp:.1f}\,M_P$)",
        xy=(1.2, 0.0),
        xytext=(0.50, -6.9),
        fontsize=6.25,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0, "connectionstyle": "arc3,rad=0.16"},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": C_BG_RED, "edgecolor": C_CRIMSON, "lw": 0.65},
    )
    ax.annotate(
        r"Scalaron:" + "\n" + r"$m_0^2 = +3/(5\beta)$" + "\n" + rf"($m_0 \approx {m0_mp:.1f}\,M_P$)",
        xy=(-0.6, 0.0),
        xytext=(-1.00, 3.1),
        fontsize=6.25,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0, "connectionstyle": "arc3,rad=-0.15"},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": C_BG_TEAL, "edgecolor": C_TEAL, "lw": 0.65},
    )
    ax.text(
        0.68, 8.25,
        r"Spacelike ($p^2 > 0$)" + "\n" + r"aux.\ $\det K = -\frac{5}{2}\beta^2 < 0$",
        ha="center", va="center", fontsize=6.1, color=C_CRIMSON,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": C_CRIMSON, "lw": 0.55},
    )
    ax.set_xlim(-1.05, 1.55)
    ax.set_ylim(-8.5, 9.8)
    ax.set_xlabel(r"Dimensionless momentum $\beta p^2$ ($p^2 = -m^2$)")
    ax.set_ylabel(r"Massive branch factor $D_s(\beta p^2)$")
    ax.set_title("(a) Full-Logarithm Spin-2 Ghost & Spin-0 Pole")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=6.2)

    # --- Panel (b): Vacuum de Sitter Equation F(x) = x L'(x) - 2 L(x) ---
    ax = axes[1]
    _clean_axes(ax)
    x_neg = np.linspace(-0.055, -1e-4, 150)
    x_pos = np.linspace(1e-4, 0.0792, 260)

    def _F_dS(x: np.ndarray) -> np.ndarray:
        L = -np.log(1.0 - 12.0 * x) - 4.0 * np.log(1.0 - 3.0 * x) - 6.0 * np.log(1.0 - 2.0 * x)
        xLp = 12.0 * x / (1.0 - 12.0 * x) + 12.0 * x / (1.0 - 3.0 * x) + 12.0 * x / (1.0 - 2.0 * x)
        return xLp - 2.0 * L

    ax.axvspan(-0.06, 0.0, color=C_BG_NAVY, alpha=0.45, zorder=0)
    ax.axhline(0.0, color=C_SLATE, lw=0.85, linestyle=":", zorder=1)
    ax.axvline(0.0, color=C_SLATE, lw=0.85, linestyle=":", zorder=1)
    ax.axvline(1.0 / 12.0, color=C_CRIMSON, lw=1.1, linestyle="--", alpha=0.85, zorder=2)

    ax.plot(x_neg, _F_dS(x_neg), color=C_NAVY, lw=2.0, label=r"AdS ($x < 0$): $F(x) > 0$", zorder=3)
    ax.plot(x_pos, _F_dS(x_pos), color=C_TEAL, lw=2.0, label=r"dS ($0 < x < \frac{1}{12}$): unique root", zorder=3)
    ax.scatter([0.0, x_star], [0.0, 0.0], s=[36, 70], color=[C_SLATE, C_CRIMSON], edgecolors="white", lw=0.9, zorder=5)

    ax.annotate(
        r"Unique dS root:" + "\n"
        + rf"$x_* = {x_star:.6f}$ ($84.3\%$ of $1/12$)" + "\n"
        + rf"$G_N H_*^2 = 48\pi x_* \approx {gn_h2:.2f}$",
        xy=(x_star, 0.0),
        xytext=(-0.008, 4.15),
        fontsize=6.1,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0, "connectionstyle": "arc3,rad=0.14"},
        bbox={"boxstyle": "round,pad=0.24", "facecolor": C_BG_RED, "edgecolor": C_CRIMSON, "lw": 0.65},
    )
    ax.text(
        -0.029, -2.55,
        "No AdS root\n" + r"($g'(y) > 0$)",
        ha="center", va="center", fontsize=6.4, color=C_NAVY, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": C_BG_NAVY, "edgecolor": C_NAVY, "lw": 0.6},
    )
    ax.text(0.0848, 7.6, r"$x=\frac{1}{12}$", ha="left", va="center", fontsize=6.3, color=C_CRIMSON, fontweight="bold")

    ax.set_xlim(-0.058, 0.104)
    ax.set_ylim(-3.8, 9.2)
    ax.set_xlabel(r"Dimensionless curvature $x = \beta H^2$")
    ax.set_ylabel(r"Vacuum fixed-point function $F(x)$")
    ax.set_title("(b) Unique de Sitter Root & No-AdS Proof")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=6.0)

    # --- Panel (c): Homogeneous de Sitter Saddle Instability ---
    ax = axes[2]
    _clean_axes(ax)
    tau = np.linspace(0.0, 3.0, 240)
    mode_plus = np.exp(s_plus * tau)
    mode_minus = np.exp(s_minus * tau)

    ax.semilogy(tau, mode_plus, color=C_CRIMSON, lw=2.1, label=rf"Unstable mode $e^{{+{s_plus:.4f} H_* t}}$", zorder=4)
    ax.semilogy(tau, mode_minus, color=C_NAVY, lw=1.8, linestyle="--", label=rf"Decaying mode $e^{{{s_minus:.4f} H_* t}}$", zorder=3)
    ax.axhline(1.0, color=C_SLATE, lw=0.8, linestyle=":", zorder=1)

    ax.annotate(
        rf"$s_+/H_* = +{s_plus:.4f} > 0$" + "\n"
        + rf"($z_* = {z_star:.4f},\; s_+ + s_- = -3H_*$)" + "\n"
        + rf"$\approx {math.exp(3.0 * s_plus):.1f}\times$ growth in $3$ $e$-folds",
        xy=(2.35, math.exp(s_plus * 2.35)),
        xytext=(1.12, 5.0e-2),
        fontsize=6.1,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0, "connectionstyle": "arc3,rad=0.16"},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": C_BG_RED, "edgecolor": C_CRIMSON, "lw": 0.65},
    )
    ax.text(
        0.74, 2.5e-4,
        rf"$\beta\Lambda_{{\mathrm{{eff}}}} = 3x_* = {lam_eff:.4f}$" + "\n"
        + rf"$\beta\Lambda_{{\mathcal{{G}}}}(x_*) = {lam_g:.4f}$" + "\n"
        + r"Late time: $\Lambda_{\mathcal{G}}/(3H_0^2) \approx 1.62\!\times\!10^{-123}$",
        ha="center", va="center", fontsize=5.85, color=C_NAVY,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": C_BG_NAVY, "edgecolor": C_NAVY, "lw": 0.6},
    )

    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(1.5e-5, 35.0)
    ax.set_xlabel(r"Cosmological $e$-folds $H_* t$")
    ax.set_ylabel(r"Normalized perturbation $|\delta H(t)/\delta H(0)|$")
    ax.set_title("(c) Dynamical Saddle Instability at $x_*$")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=6.2)

    fig.savefig(OUT_DIR / "fig1_ghost_krein_and_desitter.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(ds: dict[str, float]) -> None:
    """Figure 2: Perturbed Schwarzschild Black Hole, Normalization Dichotomy, & Unified UV Scale Map."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.50), constrained_layout=True)

    # --- Panel (a): Relative O(beta^2) Perturbed Schwarzschild Black Hole ---
    ax = axes[0]
    _clean_axes(ax)
    u = np.linspace(1.75, 4.6, 300)  # r / M
    dm_dim = (196.0 - 108.0 * u) / (9.0 * (u**6))
    phi_dim = -12.0 / (u**6)

    ax.axhline(0.0, color=C_SLATE, lw=0.8, linestyle=":", zorder=1)
    ax.axvline(2.0, color=C_AMBER, lw=1.15, linestyle="--", alpha=0.9, zorder=2)
    ax.axvspan(1.75, 2.0, color=C_BG_AMBER, alpha=0.45, zorder=0)

    ax.plot(u, dm_dim, color=C_NAVY, lw=2.0, label=r"Mass shift $\frac{M^3}{\beta^2}\delta m(r)$", zorder=4)
    ax.plot(u, phi_dim, color=C_CRIMSON, lw=1.9, linestyle="-.", label=r"Redshift $\frac{M^4}{\beta^2}\Phi(r) = -\frac{12}{(r/M)^6}$", zorder=3)

    dm_hor = (196.0 - 216.0) / (9.0 * 64.0)  # -5/144
    phi_hor = -12.0 / 64.0  # -3/16
    if abs(2.0 * dm_hor - (-5.0 / 72.0)) >= 1e-14:
        raise RuntimeError("Horizon shift check failed")
    ax.scatter([2.0, 2.0], [dm_hor, phi_hor], s=44, color=[C_NAVY, C_CRIMSON], edgecolors="white", lw=0.8, zorder=5)

    ax.annotate(
        r"Horizon ($r = 2M$):" + "\n"
        + r"$\delta r_H = -5\beta^2/(72 M^3) < 0$" + "\n"
        + r"$\delta T_H/T_H = +\beta^2/(72 M^4) > 0$",
        xy=(2.03, dm_hor - 0.006),
        xytext=(2.62, -0.20),
        va="center",
        ha="left",
        fontsize=6.2,
        color=C_NAVY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": C_BG_NAVY, "edgecolor": C_NAVY, "lw": 0.65},
    )
    ax.text(
        3.52, -0.355,
        r"Off-shell $r_{\mathrm{crit}} = (4\beta M)^{1/3}$" + "\n" + r"sits at $K = 3/\beta^2$ (super-Planck)",
        ha="center", va="center", fontsize=5.95, color=C_SLATE,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": C_BG_LIGHT, "edgecolor": C_SLATE, "lw": 0.55},
    )

    ax.set_xlim(1.75, 4.6)
    ax.set_ylim(-0.43, 0.14)
    ax.set_xlabel(r"Dimensionless radius $r / M$")
    ax.set_ylabel(r"Dimensionless $O(\beta^2)$ metric shift")
    ax.set_title(r"(a) Perturbed Schwarzschild Metric ($O(\beta^2)$)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=6.1)

    # --- Panel (b): Normalization Dichotomy & Vanishing Linear Term ---
    ax = axes[1]
    _clean_axes(ax)
    k_vals = np.linspace(-0.024, 0.024, 240)
    # 1) Unnormalized -ln det Q(k) on constant-curvature 4D fiber (eigenvalues 12k, 3k x4, 2k x6 -> slope +36)
    bianconi_4d = -np.log(1.0 - 12.0 * k_vals) - 4.0 * np.log(1.0 - 3.0 * k_vals) - 6.0 * np.log(1.0 - 2.0 * k_vals)
    # 2) Trace-corrected Bregman divergence D_ext(I_11 || Q(k)) = -ln det Q + Tr Q - 11 = bianconi_4d - 36 k >= 0
    d_ext = bianconi_4d - 36.0 * k_vals
    # 3) Explicit 2x2 decoupled block Schur mixing M(k) = [[1, 18k], [18k, 1]] -> -ln det(I - X(k)) = -ln(1 - (18k)^2)
    b_schur = 18.0
    schur_block = -np.log(1.0 - (b_schur * k_vals) ** 2)

    ax.axhline(0.0, color=C_SLATE, lw=0.8, linestyle=":", zorder=1)
    ax.axvline(0.0, color=C_SLATE, lw=0.8, linestyle=":", zorder=1)
    ax.plot(k_vals, bianconi_4d, color=C_AMBER, lw=1.9, label=r"Unnormalized $-\ln\det Q$ (slope $+36$)", zorder=3)
    ax.plot(k_vals, schur_block, color=C_CRIMSON, lw=2.0, label=r"Block Schur $-\ln(1-(18k)^2) = O(k^2)$", zorder=4)
    ax.plot(k_vals, d_ext, color=C_NAVY, lw=1.8, linestyle="--", label=r"Trace-corrected $D_{\mathrm{ext}}(I_{11}\Vert Q) = O(k^2)$", zorder=3)

    ax.scatter([0.0], [0.0], s=42, color=C_CRIMSON, zorder=5)
    ax.annotate(
        r"Smooth minimum at $k=0$:" + "\n" + r"$\partial_k|_0 = 0$ (no linear $R$)",
        xy=(0.0, 0.025),
        xytext=(-0.0115, 0.44),
        fontsize=6.15,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": C_BG_RED, "edgecolor": C_CRIMSON, "lw": 0.6},
    )
    ax.text(
        0.0115, -0.58,
        r"Away from $\rho=\sigma$ ($R>2\Lambda_0$):" + "\n"
        + r"$D(\rho\Vert\sigma(R))=a(R-2\Lambda_0)$" + "\n(existence remark)",
        ha="center", va="center", fontsize=6.0, color=C_TEAL,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": C_BG_TEAL, "edgecolor": C_TEAL, "lw": 0.6},
    )

    ax.set_xlim(-0.025, 0.025)
    ax.set_ylim(-0.92, 1.25)
    ax.set_xlabel(r"Curvature parameter $k = \beta H^2$")
    ax.set_ylabel(r"Lagrangian / divergence density")
    ax.set_title("(b) Normalization Dichotomy at $k = 0$")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E0", fontsize=5.7)

    # --- Panel (c): Unified UV Scale Map (All Pathologies Live at beta*R ~ 1 Above M_P) ---
    ax = axes[2]
    _clean_axes(ax)
    h_star_mp = math.sqrt(ds["GN_Hstar_sq"])
    m0_mp = math.sqrt(3.0 / 5.0 * 48.0 * math.pi)
    m2_mp = math.sqrt(6.0 / 5.0 * 48.0 * math.pi)
    kcrit_mp = (3.0 ** 0.25) * math.sqrt(48.0 * math.pi)

    labels = [
        "dS saddle\n$H_*$",
        "Scalaron\n$m_0$",
        "Spin-2 ghost\n$|m_2|$",
        "Schw. log\n$K_{\\mathrm{crit}}^{1/4}$",
    ]
    vals = [h_star_mp, m0_mp, m2_mp, kcrit_mp]
    cols = [C_AMBER, C_TEAL, C_CRIMSON, C_PURPLE]
    y_pos = np.arange(len(labels))

    ax.axvspan(0.0, 1.0, color=C_BG_TEAL, alpha=0.45, zorder=0)
    ax.axvline(1.0, color=C_NAVY, lw=1.35, linestyle="--", zorder=2)
    bars = ax.barh(y_pos, vals, height=0.56, color=cols, edgecolor="#1E293B", lw=0.65, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.35, bar.get_y() + bar.get_height() / 2.0, rf"${val:.2f}\,M_P$", va="center", ha="left", fontsize=6.5, fontweight="bold", color="#1E293B")

    ax.annotate(
        r"$M_P = G_N^{-1/2}$" + "\n" + r"($G_N = 48\pi\beta$)" + "\n" + r"EFT: $E \ll M_P$",
        xy=(1.02, 0.55),
        xytext=(11.2, 0.12),
        fontsize=6.0, color=C_NAVY, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.9, "connectionstyle": "arc3,rad=0.10"},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": C_BG_NAVY, "edgecolor": C_NAVY, "lw": 0.55},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xlim(0.0, 21.8)
    ax.set_ylim(-0.55, 3.65)
    ax.set_xlabel(r"Characteristic energy scale in Planck units ($M_P$)")
    ax.set_title(r"(c) All Pathologies Sit Above $M_P$ ($\beta\mathcal{R}\sim 1$)")

    fig.savefig(OUT_DIR / "fig2_black_hole_and_parity_wall.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    ds = compute_desitter_constants()
    make_fig1(ds)
    make_fig2(ds)
    print(f"Successfully generated both vector PDF figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
