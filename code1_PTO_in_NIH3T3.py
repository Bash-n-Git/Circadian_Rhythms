"""
=============================================================================
CODE 1 — KaiABC Post-Translational Oscillator Expressed in
         NIH 3T3 Mouse Fibroblasts (Mus musculus)
=============================================================================
BIOLOGICAL CONTEXT
──────────────────
Chen et al. (2015) Science Advances demonstrated that the KaiABC PTO is
transplantable to E. coli. This script models what happens when you push
further: expressing the same three proteins (KaiA, KaiB, KaiC from
Synechococcus elongatus PCC 7942) inside NIH 3T3 mouse fibroblasts — the
canonical cell line for mammalian circadian studies (Balsalobre et al. 1998).

WHY NIH 3T3?
────────────
NIH 3T3 mouse fibroblasts were chosen because:
 • They are the reference cell for mammalian circadian biology
   (serum-shock synchronisation: Balsalobre et al. Nature 1998).
 • Schwanhäusser et al. (2011) Nature measured genome-wide protein and mRNA
   half-lives specifically in these cells — giving us cited parameter values.
 • They have an intact, running TTFL clock, making them the most relevant
   host for testing orthogonal (PTO-based) clock compatibility.
 • Doubling time is well-characterised: ~18 h under standard culture.

PARAMETER RATIONALE (all cited below in the parameter block)
──────────────────────────────────────────────────────────────
1. TEMPERATURE: cyanobacteria optimal = 30°C; NIH 3T3 = 37°C
   KaiC ATPase is temperature-compensated (Q10 ≈ 1.1; Terauchi et al. 2007
   PNAS). Temperature correction factor = Q10^(ΔT/10) = 1.1^0.7 ≈ 1.067.
   Applied to phosphorylation rates k1, k2 and synthesis v.

2. PROTEIN DEGRADATION: two components
   a) Proteasomal:
      Schwanhäusser et al. (2011) Nature 473:337 reported median protein
      half-life in NIH 3T3 = 46 h across >5000 proteins. KaiC is a highly
      structured hexameric ATPase with no PEST sequences or disordered
      termini — it maps to the long-lived protein class (t½ ≈ 30 h by
      analogy to structured cytoplasmic proteins in that dataset).
      d_prot = ln(2) / 30 h ≈ 0.023 h⁻¹.
   b) Dilution from cell division:
      NIH 3T3 doubling time ≈ 18 h (Balsalobre et al. 1998 Nature;
      also standard ATCC data for NIH 3T3 line).
      d_div = ln(2) / 18 ≈ 0.039 h⁻¹.
   TOTAL effective degradation in NIH 3T3:
      Δd = d_prot + Δd_division = 0.023 + (0.039 - 0.029) = 0.033 h⁻¹
      added on top of the cyanobacterial baseline d.
   [Cyanobacterial dilution: ln(2)/24 ≈ 0.029 h⁻¹, ~24 h doubling,
    Woelfle & Johnson 2004; KaiC proteolysis negligible, Xu et al. 2003.]

3. KaiA/KaiB — ORTHOGONALITY ADVANTAGE
   Mammals have no endogenous homologs of KaiA, KaiB, or KaiC (confirmed
   by sequence homology: Liao et al. Nature 2025 identified RUVBL2 as a
   clock component, but it is not a KaiC homolog). KaiABC would function
   as a fully orthogonal oscillator — no host-protein interference.

4. ATP CONCENTRATION
   NIH 3T3: [ATP] ≈ 1–5 mM (Gribble et al. 2000; Bhattacharjee 2014).
   Cyanobacterial in vitro reconstitution: 1 mM ATP (Nakajima et al. 2005).
   No significant correction needed; KaiC ATPase rate is not ATP-limited
   in this range (Terauchi et al. 2007 PNAS).

5. EXPERIMENTAL SCENARIOS MODELLED
   A. Native cyano context (30°C, 24 h division): baseline reference
   B. NIH 3T3 standard (37°C, 18 h division, proteasome active)
   C. NIH 3T3 + MG-132 (proteasome inhibitor, 10 µM): d_prot → 0
      This is an experimentally feasible manipulation to test if KaiABC
      can oscillate when proteasome is blocked (Li et al. 2010 Mol Cell).
   D. Parameter sweep: d_total vs oscillatory status (transplantability map)

REFERENCES (cited in comments below)
──────────────────────────────────────
[1] Nakajima M et al. (2005) Science 308:414. KaiABC in vitro reconstitution.
[2] Chen AH et al. (2015) Sci Adv 1:e1500358. KaiABC transplanted to E. coli.
[3] Balsalobre A et al. (1998) Cell 93:929. NIH 3T3 serum-shock circadian.
[4] Schwanhäusser B et al. (2011) Nature 473:337. Protein half-lives in NIH3T3.
[5] Terauchi K et al. (2007) PNAS 104:16377. KaiC ATPase, temperature Q10.
[6] Woelfle MA & Johnson CH (2004) Curr Biol 14:1481. Cyano growth rate.
[7] Xu Y et al. (2003) EMBO J 22:2117. KaiC stability in cyanobacteria.
[8] O'Neill JS & Reddy AB (2011) Nature 469:498. PTO in human RBCs.
[9] Edgar RS et al. (2012) Nature 485:459. Peroxiredoxin PTO universal.
[10] Li X et al. (2010) Mol Cell 37:279. Proteasome inhibitor + clock.
[11] Liao M et al. (2025) Nature 642:165. RUVBL2 as eukaryotic clock component.
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.framealpha": 0.75,
    "figure.facecolor": "white", "axes.facecolor": "#f9f9f9",
    "grid.color": "white", "grid.linewidth": 1.0,
})

OUT = "/mnt/user-data/outputs"

# ── colour scheme ──────────────────────────────────────────────────────────
COL_CYANO = "#00695C"   # dark teal  = cyanobacterial native
COL_3T3   = "#E53935"   # red        = NIH 3T3 standard
COL_MG132 = "#7B1FA2"   # purple     = NIH 3T3 + MG-132
COL_P2    = "#FF6F00"   # amber      = P2 readout

# =============================================================================
# ODE: 3-variable Goodwin-type KaiABC PTO
# =============================================================================

def pto(t, y, v, n, d, k1, k2, K):
    """
    KaiABC post-translational oscillator (3-variable Goodwin cascade).

    Variables:
      U  = KaiC unphosphorylated / low-phospho (activated by free KaiA)
      P1 = KaiC intermediate phosphorylation (pS431)
      P2 = KaiC fully phosphorylated (pS431+pT432); sequesters KaiA via KaiB

    ODEs:
      dU/dt  = v / (1 + (P2/K)^n) - d·U      [Hill repression by P2]
      dP1/dt = k1·U  - d·P1                  [KaiA-driven phosphorylation]
      dP2/dt = k2·P1 - d·P2                  [full phosphorylation]

    The Hill term v/(1+(P2/K)^n) captures KaiB binding to pSpT-KaiC,
    sequestering KaiA and reducing phosphorylation input — the core
    negative feedback of the PTO (Rust et al. 2007 Science).
    """
    U, P1, P2 = max(y[0], 0.0), max(y[1], 0.0), max(y[2], 0.0)
    dU  = v / (1.0 + (P2 / K)**n) - d * U
    dP1 = k1 * U  - d * P1
    dP2 = k2 * P1 - d * P2
    return [dU, dP1, dP2]

def run(params, y0=[0.5,0.5,0.5], T=600, N=15000):
    sol = solve_ivp(
        lambda t, y: pto(t, y, **params),
        (0, T), y0, method="LSODA",
        t_eval=np.linspace(0, T, N),
        rtol=1e-9, atol=1e-11, max_step=0.5
    )
    return sol.t, sol.y

def oscillation(t, sig, t0=300):
    m = t >= t0; s = sig[m]; ts = t[m]
    rng = np.max(s) - np.min(s)
    if rng < 1e-5: return np.nan, np.nan, False
    pk, _ = find_peaks(s, height=0.05*rng+np.min(s), distance=15)
    tr, _ = find_peaks(-s, height=-0.05*rng-np.max(s), distance=15)
    if len(pk) < 5: return np.nan, np.nan, False
    T = float(np.nanmean(np.diff(ts[pk])))
    A = float(np.mean(s[pk]) - (np.mean(s[tr]) if len(tr)>=2 else np.min(s)))
    return T, A, A > 0.03*np.max(np.abs(s))

# =============================================================================
# PARAMETER SETS (all values cited above in module docstring)
# =============================================================================

# ── Cyanobacterial baseline (30°C, S. elongatus PCC 7942) ─────────────────
# d = 0.15 h⁻¹ is the effective phosphostate cycling + degradation parameter
# tuned to give ~24 h period in the Goodwin model. Its biological components:
#   d_div_cyano  = ln(2)/24 ≈ 0.029 h⁻¹  [Woelfle & Johnson 2004, Ref 6]
#   d_deg_cyano  ≈ 0.001-0.005 h⁻¹        [KaiC very stable, Xu 2003, Ref 7]
#   d_cycling    ≈ 0.12 h⁻¹               [phosphorylation state transitions]
# n = 8: Hill cooperativity of KaiB-KaiA sequestration (hexameric KaiC,
#   cooperative KaiB binding; Chang et al. 2015 Science).
# K = 1.0, k1 = k2 = 1.0: normalized rate constants.
CYANO = dict(v=1.0, n=8, d=0.15, k1=1.0, k2=1.0, K=1.0)

# ── Temperature correction (30°C → 37°C) ──────────────────────────────────
# KaiC ATPase Q10 ≈ 1.1 (temperature-compensated), Terauchi et al. 2007 [5].
# Factor = Q10^(ΔT/10) = 1.1^(7/10) ≈ 1.067
# Applied to v, k1, k2 (synthesis and phosphorylation rates).
# NOTE: d is NOT temperature-corrected for the phosphorylation cycling
# component because KaiC is temperature-compensated; only the additional
# mammalian degradation terms (below) are added.
Q10_FACTOR = 1.1 ** (7.0 / 10.0)  # ≈ 1.067

# ── Additional degradation in NIH 3T3 ─────────────────────────────────────
# Two additive contributions to increased protein removal rate:
#
# 1. Proteasomal degradation:
#    Schwanhäusser 2011 [4]: median protein t½ in NIH 3T3 = 46 h.
#    KaiC is a highly ordered, non-disordered hexameric protein with no PEST
#    motifs (UniProt Q79PF2). Structured proteins degrade more slowly
#    (Tompa 2014 Cell Reports [Fig 2]). Conservative estimate: t½ = 30 h.
#    d_prot = ln(2)/30 ≈ 0.023 h⁻¹
D_PROT_3T3       = np.log(2) / 30.0   # 0.023 h⁻¹ [Schwanhäusser 2011, Ref 4]

# 2. Increased dilution from cell division:
#    NIH 3T3 doubling time ≈ 18 h [Balsalobre 1998, Ref 3; ATCC CRL-1658].
#    Cyanobacteria doubling ≈ 24 h [Woelfle 2004, Ref 6].
#    Δd_div = ln(2)/18 - ln(2)/24 ≈ 0.038 - 0.029 = 0.009 h⁻¹
D_DIV_3T3        = np.log(2) / 18.0   # 0.038 h⁻¹ [Balsalobre 1998, Ref 3]
D_DIV_CYANO      = np.log(2) / 24.0   # 0.029 h⁻¹ [Woelfle 2004, Ref 6]
DELTA_D_DIV      = D_DIV_3T3 - D_DIV_CYANO  # 0.009 h⁻¹

# ── NIH 3T3 standard scenario (Scenario B) ────────────────────────────────
D_NIH3T3 = CYANO["d"] + D_PROT_3T3 + DELTA_D_DIV   # ≈ 0.182 h⁻¹
NIH3T3 = dict(
    v  = CYANO["v"]  * Q10_FACTOR,   # ≈ 1.067 [Terauchi 2007, Ref 5]
    n  = CYANO["n"],                  # Hill cooperativity unchanged
    d  = D_NIH3T3,                   # ≈ 0.182 h⁻¹ (see above)
    k1 = CYANO["k1"] * Q10_FACTOR,   # ≈ 1.067 [Terauchi 2007, Ref 5]
    k2 = CYANO["k2"] * Q10_FACTOR,   # ≈ 1.067
    K  = CYANO["K"],                  # threshold unchanged
)

# ── NIH 3T3 + MG-132 (Scenario C) ─────────────────────────────────────────
# MG-132 (10 µM) inhibits 26S proteasome in NIH 3T3 cells [Li 2010, Ref 10].
# This removes d_prot, leaving only dilution from division.
# Used in clock experiments: Yoo et al. 2004 Cell; Ye et al. 2018 Mol Cell.
D_MG132 = CYANO["d"] + DELTA_D_DIV   # ≈ 0.159 h⁻¹
NIH3T3_MG132 = dict(NIH3T3, d=D_MG132)

print("=" * 65)
print("  CODE 1: KaiABC PTO in NIH 3T3 Mouse Fibroblasts")
print("=" * 65)
print(f"\n  Temperature correction factor (30→37°C, Q10=1.1): {Q10_FACTOR:.4f}")
print(f"\n  Effective degradation rates:")
print(f"    Cyanobacterial d          = {CYANO['d']:.4f} h⁻¹ (t½_eff ≈ {np.log(2)/CYANO['d']:.1f} h)")
print(f"    Δd proteasomal (NIH 3T3)  = {D_PROT_3T3:.4f} h⁻¹ (t½ ≈ 30 h assumed)")
print(f"    Δd division (18 vs 24 h)  = {DELTA_D_DIV:.4f} h⁻¹")
print(f"    NIH 3T3 standard d        = {D_NIH3T3:.4f} h⁻¹ (t½_eff ≈ {np.log(2)/D_NIH3T3:.1f} h)")
print(f"    NIH 3T3 + MG-132 d        = {D_MG132:.4f} h⁻¹ (t½_eff ≈ {np.log(2)/D_MG132:.1f} h)")

# =============================================================================
# RUN SIMULATIONS
# =============================================================================

print("\n  Running simulations ...")

t_cy, y_cy     = run(CYANO)
t_m,  y_m      = run(NIH3T3)
t_mg, y_mg     = run(NIH3T3_MG132)

P_cy, A_cy, O_cy = oscillation(t_cy, y_cy[2])
P_m,  A_m,  O_m  = oscillation(t_m,  y_m[2])
P_mg, A_mg, O_mg = oscillation(t_mg, y_mg[2])

print(f"\n  Oscillation summary (readout: fully phosphorylated KaiC, P2):")
print(f"  {'Scenario':<30} {'Period (h)':>10} {'Amplitude':>10} {'Osc?':>6}")
print(f"  {'-'*60}")
def fmtv(x): return f"{x:.2f}" if not np.isnan(x) else "N/A"
print(f"  {'Cyanobacteria (30°C, 24h div)':<30} {fmtv(P_cy):>10} {fmtv(A_cy):>10} {str(O_cy):>6}")
print(f"  {'NIH 3T3 (37°C, 18h div)':<30} {fmtv(P_m):>10}  {fmtv(A_m):>10} {str(O_m):>6}")
print(f"  {'NIH 3T3 + MG-132':<30} {fmtv(P_mg):>10}  {fmtv(A_mg):>10} {str(O_mg):>6}")

# =============================================================================
# FIGURE 1: Time series comparison (all 3 scenarios)
# =============================================================================

T0 = 480.0   # plot last 120 h

def wnd(t, y, row, t0=T0):
    m = t >= t0; return t[m] - t0, y[row, m]

fig1, axes = plt.subplots(2, 3, figsize=(16, 10))
fig1.suptitle(
    "Figure 1 — KaiABC PTO: Native Cyanobacteria vs NIH 3T3 Mouse Fibroblasts\n"
    "(top: time series  |  bottom: phase portraits; P2 = fully phosphorylated KaiC)",
    fontsize=12, fontweight="bold", y=0.995)

scenarios = [
    (t_cy, y_cy, CYANO,       COL_CYANO, "Cyanobacteria (native, 30°C)\nd=0.15 h⁻¹, t_div=24 h"),
    (t_m,  y_m,  NIH3T3,      COL_3T3,   "NIH 3T3 (37°C, 18 h division)\nd=0.182 h⁻¹"),
    (t_mg, y_mg, NIH3T3_MG132,COL_MG132, "NIH 3T3 + MG-132 (proteasome off)\nd=0.159 h⁻¹"),
]

for col_idx, (t_s, y_s, params, col, title) in enumerate(scenarios):
    tw, P2w = wnd(t_s, y_s, 2)
    _,  Uw  = wnd(t_s, y_s, 0)
    _,  P1w = wnd(t_s, y_s, 1)

    per, amp, osc = oscillation(t_s, y_s[2])

    # Time series
    ax = axes[0, col_idx]
    ax.plot(tw, Uw,  color="#80CBC4", lw=1.5, ls="--", label="U (unphospho)", alpha=0.8)
    ax.plot(tw, P1w, color="#FFB74D", lw=1.5, ls=":",  label="P1 (pS431)",    alpha=0.8)
    ax.plot(tw, P2w, color=col,       lw=2.5,           label="P2 (pS+pT)",  alpha=0.95)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Time (h from 480 h)"); ax.set_ylabel("Rel. conc.")
    ax.legend(fontsize=7.5); ax.grid(True)
    lbl = f"T={per:.1f} h" if osc else "No oscillation / Damped"
    ax.text(0.98, 0.97, lbl, transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.9))

    # Phase portrait (U vs P2), coloured by time
    ax = axes[1, col_idx]
    m_pp = t_s >= 300
    sc = ax.scatter(y_s[0, m_pp], y_s[2, m_pp], c=t_s[m_pp],
                    cmap="viridis", s=1.5, alpha=0.7)
    fig1.colorbar(sc, ax=ax, label="Time (h)", pad=0.02)
    ax.set_xlabel("U (unphosphorylated KaiC)")
    ax.set_ylabel("P2 (fully phosphorylated KaiC)")
    ax.set_title(f"Phase portrait — {title.split(chr(10))[0]}", fontsize=9)
    ax.grid(True)

plt.tight_layout()
fig1.savefig(f"{OUT}/C1_fig1_PTO_timeseries_NIH3T3.png", bbox_inches="tight")
plt.close(fig1)
print("\n  [OK] C1 Fig 1 saved")

# =============================================================================
# FIGURE 2: Transplantability map — d_total vs period and amplitude
# =============================================================================

print("  Running transplantability sweep ...")

# Sweep effective d from cyanobacterial to hypothetical high-turnover mammalian
# Annotate: cyanobacteria, NIH 3T3, NIH 3T3+MG132 positions
d_vals = np.linspace(0.05, 0.40, 35)
periods, amps, oscs = [], [], []

for dv in d_vals:
    p = dict(CYANO, d=dv,
             v=CYANO["v"]*Q10_FACTOR,
             k1=CYANO["k1"]*Q10_FACTOR,
             k2=CYANO["k2"]*Q10_FACTOR)
    t, y = run(p)
    per, amp, osc = oscillation(t, y[2])
    periods.append(per); amps.append(amp); oscs.append(osc)

periods = np.array(periods); amps = np.array(amps); oscs = np.array(oscs, dtype=bool)

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle(
    "Figure 2 — Transplantability Map: Oscillatory Window vs Effective Protein Removal Rate\n"
    "(n=8, Q10-corrected rates; x-axis spans cyanobacteria → high-turnover mammalian cell)",
    fontsize=11, fontweight="bold")

def vline_annotate(ax, xval, label, col, yrel=0.88):
    ax.axvline(xval, ls="--", color=col, lw=1.8, alpha=0.85)
    ax.text(xval+0.002, ax.get_ylim()[0] + yrel*(ax.get_ylim()[1]-ax.get_ylim()[0]),
            label, color=col, fontsize=8.5, rotation=90, va="top")

for ax, ydata, ylabel, title in [
    (ax2a, periods, "Period (h)", "Period vs effective degradation rate d"),
    (ax2b, amps,    "Amplitude (a.u.)", "Amplitude vs effective degradation rate d"),
]:
    osc_m = oscs; no_m = ~oscs
    if np.any(osc_m):
        ax.plot(d_vals[osc_m], ydata[osc_m], color=COL_P2, lw=2.5, zorder=3)
        ax.scatter(d_vals[osc_m], ydata[osc_m], color=COL_P2, s=45, zorder=4)
    if np.any(no_m):
        ax.scatter(d_vals[no_m], np.zeros(no_m.sum()), color="lightgrey",
                   s=45, marker="x", zorder=3, label="No oscillation")
    ax.set_xlabel("Effective degradation rate d (h⁻¹)")
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True)

# Draw all axes fresh so ylim is set
for ax in (ax2a, ax2b): ax.relim(); ax.autoscale_view()

for ax, ydata in [(ax2a, periods), (ax2b, amps)]:
    vline_annotate(ax, CYANO["d"],  "Cyanobacteria\n(30°C baseline)", COL_CYANO, 0.80)
    vline_annotate(ax, D_MG132,     "NIH 3T3\n+MG-132",  COL_MG132,  0.65)
    vline_annotate(ax, D_NIH3T3,    "NIH 3T3\nstandard", COL_3T3,    0.50)

# Shade the oscillatory window
osc_range = d_vals[oscs]
if len(osc_range) >= 2:
    ax2a.axvspan(osc_range[0], osc_range[-1], alpha=0.10, color=COL_P2, label="Oscillatory window")
    ax2b.axvspan(osc_range[0], osc_range[-1], alpha=0.10, color=COL_P2, label="Oscillatory window")

for ax in (ax2a, ax2b):
    ax.legend(fontsize=8.5)

plt.tight_layout()
fig2.savefig(f"{OUT}/C1_fig2_transplantability_map.png", bbox_inches="tight")
plt.close(fig2)
print("  [OK] C1 Fig 2 saved")

# =============================================================================
# FIGURE 3: Hill cooperativity rescue analysis
# =============================================================================

print("  Running Hill cooperativity rescue analysis ...")

# Can higher n (more cooperative KaiB binding) rescue oscillations
# if protein turnover is even faster? Relevant if KaiC is engineered
# or if a stronger degron is used.

n_vals = np.arange(4, 16, 1)
d_rescue_vals = np.linspace(0.10, 0.50, 30)

heat = np.full((len(d_rescue_vals), len(n_vals)), np.nan)
for j, nv in enumerate(n_vals):
    for i, dv in enumerate(d_rescue_vals):
        p = dict(CYANO, n=nv, d=dv,
                 v=CYANO["v"]*Q10_FACTOR,
                 k1=CYANO["k1"]*Q10_FACTOR,
                 k2=CYANO["k2"]*Q10_FACTOR)
        t, y = run(p)
        _, amp, osc = oscillation(t, y[2])
        heat[i, j] = amp if osc else 0.0

cmap_g = LinearSegmentedColormap.from_list("g_c", ["#f5f5f5", "#80CBC4", COL_CYANO])
fig3, ax3 = plt.subplots(figsize=(10, 7))
im = ax3.imshow(heat, origin="lower", aspect="auto",
                extent=[n_vals[0]-0.5, n_vals[-1]+0.5,
                        d_rescue_vals[0], d_rescue_vals[-1]],
                cmap=cmap_g, interpolation="bilinear")
fig3.colorbar(im, ax=ax3, label="P2 Amplitude (a.u.)")
ax3.set_xlabel("Hill cooperativity n (KaiB sequestration)")
ax3.set_ylabel("Effective degradation rate d (h⁻¹)")
ax3.set_title(
    "Figure 3 — Oscillatory Landscape: n vs d for KaiABC PTO in NIH 3T3 Context\n"
    "White = no oscillation; coloured = oscillatory amplitude",
    fontsize=10)
# Mark the three scenarios
for (nv, dv, col, lbl) in [
    (CYANO["n"], CYANO["d"],  COL_CYANO, "Cyanobacteria"),
    (NIH3T3["n"], D_NIH3T3,  COL_3T3,   "NIH 3T3"),
    (NIH3T3_MG132["n"], D_MG132, COL_MG132, "+MG-132"),
]:
    ax3.scatter(nv, dv, s=160, color=col, edgecolors="black", zorder=5, label=lbl)
ax3.legend(fontsize=9)
ax3.axhline(D_NIH3T3, ls="--", color=COL_3T3, lw=1.5, alpha=0.6)
ax3.axhline(D_MG132,  ls="--", color=COL_MG132, lw=1.5, alpha=0.6)
plt.tight_layout()
fig3.savefig(f"{OUT}/C1_fig3_hill_rescue_heatmap.png", bbox_inches="tight")
plt.close(fig3)
print("  [OK] C1 Fig 3 saved")

# =============================================================================
# FIGURE 4: Summary annotation figure
# =============================================================================

fig4, ax4 = plt.subplots(figsize=(13, 5))
ax4.axis("off")
fig4.suptitle(
    "Figure 4 — Parameter Table: KaiABC PTO in Cyanobacteria vs NIH 3T3 Mouse Fibroblasts",
    fontsize=12, fontweight="bold", y=0.96)

col_labels = ["Parameter", "Symbol", "Cyanobacteria\n(S. elongatus, 30°C)", 
              "NIH 3T3\n(37°C, standard)", "NIH 3T3\n+MG-132", "Citation"]
table_data = [
    ["Temperature",             "T (°C)",   "30",     "37",     "37",     "ATCC"],
    ["Q10 correction factor",   "Q10^(ΔT/10)", "1.000","1.067","1.067","Terauchi 2007 [5]"],
    ["Synthesis rate",          "v",        "1.000",  "1.067",  "1.067",  "scaled by Q10"],
    ["Phosphorylation rate",    "k1 = k2",  "1.000",  "1.067",  "1.067",  "Terauchi 2007 [5]"],
    ["KaiC t½ (cyto, protein)", "t½_prot",  ">24 h",  "~30 h",  ">100 h", "Xu 2003 [7]; Schwanhäusser 2011 [4]"],
    ["Protein deg. rate",       "d_prot",   "~0.001", "0.023",  "~0.000", "Schwanhäusser 2011 [4]"],
    ["Cell div. doubling",      "t_div",    "~24 h",  "~18 h",  "~18 h",  "Woelfle 2004 [6]; Balsalobre 1998 [3]"],
    ["Div. dilution rate",      "d_div",    "0.029",  "0.039",  "0.039",  "ln(2)/t_div"],
    ["Total eff. degradation",  "d_total",  "0.150",  "0.182",  "0.159",  "model parameter"],
    ["Hill cooperativity",      "n",        "8",      "8",      "8",      "Chang 2015 Science"],
    ["Baseline period",         "T (h)",    fmtv(P_cy), fmtv(P_m), fmtv(P_mg), "this model"],
    ["Oscillatory?",            "—",        str(O_cy), str(O_m), str(O_mg), "this model"],
]

tbl = ax4.table(cellText=table_data, colLabels=col_labels,
                cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
for j in range(len(col_labels)):
    tbl[(0, j)].set_facecolor("#263238")
    tbl[(0, j)].set_text_props(color="white", fontweight="bold")
for i in range(1, len(table_data)+1):
    fc = "#E8F5E9" if i % 2 == 0 else "#FAFAFA"
    for j in range(len(col_labels)):
        tbl[(i, j)].set_facecolor(fc)

plt.tight_layout()
fig4.savefig(f"{OUT}/C1_fig4_parameter_table.png", bbox_inches="tight")
plt.close(fig4)
print("  [OK] C1 Fig 4 saved")

print("\n" + "=" * 65)
print("  CODE 1 COMPLETE")
print("  Output: C1_fig1_PTO_timeseries_NIH3T3.png")
print("          C1_fig2_transplantability_map.png")
print("          C1_fig3_hill_rescue_heatmap.png")
print("          C1_fig4_parameter_table.png")
print("=" * 65)
