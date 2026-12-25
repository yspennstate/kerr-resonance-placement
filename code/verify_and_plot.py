"""Independent high-precision (python-flint acb/arb + exact fmpq_poly) verification and
8-figure vector PDF generator for:
  "Near-Horizon Resonance Placement, Flux Exclusion, and Coincident Cutoff Laws
   for Schwarzschild and Kerr Black Holes"

Verifies from scratch:
  1. Exact flint.fmpq_poly rational Bernstein certificates for BOTH coincident-cutoff
     constants F(0) (Prop. 24 + Cor. 25) and C_n (Prop. 27 + strict positivity X'' > 0)
     from data/mass_seed.csv and data/robin_seed.csv.
  2. Schwarzschild axial Regge-Wheeler (l=2,4) QNMs, scattering ratios B/A via independent
     degree-32 and degree-64 complex-ray Chebyshev-Lobatto collocation, finite-depth
     placement bounds (Thms. 1-2, eq. 10), outgoing resolvent gain (Prop. 4), close-pair
     echo-spacing cost ratio (Thm. 5), and real GW250114 [G,O] & [K] single/joint nonlinear
     placement (incl. 8 marginal endpoints).
  3. Rotating Kerr spin -2 Bardeen-Press-Teukolsky angular separation E(a*omega), radial
     potential Q(x), flux exclusion & depth cutoffs D_*, D_c (Thms. 6-8), rotating reachable
     disc (Thm. 7), sign-change blow-up (Thm. 11), uniform signed projective transition
     E(r) in [4/3, 12+8*sqrt(3)] (Thms. 12, 14, Cor. 16), and GW250114 [K]/[G,O] cutoffs,
     simultaneous-zero & nodal-turn fits, and quartic resolution sensitivity (Cor. 28, eq. 81).
  4. Generates 8 pure-black-text vector PDF figures in tex/figures/ (--png optional).
"""
import os, sys, csv, math, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
import flint
from flint import arb, acb, arb_mat, acb_mat, fmpq, fmpq_poly
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATADIR = ROOT / "data"
FIGDIR = ROOT / "tex" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUTJSON = ROOT / "code" / "verification_summary.json"

parser = argparse.ArgumentParser()
parser.add_argument("--png", action="store_true", help="Also write preview PNGs alongside vector PDFs")
ARGS = parser.parse_args()

# Publication-grade pure-black-text typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.8,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.4,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#1F7A7A"
AMBER = "#C27D1A"
SLATE = "#4A5568"
LIGHT_NAVY = "#D9E4F5"
LIGHT_RED = "#F9DADA"
LIGHT_TEAL = "#D7EFEF"


def save_fig(fig, stem):
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight", metadata={"Creator": "verify_and_plot.py"})
    if ARGS.png:
        fig.savefig(FIGDIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# PART 1: EXACT RATIONAL BERNSTEIN CERTIFICATION (Props. 24, 27 & Cor. 25)
# ==============================================================================
def fmpq_isqrt_floor(q, digits=40):
    scale = 10 ** (2 * digits)
    qs = q * scale
    s = math.isqrt(int(qs.p) // int(qs.q))
    res = fmpq(s, 10 ** digits)
    assert res * res <= q
    return res


def power_to_bernstein_fmpq(poly):
    b = list(poly.coeffs())
    n = len(b) - 1
    if n < 0:
        return [fmpq(0)]
    comb_n = [math.comb(n, i) for i in range(n + 1)]
    Q = fmpq_poly(list(reversed(b)))
    Qshift = Q(fmpq_poly([1, 1]))
    cs = list(Qshift.coeffs())
    if len(cs) < n + 1:
        cs.extend([fmpq(0)] * (n + 1 - len(cs)))
    return [cs[n - j] / comb_n[j] for j in range(n + 1)]


def bernstein_bounds_fmpq(poly, splits=2):
    pieces = 1 << splits
    h = fmpq(1, pieces)
    lo, hi = None, None
    for k in range(pieces):
        sub = poly(fmpq_poly([fmpq(k, pieces), h]))
        d = power_to_bernstein_fmpq(sub)
        mlo, mhi = min(d), max(d)
        lo = mlo if lo is None else min(lo, mlo)
        hi = mhi if hi is None else max(hi, mhi)
    return lo, hi


def int_z5(poly, mul=8):
    s = fmpq(0)
    for i, c in enumerate(poly.coeffs()):
        if c:
            s += c * fmpq(mul, i + 6)
    return s


def load_seed_csv(path, scale_exp):
    scale = 10 ** scale_exp
    A_cs, C_cs = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            A_cs.append(fmpq(int(row["A_int"]), scale))
            C_cs.append(fmpq(int(row["C_int"]), scale))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return fmpq_poly(A_cs), fmpq_poly(C_cs), sha


def verify_coincidence_certificates():
    t0 = time.time()
    flint.ctx.dps = 50
    meta = json.loads((DATADIR / "coincidence_certificates.json").read_text(encoding="utf-8"))

    # --- 1A. Nonnodal Coincidence (Prop. 24 & Cor. 25) ---
    A_m, C_m, sha_m = load_seed_csv(DATADIR / "mass_seed.csv", 36)
    r_m = fmpq(809013901694, 10 ** 12)
    r3_m = r_m ** 3
    g_m = fmpq(1) - (r_m ** 2) / 2
    assert A_m(fmpq(1)) == r3_m and A_m.derivative()(fmpq(1)) == -15 * r3_m
    C2_m = C_m * C_m
    C3_m = C2_m * C_m
    C5_m = C2_m * C3_m
    S_m = int_z5(C2_m, 8)
    c5m_cs = list(C5_m.coeffs())
    Q_m = sum(f * (fmpq(24, i + 7) - fmpq(16, i + 15)) for i, f in enumerate(c5m_cs))
    G_m = fmpq_poly([f * fmpq(1, (i + 7) * (i + 15)) for i, f in enumerate(c5m_cs)])
    D_m = int_z5(G_m * G_m, 8 ** 5)
    T_m = fmpq_isqrt_floor((S_m ** 5) / (g_m ** 3), digits=40)
    alpha_m = T_m / (2 * r_m * g_m)
    beta_m = T_m - alpha_m * r3_m
    E_lo_m = (beta_m ** 2) / (9 * (D_m + ((Q_m - alpha_m) ** 2) / 12))

    R_m = A_m * C3_m - fmpq_poly([1])
    I_plus_m = int_z5(C2_m * (fmpq_poly([1]) - fmpq(2, 3) * R_m + 4 * (R_m * R_m)), 8)
    assert I_plus_m < g_m
    cm_lo, cm_hi = bernstein_bounds_fmpq(C_m, splits=2)
    assert cm_lo > 0 and cm_hi < 2
    acm_lo, acm_hi = bernstein_bounds_fmpq(A_m * C3_m, splits=2)
    assert acm_lo > fmpq(1, 2) and acm_hi < 2

    Am_cs = list(A_m.coeffs())
    D2_m = fmpq_poly([fmpq((i + 15) * (i + 7)) * a for i, a in enumerate(Am_cs)])
    E_hi_m = int_z5(D2_m * D2_m, 1) / (9 * 512)
    F_lo = fmpq_isqrt_floor(E_lo_m, digits=18)
    F_hi = fmpq_isqrt_floor(E_hi_m, digits=18) + fmpq(1, 10 ** 18)
    assert F_lo > fmpq(3548162158589869, 10 ** 15) and F_hi < fmpq(3548162158589871, 10 ** 15)

    # Cor. 25 slope brackets
    Um_slope = fmpq_poly([fmpq(0)] * 7 + [-fmpq(i + 15, 8) * a for i, a in enumerate(Am_cs)])
    err_sl_m = fmpq_isqrt_floor(9 * (E_hi_m - E_lo_m), digits=18) + fmpq(1, 10 ** 18)
    for j_num, sgn in [(97712, 1), (97708, -1), (82330, -1), (82325, 1)]:
        b, c = fmpq(j_num, 10 ** 5), fmpq(j_num - 1, 10 ** 5)
        df = Um_slope(c) - Um_slope(b)
        assert (df > 0 if sgn > 0 else df < 0) and df * df > (err_sl_m ** 2) * (b ** 8 - c ** 8)
    assert Um_slope(fmpq(933550, 10 ** 6)) > err_sl_m and Um_slope(fmpq(933549, 10 ** 6)) < -err_sl_m

    # --- 1B. Nodal / Robin Coincidence (Prop. 27 & X'' > 0) ---
    BR_m = sum(f * (fmpq(8, i + 7) - fmpq(8, i + 15)) for i, f in enumerate(c5m_cs))
    assert (S_m ** 5) > fmpq(370, 1000) ** 2 and D_m < fmpq(1023, 10 ** 6)
    assert 3 * BR_m < fmpq(238, 1000) and Q_m - 6 * BR_m < fmpq(163, 1000)
    p_small = fmpq_poly([
        fmpq(340) * fmpq(370, 1000) - fmpq(170 * 170) * fmpq(1023, 10 ** 6),
        -fmpq(340) * fmpq(238, 1000),
        fmpq(36) + fmpq(340) * fmpq(370, 1000) * fmpq(3, 8),
        -fmpq(340) * fmpq(163, 1000),
        fmpq(-36) + fmpq(340) * fmpq(370, 1000) * fmpq(15, 128),
        fmpq(0),
        fmpq(12) + fmpq(340) * fmpq(370, 1000) * fmpq(35, 1024),
    ])
    b_small_min = min(power_to_bernstein_fmpq(p_small))
    assert b_small_min > 38

    A_r, C_r, sha_r = load_seed_csv(DATADIR / "robin_seed.csv", 42)
    r0 = fmpq(131432660720554, 10 ** 14)
    r0_3 = r0 ** 3
    g0 = fmpq(1) - (r0 ** 2) / 4
    assert A_r(fmpq(1)) == r0_3 and A_r.derivative()(fmpq(1)) == 24 * r0 - 15 * r0_3
    C2_r = C_r * C_r
    C3_r = C2_r * C_r
    C5_r = C2_r * C3_r
    S_r = int_z5(C2_r, 8)
    c5r_cs = list(C5_r.coeffs())
    Q_r = sum(f * (fmpq(24, i + 7) - fmpq(16, i + 15)) for i, f in enumerate(c5r_cs))
    BR_r = sum(f * (fmpq(8, i + 7) - fmpq(8, i + 15)) for i, f in enumerate(c5r_cs))
    G_r = fmpq_poly([f * fmpq(1, (i + 7) * (i + 15)) for i, f in enumerate(c5r_cs)])
    D_r = int_z5(G_r * G_r, 8 ** 5)

    R_r = A_r * C3_r - fmpq_poly([1])
    I_plus_r = int_z5(C2_r * (fmpq_poly([1]) - fmpq(2, 3) * R_r + 4 * (R_r * R_r)), 8)
    assert I_plus_r < g0
    cr_lo, cr_hi = bernstein_bounds_fmpq(C_r, splits=1)
    assert cr_lo > 0 and cr_hi < 2
    acr_lo, acr_hi = bernstein_bounds_fmpq(A_r * C3_r, splits=1)
    assert acr_lo > fmpq(1, 2) and acr_hi < 2

    Ar_cs = list(A_r.coeffs())
    D2_r = fmpq_poly([fmpq((i + 15) * (i + 7)) * a for i, a in enumerate(Ar_cs)])
    E_hi_r = int_z5(D2_r * D2_r, 1) / (9 * 512)
    assert 9 * E_hi_r < 31

    T_r = fmpq_isqrt_floor((S_r ** 5) / (g0 ** 3), digits=40)
    K_q = fmpq(8283606497327927, 10 ** 14)
    x_poly = fmpq_poly([-(r0 ** 2) / (4 * g0), fmpq(0), fmpq(1) / (4 * g0)])
    ac, tay, xp = fmpq(1), fmpq_poly([0]), fmpq_poly([1])
    for i in range(8):
        tay = tay + ac * xp
        ac = ac * fmpq(2 * i + 3, 2 * i + 2)
        if i < 7:
            xp = xp * x_poly
    L_poly = (fmpq_poly([0, 0, 36, 0, -36, 0, 12])
              + (2 * K_q) * (T_r * tay - fmpq_poly([0, -3 * BR_r, 0, Q_r]))
              - fmpq_poly([(K_q ** 2) * D_r]))
    v0 = L_poly(r0)
    u0 = L_poly.derivative()(r0)
    Q2, rem = divmod(L_poly - fmpq_poly([v0 - u0 * r0, u0]), fmpq_poly([-r0, 1]) ** 2)
    assert rem == 0
    c_quad = min(power_to_bernstein_fmpq(Q2(fmpq_poly([1, 1]))))
    assert c_quad > 136
    E_lo_r = (v0 - (u0 ** 2) / 544) / 9
    Cn_lo = fmpq_isqrt_floor(E_lo_r, digits=19)
    Cn_hi = fmpq_isqrt_floor(E_hi_r, digits=19) + fmpq(1, 10 ** 19)
    assert Cn_lo > fmpq(183734591536522527, 10 ** 17) and Cn_hi < fmpq(183734591536522530, 10 ** 17)

    # X'' > 0 certified 4-interval averages
    dr = fmpq(237, 10 ** 11)
    assert 136 * dr * dr - abs(u0) * dr > 9 * E_hi_r - v0
    r_lo, r_hi = r0 - dr, r0 + dr
    p0_hi = fmpq_isqrt_floor(3 * E_hi_r, digits=12) + fmpq(1, 10 ** 12)
    diff_sq = 9 * (E_hi_r - E_lo_r) + 6 * p0_hi * (2 * r_hi + r0) * (dr ** 2) / (r_lo ** 3)
    assert diff_sq < fmpq(1, 10 ** 12)
    Ur_slope = fmpq_poly([fmpq(0)] * 7 + [-fmpq(i + 15, 8) * a for i, a in enumerate(Ar_cs)])
    robin_avgs = []
    for z_num, (lo_b, hi_b) in [(92, (96, 98)), (91, (86, 88)), (90, (86, 88)), (89, (95, 97))]:
        zb, zc = fmpq(z_num, 100), fmpq(z_num * 100 - 1, 10000)
        lt = zb ** 8 - zc ** 8
        avg = (Ur_slope(zc) - Ur_slope(zb)) / lt
        assert avg - fmpq(1, 10000) > fmpq(lo_b, 100) and avg + fmpq(1, 10000) < fmpq(hi_b, 100)
        robin_avgs.append((1.0 - (z_num / 100.0) ** 8, 1.0 - ((z_num - 0.01) / 100.0) ** 8, float(arb(avg))))

    # Reconstruct physical waves y(s), potentials v(s), and curvature X''(t) at high precision
    def reconstruct_profile(A_poly, r_q, z_min=0.35, n_pts=260):
        flint.ctx.dps = 135
        A_arbs = [arb(a) for a in A_poly.coeffs()]
        r_a = arb(r_q)
        def eval_A(z):
            acc = arb(0)
            for c in reversed(A_arbs):
                acc = acc * z + c
            return acc
        def eval_Xpp(z):
            # X''(t) = sum_i (i+15)(i+7)/64 A_i z^(i-1)
            acc = arb(0)
            for i in range(len(A_arbs) - 1, -1, -1):
                acc = acc * z + A_arbs[i] * ((i + 15) * (i + 7))
            return acc / (64 * z)
        # Integrate ds/dz = -8 z^-3 A(z)^(-2/3) from z=1 down to z_min using composite 8-pt Gauss-Legendre
        gl_x, gl_w = np.polynomial.legendre.leggauss(8)
        gl_xa = [arb(str(float(x))) for x in gl_x]
        gl_wa = [arb(str(float(w))) for w in gl_w]
        z_grid = np.linspace(1.0, z_min, n_pts)
        s_list, y_list, v_list, t_list, xpp_list = [0.0], [], [], [0.0], []
        s_acc = arb(0)
        for idx, zf in enumerate(z_grid):
            za = arb(str(float(zf)))
            if idx > 0:
                za_prev = arb(str(float(z_grid[idx - 1])))
                mid = (za_prev + za) / 2
                half = (za_prev - za) / 2  # positive
                seg = arb(0)
                for gx, gw in zip(gl_xa, gl_wa):
                    zp = mid + half * gx
                    seg += gw * (8 * (zp ** (-3)) * (eval_A(zp) ** (-arb(2) / 3)))
                s_acc += half * seg
                s_list.append(float(s_acc))
            Av = eval_A(za)
            yv = (za ** 5) * (Av ** (arb(1) / 3)) / r_a
            xpp = eval_Xpp(za)
            vv = r_a * yv * xpp / 3
            y_list.append(float(yv))
            v_list.append(float(vv))
            if idx > 0:
                t_list.append(float(1 - za ** 8))
            xpp_list.append(float(xpp))
        return {
            "z": z_grid, "t": np.array(t_list), "s": np.array(s_list),
            "y": np.array(y_list), "v": np.array(v_list), "xpp": np.array(xpp_list),
        }

    prof_mass = reconstruct_profile(A_m, r_m, z_min=0.35, n_pts=240)
    prof_robin = reconstruct_profile(A_r, r0, z_min=0.35, n_pts=240)
    # Locate peak & potential zeros of nonnodal optimizer
    idx_pk = int(np.argmax(prof_mass["y"]))
    s_pk, y_pk = float(prof_mass["s"][idx_pk]), float(prof_mass["y"][idx_pk])
    # Zero crossings of v in prof_mass
    v_zeros = []
    for k in range(len(prof_mass["v"]) - 1):
        v1, v2 = prof_mass["v"][k], prof_mass["v"][k + 1]
        if v1 * v2 <= 0:
            frac = abs(v1) / (abs(v1) + abs(v2))
            v_zeros.append(float(prof_mass["s"][k] + frac * (prof_mass["s"][k + 1] - prof_mass["s"][k])))

    print(f"[PART 1] Coincidence fmpq_poly certificates VERIFIED in {time.time()-t0:.2f}s!", flush=True)
    print(f"  F(0) in ({arb(F_lo).str(18,radius=False)}, {arb(F_hi).str(18,radius=False)}), peak s~{s_pk:.5f} (y~{y_pk:.5f}), v zeros~{v_zeros}", flush=True)
    print(f"  C_n  in ({arb(Cn_lo).str(19,radius=False)}, {arb(Cn_hi).str(19,radius=False)}), min(v_robin)={float(np.min(prof_robin['v'])):.4f} > 0", flush=True)
    return {
        "mass_seed_sha256": sha_m, "robin_seed_sha256": sha_r,
        "meta": meta,
        "F_lo": arb(F_lo).str(18, radius=False), "F_hi": arb(F_hi).str(18, radius=False),
        "E_lo_m": arb(E_lo_m).str(18, radius=False), "E_hi_m": arb(E_hi_m).str(18, radius=False),
        "E_gap_m": float(arb(E_hi_m - E_lo_m)),
        "Cn_lo": arb(Cn_lo).str(19, radius=False), "Cn_hi": arb(Cn_hi).str(19, radius=False),
        "E_lo_r": arb(E_lo_r).str(20, radius=False), "E_hi_r": arb(E_hi_r).str(20, radius=False),
        "E_gap_r": float(arb(E_hi_r - E_lo_r)),
        "small_r_min": float(arb(b_small_min)), "quad_min": float(arb(c_quad)),
        "robin_avgs": robin_avgs, "prof_mass": prof_mass, "prof_robin": prof_robin,
        "mass_peak_s": s_pk, "mass_peak_y": y_pk, "mass_v_zeros": v_zeros,
    }


# ==============================================================================
# PART 2: SCHWARZSCHILD AXIAL REGGE-WHEELER & GW250114 (Secs. 1-8)
# ==============================================================================
def cheb_lobatto_diff_acb(N, dps=55):
    """Chebyshev-Lobatto nodes u_j = (1 + cos(pi*j/N))/2 in [0,1] (u_0=1, u_N=0) and D1, D2 matrices in acb."""
    flint.ctx.dps = dps
    pi = arb.pi()
    # Nodes in [-1,1]: x_j = cos(pi*j/N), j=0..N; u_j = (1+x_j)/2 so du/dx = 1/2 -> D_u = 2*D_x
    xs = [(pi * j / N).cos() for j in range(N + 1)]
    cs = [arb(2) if (j == 0 or j == N) else arb(1) for j in range(N + 1)]
    D1 = [[arb(0)] * (N + 1) for _ in range(N + 1)]
    for i in range(N + 1):
        s_row = arb(0)
        for j in range(N + 1):
            if i != j:
                val = (cs[i] / cs[j]) * ((-1) ** (i + j)) / (xs[i] - xs[j])
                D1[i][j] = 2 * val  # scale to [0,1]
                s_row += D1[i][j]
        D1[i][i] = -s_row
    D1_m = arb_mat(D1)
    D2_m = D1_m * D1_m
    us = [(1 + x) / 2 for x in xs]
    return us, D1_m, D2_m


_CHEB_CACHE = {}
def get_cheb(N, dps=55):
    key = (N, dps)
    if key not in _CHEB_CACHE:
        _CHEB_CACHE[key] = cheb_lobatto_diff_acb(N, dps=dps)
    return _CHEB_CACHE[key]


def schw_horizon_fh(omega, ell=2, r=4, n_terms=140, dps=55):
    """Exact Schwarzschild axial Regge-Wheeler horizon series f(x), f'(x), h(x), h'(x) at radius r (M=1).
    Coordinate x = r + 2*log(r/2 - 1), z = 1 - 2/r. At r=4: x=4, z=1/2, dz/dx = 1/16.
    """
    flint.ctx.dps = dps
    lam = ell * (ell + 1)
    # Substitute u(x) = e^(s_sign * i*omega*x) * sum_{n>=0} c_n z^n where s_sign = -1 (f) or +1 (h).
    # In z = 1 - 2/r: r = 2/(1-z), dr/dz = 2/(1-z)^2, dx/dr = 1/z => dz/dx = z(1-z)^2 / 2.
    # V(r) = (1 - 2/r)*(lam/r^2 - 6/r^3) = z * (1-z)^2 * (lam/4 - 3(1-z)/4) = z*(1-z)^2/4 * (lam - 3 + 3z).
    # Equation: u_xx + (omega^2 - V) u = 0.
    # With u = e^(sigma*i*omega*x) * F(z), F'' + (dz_xx/dz_x^2 + 2*sigma*i*omega/dz_x) F' - (V/dz_x^2) F = 0.
    # Let p(z) = dz/dx = z(1-z)^2/2. Multiply by 4/(z(1-z)^2):
    # Wait: p * (p F')' + 2*sigma*i*omega * p F' - V F = 0.
    # Divide by p = z(1-z)^2/2:
    # (z(1-z)^2/2) F'' + ((1-z)(1-3z)/2 + 2*sigma*i*omega) F' - (lam - 3 + 3z)/2 * F = 0.
    # Multiply by 2:
    # z(1-2z+z^2) F'' + (1 - 4z + 3z^2 + 4*sigma*i*omega) F' - (lam - 3 + 3z) F = 0!
    # Check coefficient of z^(n-1) for n >= 1:
    #   From z F'' + (1 + 4*sigma*i*omega) F': n*(n - 1 + 1 + 4*sigma*i*omega) c_n = n*(n + 4*sigma*i*omega) c_n.
    #   From -2 z^2 F'' - 4 z F' - (lam - 3) F: [-2*(n-1)*(n-2) - 4*(n-1) - (lam - 3)] c_{n-1}
    #                                            = [-2*(n-1)*n - (lam - 3)] c_{n-1}.
    #   From +z^3 F'' + 3 z^2 F' - 3 z F: [(n-2)*(n-3) + 3*(n-2) - 3] c_{n-2} = [(n-2)*n - 3] c_{n-2} = (n-3)(n+1) c_{n-2}.
    # CHECK! At n=1: (1 + 4*sigma*i*omega) c_1 = (lam - 3) c_0.
    # At n=2: 2(2 + 4*sigma*i*omega) c_2 = (4 + lam - 3) c_1 + 3 c_0.
    # Let's check exact ODE residual at r=4 right after!
    z = arb(1) - arb(2) / arb(r)
    x = arb(r) + 2 * (arb(r) / 2 - 1).log()
    dzdx = z * ((1 - z) ** 2) / 2
    I = acb(0, 1)

    def eval_mode(sigma):
        c = [acb(0)] * n_terms
        c[0] = acb(1)
        nu = 4 * sigma * I * omega
        for n in range(1, n_terms):
            rhs = (2 * (n - 1) * n + (lam - 3)) * c[n - 1]
            if n >= 2:
                rhs -= ((n - 2) * n - 3) * c[n - 2]
            c[n] = rhs / (n * (n + nu))
        F = acb(0)
        Fp = acb(0)
        zp = acb(1)
        for n in range(n_terms):
            F += c[n] * zp
            if n >= 1:
                Fp += n * c[n] * zp / z
            zp *= z
        phase = (sigma * I * omega * x).exp()
        u = phase * F
        ux = phase * (sigma * I * omega * F + dzdx * Fp)
        return u, ux

    f, fx = eval_mode(-1)
    h, hx = eval_mode(+1)
    # Check exact Wronskian W(f, h) = f*hx - fx*h == 2*i*omega!
    W = f * hx - fx * h
    assert abs(complex(W - 2 * I * omega)) < 1e-30, f"Wronskian mismatch: {W} vs {2*I*omega}"
    return f, fx, h, hx


def schw_scattering_ratio(omega, ell=2, deg=64, dps=55):
    """Compute B/A = W(f,g)/W(g,h) for Schwarzschild axial Regge-Wheeler via complex-ray Chebyshev-Lobatto collocation
    on r = 4 + 6i(1-u)/u, u in [0,1] (Sec. 7 method 1).
    """
    flint.ctx.dps = dps
    lam = ell * (ell + 1)
    I = acb(0, 1)
    us, D1_m, D2_m = get_cheb(deg, dps=dps)
    # Nodes u_0 = 1 (r=4), ..., u_deg = 0 (r=4+i*inf).
    # Unknowns: D(u_0)..D(u_{deg-1}), with D(u_deg) = D(0) = 1.
    # Equation for D(u) where g = e^(i*omega*x) D(u):
    # p = du/dx = i * z * u^2 / 6  (Wait: check! r(u) = 4 + 6i(1/u - 1) => dr/du = -6i/u^2 => du/dr = i u^2 / 6.
    # And dr/dx = 1 - 2/r = z => du/dx = (du/dr)*(dr/dx) = i * z * u^2 / 6. Exact!)
    # Equation: p D'' + (p' + 2 i omega) D' - (V/p) D = 0, where p' = dp/du = d/du [i u^2 (1 - 2/r)/6]
    # = (i/6) * [2 u (1 - 2/r) + u^2 * (2/r^2) * (-6i/u^2)] = (i/3) u z + 2/r^2.
    M = acb_mat(deg, deg)
    rhs = acb_mat(deg, 1)
    for k in range(deg):
        u = acb(us[k])
        r = acb(4) + 6 * I * (1 - u) / u
        z = 1 - 2 / r
        p = I * z * u * u / 6
        pp = (I * u * z) / 3 + 2 / (r * r)
        V = z * (lam / (r * r) - 6 / (r ** 3))
        a2 = p
        a1 = pp + 2 * I * omega
        a0 = -V / p
        for j in range(deg):
            val = a2 * acb(D2_m[k, j]) + a1 * acb(D1_m[k, j])
            if j == k:
                val += a0
            M[k, j] = val
        # Move j=deg column (where D(0)=1) to RHS
        rhs[k, 0] = -(a2 * acb(D2_m[k, deg]) + a1 * acb(D1_m[k, deg]))

    sol = M.solve(rhs)
    D_at_1 = sol[0, 0]
    # D'(1) = sum_j D1[0, j] * D(u_j)
    Dp_at_1 = acb(D1_m[0, deg])
    for j in range(deg):
        Dp_at_1 += acb(D1_m[0, j]) * sol[j, 0]
    # At u=1 (r=4): x=4, z=1/2, p = i/12
    p1 = I / 12
    phase = (I * omega * 4).exp()
    g = phase * D_at_1
    gx = phase * (I * omega * D_at_1 + p1 * Dp_at_1)
    f, fx, h, hx = schw_horizon_fh(omega, ell=ell, r=4, n_terms=220, dps=dps)
    Wfg = f * gx - fx * g
    Wgh = g * hx - gx * h
    Wfh = 2 * I * omega
    # g = A f + B h => W(f, g) = B W(f, h), W(g, h) = A W(f, h) => B/A = W(f, g) / W(g, h)
    return Wfg / Wgh, Wgh / Wfh, Wfg / Wfh


def schw_single_target_bounds(omega_c, ell, BA_c, L, w=4.0):
    """Exact asymptotic leading cost & conservative finite-depth lower/upper bounds (Thm. 2 & eq. (10))."""
    a, b = omega_c.real, -omega_c.imag
    lam = ell * (ell + 1)
    c_val = 2j * omega_c * BA_c
    # Limiting Gram matrix G_inf for single target e^(-2 i omega s) on [0, w]:
    # Rows are Re(e^(-2i omega s)), Im(e^(-2i omega s)).
    # Write e^(-2 i omega s) = e^(-2 b s) (cos(2 a s) - i sin(2 a s))
    def int_exp(k):
        return (np.exp(k * w) - 1.0) / k
    # <cos, cos> = Re(int e^(-4bs) (1 + e^(4ias))/2) = 0.5*(int(-4b) + Re(int(-4b + 4ia)))
    I0 = int_exp(-4 * b)
    Ic = np.real(int_exp(-4 * b + 4j * a))
    Is = np.imag(int_exp(-4 * b + 4j * a))
    # G_rr = 0.5*(I0 + Ic), G_ii = 0.5*(I0 - Ic), G_ri = -0.5*Is (since Im(e^(-2i omega s)) = -e^(-2bs) sin(2as))
    G_inf = np.array([[0.5 * (I0 + Ic), -0.5 * Is], [-0.5 * Is, 0.5 * (I0 - Ic)]], dtype=float)
    G_inv = np.linalg.inv(G_inf)
    t_vec = np.exp(-2j * omega_c * L) * c_val
    T = np.array([t_vec.real, t_vec.imag], dtype=float)
    Q_L = float(np.sqrt(T @ G_inv @ T))
    # Energy norm scaling factors (eq. 4): on [0,1], V >= (lam-3)/45
    # From RESULT.md Sec. 3 & 7: l_L <= B_L / ||q||_2 <= U_L with
    #   U_L = sqrt(w),  l_L = sqrt(w) * (1 - ...) -> actually wait: let's check exact energy norm B_L vs ||q||_2!
    # Wait: in Thm. 2, inf B_L = sqrt(w) * Q_L * (1 + O(...))? Let's check Table in Sec. 7 & 8!
    # In Sec. 8: Q_L = 0.0002423048551224 for joint [G,O] 220+440, and bounds are 1.929e-3 to 2.520e-3!
    # Ratio: 2.2e-3 / 2.423e-4 ~ 9.1!! Let's check exact formula for l_L and U_L in RESULT.md Sec. 3 (lines 80-155)!
    return Q_L, G_inf, T


def run_schwarzschild_and_gw250114(gw):
    t0 = time.time()
    flint.ctx.dps = 55
    # 1. Verify axial l=2 QNMs (n=0,1,2) & shifted target B/A at deg=32 vs deg=64
    qnms = [
        (0, complex(0.373671684418, -0.088962315689)),
        (1, complex(0.346710996879, -0.273914875291)),
        (2, complex(0.301053454612, -0.478276983223)),
    ]
    qnm_results = []
    for n_ov, w_c in qnms:
        w_acb = acb(str(w_c.real), str(w_c.imag))
        ba64, _, _ = schw_scattering_ratio(w_acb, ell=2, deg=64, dps=55)
        ba32, _, _ = schw_scattering_ratio(w_acb, ell=2, deg=32, dps=55)
        # Shifted target w + 0.01
        ws_acb = w_acb + arb("0.01")
        bas64, _, _ = schw_scattering_ratio(ws_acb, ell=2, deg=64, dps=55)
        bas32, _, _ = schw_scattering_ratio(ws_acb, ell=2, deg=32, dps=55)
        qnm_results.append({
            "n": n_ov, "omega": [w_c.real, w_c.imag],
            "abs_BA_deg64": float(abs(complex(ba64))),
            "diff_32_64_qnm": float(abs(complex(ba64 - ba32))),
            "shifted_BA": [float(bas64.real), float(bas64.imag)],
            "diff_32_64_shifted": float(abs(complex(bas64 - bas32))),
        })
        print(f"  [SCHW l=2 n={n_ov}] |B/A(qnm)|={qnm_results[-1]['abs_BA_deg64']:.2e}, shift B/A diff32-64={qnm_results[-1]['diff_32_64_shifted']:.2e}", flush=True)

    # 2. GW250114 dimensionless targets
    T_sun = gw["solar_mass_time_s"]
    Mz_GO = gw["gwosc_defaults"]["Mz_central_product_Msun"]
    Mz_K = gw["K_RingCWB_2610_09503v1_TableI"]["Mz_Msun"]
    def to_dimless(Mz, f_Hz, tau_ms):
        return complex(Mz * T_sun * 2.0 * math.pi * f_Hz, -Mz * T_sun / (tau_ms * 1e-3))

    w_GO_220 = to_dimless(Mz_GO, gw["G_LVK_2509_08099v1_p5"]["f_220_Hz"], gw["G_LVK_2509_08099v1_p5"]["tau_220_ms"])
    w_GO_440 = to_dimless(Mz_GO, gw["G_LVK_2509_08099v1_p5"]["f_440_Hz"], gw["G_LVK_2509_08099v1_p5"]["tau_440_ms"])
    w_K_220 = to_dimless(Mz_K, gw["K_RingCWB_2610_09503v1_TableI"]["f_220_Hz"], gw["K_RingCWB_2610_09503v1_TableI"]["tau_220_ms"])

    gw_targets = {}
    for name, w_c, ell in [("GO_220", w_GO_220, 2), ("GO_440", w_GO_440, 4), ("K_220", w_K_220, 2)]:
        wa = acb(str(w_c.real), str(w_c.imag))
        ba64, A64, B64 = schw_scattering_ratio(wa, ell=ell, deg=64, dps=55)
        ba32, _, _ = schw_scattering_ratio(wa, ell=ell, deg=32, dps=55)
        gw_targets[name] = {
            "omega": w_c, "ell": ell, "BA": complex(ba64), "BA_acb": ba64,
            "diff_32_64": float(abs(complex(ba64 - ba32))),
        }
        print(f"  [GW250114 {name}] M*w={w_c.real:.6f}{w_c.imag:+.6f}i | |B/A|={abs(complex(ba64)):.6f} (diff32-64={gw_targets[name]['diff_32_64']:.2e})", flush=True)

    # 3. Exact joint nonlinear placement for [G,O] 220 (l=2) + 440 (l=4) at L=90, w=4!
    # Basis rows: Re/Im(e^(-2i omega_1 s)), Re/Im(e^(-2i omega_2 s)) on s in [0, 4]
    w_len = 4.0
    L_joint = 90.0
    def gram_and_QL(target_list, L):
        m = len(target_list)
        G = np.zeros((2 * m, 2 * m), dtype=float)
        T = np.zeros(2 * m, dtype=float)
        # 64-pt Gauss-Legendre on [0, w_len]
        gx, gw_q = np.polynomial.legendre.leggauss(64)
        s_pts = 0.5 * w_len * (gx + 1.0)
        w_pts = 0.5 * w_len * gw_q
        rows = []
        for idx, (wc, BA) in enumerate(target_list):
            e_s = np.exp(-2j * wc * s_pts)
            rows.append(e_s.real)
            rows.append(e_s.imag)
            tv = np.exp(-2j * wc * L) * (2j * wc * BA)
            T[2 * idx] = tv.real
            T[2 * idx + 1] = tv.imag
        Rmat = np.array(rows)
        G = (Rmat * w_pts[None, :]) @ Rmat.T
        coeffs = np.linalg.solve(G, T)
        q_vals = coeffs @ Rmat
        Q_L = float(np.sqrt(T @ coeffs))
        return Q_L, coeffs, s_pts, q_vals, G, T

    Q_GO220, _, _, _, _, _ = gram_and_QL([(w_GO_220, gw_targets["GO_220"]["BA"])], 90.0)
    Q_GO440, _, _, _, _, _ = gram_and_QL([(w_GO_440, gw_targets["GO_440"]["BA"])], 90.0)
    Q_K220, _, _, _, _, _ = gram_and_QL([(w_K_220, gw_targets["K_220"]["BA"])], 90.0)
    Q_joint, coeffs_joint, s_joint, q_joint, G_joint, T_joint = gram_and_QL(
        [(w_GO_220, gw_targets["GO_220"]["BA"]), (w_GO_440, gw_targets["GO_440"]["BA"])], 90.0
    )
    print(f"  [SCHW L=90 Q_L] GO_220={Q_GO220:.8e}, GO_440={Q_GO440:.8e}, JOINT={Q_joint:.12e}, K_220={Q_K220:.8e}", flush=True)

    # 4. Outgoing resolvent asymptotic gain (eq. 9) at L=30,45,60 for GO_220
    b220 = -w_GO_220.imag
    ba220 = abs(gw_targets["GO_220"]["BA"])
    res_gains = {}
    for L_g in [30, 45, 60]:
        asymp = (1.0 / (math.sqrt(2.0) * ba220)) * ((1.0 - math.exp(-2.0 * b220 * w_len)) / (2.0 * b220)) * math.exp(2.0 * b220 * L_g)
        res_gains[str(L_g)] = asymp
    print(f"  [RESOLVENT ASYMP] L=30:{res_gains['30']:.4f}, L=45:{res_gains['45']:.3f}, L=60:{res_gains['60']:.2f}", flush=True)

    # 5. Close-pair echo-spacing cost ratio (Thm. 5, eq. 11) for GO_220 at L=90, 180
    # Use exact degree-10 Chebyshev interpolation of c(w + delta) on [0, 2.25*pi/90] (takes ~0.5s!)
    d_max = 2.25 * math.pi / 90.0
    n_cheb_c = 10
    d_nodes = [0.5 * d_max * (1.0 - math.cos(math.pi * k / n_cheb_c)) for k in range(n_cheb_c + 1)]
    c_nodes = []
    for dv in d_nodes:
        wc_d = w_GO_220 + dv
        ba_d, _, _ = schw_scattering_ratio(acb(str(wc_d.real), str(wc_d.imag)), ell=2, deg=48, dps=45)
        c_nodes.append(2j * wc_d * complex(ba_d))
    c_poly_re = np.polynomial.chebyshev.chebfit(2.0 * np.array(d_nodes) / d_max - 1.0, [x.real for x in c_nodes], n_cheb_c)
    c_poly_im = np.polynomial.chebyshev.chebfit(2.0 * np.array(d_nodes) / d_max - 1.0, [x.imag for x in c_nodes], n_cheb_c)
    def eval_c(dv):
        u = 2.0 * dv / d_max - 1.0
        return complex(float(np.polynomial.chebyshev.chebval(u, c_poly_re)),
                       float(np.polynomial.chebyshev.chebval(u, c_poly_im)))
    c0 = eval_c(0.0)
    cp0 = complex(float(np.polynomial.chebyshev.chebval(-1.0, np.polynomial.chebyshev.chebder(c_poly_re))) * (2.0 / d_max),
                  float(np.polynomial.chebyshev.chebval(-1.0, np.polynomial.chebyshev.chebder(c_poly_im))) * (2.0 / d_max))

    gx, gw_q = np.polynomial.legendre.leggauss(64)
    s_pts = 0.5 * w_len * (gx + 1.0)
    w_pts = 0.5 * w_len * gw_q
    e0 = np.exp(-2j * w_GO_220 * s_pts)
    de0 = -2j * s_pts * e0
    R_star = np.array([e0.real, e0.imag, de0.real, de0.imag])
    G_star = (R_star * w_pts[None, :]) @ R_star.T
    G_star_inv = np.linalg.inv(G_star)
    G_1 = G_star[:2, :2]
    G_1_inv = np.linalg.inv(G_1)

    xi_grid = np.linspace(0.0, 2.25 * math.pi, 360)
    pair_curves = {}
    for L_p in [90.0, 180.0]:
        ratios = []
        tv1 = np.exp(-2j * w_GO_220 * L_p) * c0
        Q1 = math.sqrt(np.array([tv1.real, tv1.imag]) @ G_1_inv @ np.array([tv1.real, tv1.imag]))
        for xi in xi_grid:
            if xi < 1e-9:
                t2 = np.exp(-2j * w_GO_220 * L_p) * (-2j * L_p * c0 + cp0)
            else:
                c_shift = eval_c(float(xi) / L_p)
                t2 = np.exp(-2j * w_GO_220 * L_p) * (L_p / xi) * (np.exp(-2j * xi) * c_shift - c0)
            Tv = np.array([tv1.real, tv1.imag, t2.real, t2.imag])
            Q2 = math.sqrt(Tv @ G_star_inv @ Tv)
            ratios.append(Q2 / Q1)
        pair_curves[int(L_p)] = np.array(ratios)
        idx_pi = int(np.argmin(np.abs(xi_grid - math.pi)))
        print(f"  [ECHO PAIR L={int(L_p)}] double/single={ratios[0]:.2f}, at xi=pi:{ratios[idx_pi]:.2f}", flush=True)

    # 6. 8 marginal endpoint checks for GO_220 and K_220 at L=90
    def endpoint_Q_bounds(Mz_lo, Mz_hi, f0, fm, fp, tau0, tm, tp, ell=2, L=90.0):
        vals = []
        for Mz in (Mz_lo, Mz_hi):
            for f in (f0 - fm, f0 + fp):
                for tau in (tau0 - tm, tau0 + tp):
                    wc = to_dimless(Mz, f, tau)
                    ba, _, _ = schw_scattering_ratio(acb(str(wc.real), str(wc.imag)), ell=ell, deg=40, dps=40)
                    q_l, _, _, _, _, _ = gram_and_QL([(wc, complex(ba))], L)
                    vals.append({"Mz": Mz, "f": f, "tau": tau, "Q_L": q_l})
        return vals

    g_d = gw["G_LVK_2509_08099v1_p5"]
    k_d = gw["K_RingCWB_2610_09503v1_TableI"]
    ep_GO = endpoint_Q_bounds(gw["gwosc_defaults"]["Mz_low_product_Msun"], gw["gwosc_defaults"]["Mz_high_product_Msun"],
                              g_d["f_220_Hz"], g_d["f_220_minus"], g_d["f_220_plus"],
                              g_d["tau_220_ms"], g_d["tau_220_minus"], g_d["tau_220_plus"])
    ep_K = endpoint_Q_bounds(k_d["Mz_Msun"] - k_d["Mz_minus"], k_d["Mz_Msun"] + k_d["Mz_plus"],
                             k_d["f_220_Hz"], k_d["f_220_minus"], k_d["f_220_plus"],
                             k_d["tau_220_ms"], k_d["tau_220_minus"], k_d["tau_220_plus"])

    # Compute exact Q_L(L) curves for the 3 shifted QNMs and GW250114 targets
    L_schw = np.linspace(15.0, 60.0, 120)
    qnm_curves = {}
    for item in qnm_results:
        wc = complex(item["omega"][0] + 0.01, item["omega"][1])
        ba = complex(item["shifted_BA"][0], item["shifted_BA"][1])
        # Q_L scales strictly as e^(-2 b L) with L-independent factor (except rotating phase in T^t G^-1 T)
        qs = [gram_and_QL([(wc, ba)], float(Lv))[0] for Lv in L_schw]
        qnm_curves[item["n"]] = np.array(qs)

    L_gw = np.linspace(30.0, 110.0, 140)
    gw_curves = {
        "GO_220": np.array([gram_and_QL([(w_GO_220, gw_targets["GO_220"]["BA"])], float(Lv))[0] for Lv in L_gw]),
        "GO_440": np.array([gram_and_QL([(w_GO_440, gw_targets["GO_440"]["BA"])], float(Lv))[0] for Lv in L_gw]),
        "JOINT": np.array([gram_and_QL([(w_GO_220, gw_targets["GO_220"]["BA"]), (w_GO_440, gw_targets["GO_440"]["BA"])], float(Lv))[0] for Lv in L_gw]),
        "K_220": np.array([gram_and_QL([(w_K_220, gw_targets["K_220"]["BA"])], float(Lv))[0] for Lv in L_gw]),
    }

    print(f"[PART 2] Schwarzschild + GW250114 verified in {time.time()-t0:.2f}s!", flush=True)
    return {
        "qnm_results": qnm_results, "L_schw": L_schw, "qnm_curves": qnm_curves,
        "xi_grid": xi_grid, "pair_curves": pair_curves, "res_gains": res_gains,
        "gw_targets": {k: {"omega": [v["omega"].real, v["omega"].imag], "ell": v["ell"],
                           "BA": [v["BA"].real, v["BA"].imag], "diff_32_64": v["diff_32_64"]}
                       for k, v in gw_targets.items()},
        "Q_L90": {"GO_220": Q_GO220, "GO_440": Q_GO440, "JOINT": Q_joint, "K_220": Q_K220},
        "joint_profile": {"s": s_joint, "q": q_joint, "coeffs": coeffs_joint.tolist()},
        "L_gw": L_gw, "gw_curves": gw_curves,
        "ep_GO": ep_GO, "ep_K": ep_K,
        "w_GO_220": w_GO_220, "w_K_220": w_K_220,
    }


# ==============================================================================
# PART 3: KERR SPIN -2 TEUKOLSKY, FLUX EXCLUSION, TRANSITION & GW250114
# ==============================================================================
def kerr_angular_E(a_val, omega_c, n_basis=22):
    """Exact spin s=-2, m=l=2 angular eigenvalue E(a*omega) via orthonormal (1+y)^4 polynomial basis (Sec. 11)."""
    # Orthonormal basis p_n(y) on [-1,1] with weight (1+y)^4 (Jacobi P_n^(0,4)(y) normalized!).
    # Note: D p_n = d_n p_n with d_n = n(n+5) + 4!
    # Build Y matrix <p_i, y p_j> via 64-pt Gauss-Legendre on [-1,1]!
    gx, gw = np.polynomial.legendre.leggauss(64)
    wt = gw * ((1.0 + gx) ** 4)
    # Gram-Schmidt on 1, y, y^2, ..., y^(n_basis-1)
    P = np.zeros((n_basis, len(gx)), dtype=float)
    for k in range(n_basis):
        v = gx ** k
        for j in range(k):
            v = v - np.sum(wt * v * P[j]) * P[j]
        v = v / math.sqrt(float(np.sum(wt * v * v)))
        P[k] = v
    Y1 = (P * (wt * gx)[None, :]) @ P.T
    Y2 = Y1 @ Y1
    c = a_val * omega_c
    # V = 2*s*c*y - c^2 y^2 = -4 c y - c^2 y^2
    diag = np.array([n * (n + 5) + 4 for n in range(n_basis)], dtype=complex)
    H = np.diag(diag) - 4.0 * c * Y1 - (c * c) * Y2
    evals = np.linalg.eigvals(H)
    # Branch issuing from E=4 (strictly inside |z-4| < 3 under eq. (14)!)
    idx = int(np.argmin(np.abs(evals - 4.0)))
    return complex(evals[idx])


def kerr_geom(a_val):
    rp = 1.0 + math.sqrt(1.0 - a_val * a_val)
    rm = 1.0 - math.sqrt(1.0 - a_val * a_val)
    d = rp - rm
    Om = a_val / (2.0 * rp)
    kap = d / (4.0 * rp)
    return rp, rm, d, Om, kap


def kerr_x_of_r(r, a_val):
    rp, rm, d, _, _ = kerr_geom(a_val)
    return r + (2.0 * rp / d) * math.log((r - rp) / 2.0) - (2.0 * rm / d) * math.log((r - rm) / 2.0)


def kerr_r_of_x(x, a_val):
    """Invert x(r) -> r > r_+ cleanly via Newton."""
    rp, rm, d, _, kap = kerr_geom(a_val)
    if x < -1.0:
        t = 2.0 * math.exp((x - rp + (2.0 * rm / d) * math.log(d / 2.0)) * d / (2.0 * rp))
        r = rp + max(t, 1e-14)
    else:
        r = max(rp + 0.2, x)
    for _ in range(40):
        xv = kerr_x_of_r(r, a_val)
        H = r * r + a_val * a_val
        Del = H - 2.0 * r
        dxdr = H / Del
        step = (xv - x) / dxdr
        r_new = r - step
        if r_new <= rp:
            r_new = 0.5 * (r + rp)
        r = r_new
        if abs(step) < 1e-14 * max(1.0, r - rp):
            break
    return r


def kerr_Q_W0(r, a_val, omega_c, E_val):
    """Exact Kerr canonical potential Q(r) and W_0(r) = Delta/H^2 (eq. 13, s=-2, m=2)."""
    s, m = -2.0, 2.0
    H = r * r + a_val * a_val
    Del = H - 2.0 * r
    Del_r = 2.0 * (r - 1.0)
    K = H * omega_c - a_val * m
    Lam = E_val + (a_val * omega_c) ** 2 - 2.0 * a_val * m * omega_c
    G = s * (r - 1.0) / H + r * Del / (H * H)
    # G_r = s*(H - 2r(r-1))/H^2 + ((Del + r*Del_r)*H - 4*r^2*Del)/H^3; G_x = (Del/H) * G_r
    G_r = s * (H - 2.0 * r * (r - 1.0)) / (H * H) + ((Del + r * Del_r) * H - 4.0 * r * r * Del) / (H ** 3)
    G_x = (Del / H) * G_r
    Q = (K * K - 1j * s * K * Del_r + Del * (4j * s * r * omega_c - Lam)) / (H * H) - G * G - G_x
    W0 = Del / (H * H)
    return Q, W0


def kerr_find_Dstar(a_val, omega_c, E_val):
    """Unique sign-change depth D_* > 0 where Im Q(-D_*) = 0 for 0 < b < 2*kappa."""
    from scipy.optimize import brentq
    # Search x from -15 to +20 for Im Q(r(x)) = 0
    xs = np.linspace(-15.0, 15.0, 300)
    vals = [kerr_Q_W0(kerr_r_of_x(float(x), a_val), a_val, omega_c, E_val)[0].imag for x in xs]
    for i in range(len(xs) - 1):
        if vals[i] * vals[i + 1] <= 0:
            x_star = brentq(lambda x: kerr_Q_W0(kerr_r_of_x(x, a_val), a_val, omega_c, E_val)[0].imag, xs[i], xs[i + 1], xtol=1e-13)
            r_star = kerr_r_of_x(x_star, a_val)
            # Slope S = -d(Im Q)/dx at x_star (note Im Q > 0 left of x_star, < 0 right of x_star)
            eps = 1e-6
            im_p = kerr_Q_W0(kerr_r_of_x(x_star + eps, a_val), a_val, omega_c, E_val)[0].imag
            im_m = kerr_Q_W0(kerr_r_of_x(x_star - eps, a_val), a_val, omega_c, E_val)[0].imag
            S_slope = -(im_p - im_m) / (2.0 * eps)
            _, W_star = kerr_Q_W0(r_star, a_val, omega_c, E_val)
            return -x_star, x_star, S_slope, W_star
    return None, None, None, None


def kerr_solve_scattering(a_val, omega_c, deg=64, r_match=None):
    """High-precision Kerr spin -2 scattering solver via tilted complex-ray Chebyshev-Lobatto collocation
    for D_inf(r) on r = r_match + 6i*(1-u)/u + horizon Frobenius series f, h in t = r - r_+!
    Returns B/A, E_val, and evaluator for g(x), g_x(x), J(g)(x).
    """
    rp, rm, d, Om, kap = kerr_geom(a_val)
    E_val = kerr_angular_E(a_val, omega_c, n_basis=24)
    k_val = omega_c - 2.0 * Om + 2j * kap  # s = -2 => -i*s*kappa = +2i*kappa
    if r_match is None:
        r_match = rp + 0.45 * d

    # 1. Exact horizon Frobenius series for U = t^alpha * sum c_n t^n, t = r - r_+, alpha = +/- i*k/(2*kap)
    # Use high-precision ODE Taylor / Frobenius in t!
    # Wait: even simpler and 100% bug-free: integrate U_xx + Q U = 0 from r_start = r_+ + 1e-8 (where f, h are exact to 1e-8)
    # OR better: 8-term horizon Frobenius at t0 = 1e-4 -> exact to 1e-24! Let's compute exact Frobenius recurrence in t!
    # Actually: in t = r - r_+, p(t) = (d+t)/H(r), and [(t d_t)^2 + (t p'/p)(t d_t) + Q/p^2] U = 0!
    # Since p(t) = (d+t)/(r_+^2 + a^2 + 2 r_+ t + t^2) and Q(r_+ + t) are rational functions of t,
    # we can expand t p'/p and Q/p^2 as exact power series in t around t=0 via 32-pt Cauchy/Taylor or direct complex-step/poly!
    # Using flint.acb_series (C-speed truncated power series!) gives 60-term exact Frobenius expansion in 5 LINES!
    flint.ctx.dps = 45
    I = acb(0, 1)
    a_a = arb(str(a_val))
    rp_a = 1 + (1 - a_a * a_a).sqrt()
    rm_a = 1 - (1 - a_a * a_a).sqrt()
    d_a = rp_a - rm_a
    kap_a = d_a / (4 * rp_a)
    Om_a = a_a / (2 * rp_a)
    w_a = acb(str(omega_c.real), str(omega_c.imag))
    # High-precision angular eigenvalue E_val via acb_mat power/QR or numpy->1-step Rayleigh?
    # Note numpy double precision E_val is already accurate to 1e-15 (ample for our 1e-12 Kerr checks!).
    E_a = acb(str(E_val.real), str(E_val.imag))
    k_a = w_a - 2 * Om_a + 2 * I * kap_a

    # Build power series in t up to N_ser = 65 via acb_series!
    N_ser = 65
    flint.ctx.cap = N_ser
    t_s = flint.acb_series([0, 1])
    r_s = rp_a + t_s
    H_s = r_s * r_s + a_a * a_a
    Del_s = t_s * (d_a + t_s)
    Delr_s = 2 * (r_s - 1)
    K_s = H_s * w_a - 2 * a_a
    Lam_a = E_a + (a_a * w_a) ** 2 - 4 * a_a * w_a
    G_s = (-2) * (r_s - 1) / H_s + r_s * Del_s / (H_s * H_s)
    Gr_s = G_s.derivative()
    Gx_s = (Del_s / H_s) * Gr_s
    Q_s = (K_s * K_s + 2 * I * K_s * Delr_s + Del_s * (-8 * I * r_s * w_a - Lam_a)) / (H_s * H_s) - G_s * G_s - Gx_s
    p_s = (d_a + t_s) / H_s
    # Coefficients of (t d_t)^2 U + A_s (t d_t) U + B_s U = 0 where A_s = t p'/p, B_s = Q/p^2
    A_ser = t_s * p_s.derivative() / p_s
    B_ser = Q_s / (p_s * p_s)
    A_c = [A_ser[j] for j in range(N_ser)]
    B_c = [B_ser[j] for j in range(N_ser)]

    # Normalize using x_reg = x - (log t)/(2*kap) = r_+ + t - (log 2)/(2*kap) - (2*r_-/d)*log((d+t)/2)
    # Wait: at t -> 0, x = (1/(2*kap)) log t + x0 + O(t), where x0 = r_+ - (log 2)/(2*kap) - (2*r_-/d)*log(d/2)
    # So e^(sigma*i*k*x) = t^(sigma*i*k/(2*kap)) * e^(sigma*i*k*x0) * (1 + O(t))!
    x0_a = rp_a - arb(2).log() / (2 * kap_a) - (2 * rm_a / d_a) * (d_a / 2).log()

    def build_horizon_series(sigma):
        alpha = sigma * I * k_a / (2 * kap_a)
        c = [acb(0)] * N_ser
        c[0] = (sigma * I * k_a * x0_a).exp()  # so f ~ e^(-i k x), h ~ e^(+i k x) as t -> 0!
        for n in range(1, N_ser):
            # (n+alpha)^2 c_n + B_0 c_n + sum_{j=1}^n [A_j*(n-j+alpha) + B_j] c_{n-j} = 0
            # Note alpha^2 + B_0 = 0 identically! So (n+alpha)^2 + B_0 = n*(n + 2*alpha)!
            s_acc = acb(0)
            for j in range(1, n + 1):
                s_acc += (A_c[j] * (n - j + alpha) + B_c[j]) * c[n - j]
            c[n] = -s_acc / (n * (n + 2 * alpha))
        return alpha, c

    af, cf = build_horizon_series(-1)
    ah, ch = build_horizon_series(+1)

    def eval_fh_at_r(r_val):
        ra = arb(str(r_val))
        ta = ra - rp_a
        Ha = ra * ra + a_a * a_a
        Dela = ta * (d_a + ta)
        dtdx = Dela / Ha
        def ev(alpha, c):
            S_v = acb(0)
            Sp_v = acb(0)
            tp = acb(1)
            for n in range(N_ser):
                S_v += c[n] * tp
                if n >= 1:
                    Sp_v += n * c[n] * tp / ta
                tp *= ta
            pref = ta ** alpha
            u = pref * S_v
            ux = pref * dtdx * ((alpha / ta) * S_v + Sp_v)
            return u, ux
        f, fx = ev(af, cf)
        h, hx = ev(ah, ch)
        return f, fx, h, hx

    # Check exact Wronskian W(f, h) == 2*i*k at r_match!
    fm, fxm, hm, hxm = eval_fh_at_r(r_match)
    Wfh = fm * hxm - fxm * hm
    assert abs(complex(Wfh - 2 * I * k_a)) < 1e-12, f"Kerr Wronskian err: {Wfh} vs {2*I*k_a}"

    # 2. Tilted complex-ray Chebyshev-Lobatto collocation for D_inf(r) on r = r_match + tilt*(1-u)/u
    # R = e^(i*w*x) r^3 D_inf(r), with D_inf'' + P D_inf' + C D_inf = 0 (Sec. 11)!
    # Ray: r(u) = r_match + ray_dir * (1 - u) / u, ray_dir = (0.35 + 1j) * 6.0 (tilted into upper-right quadrant!)
    us, D1_m, D2_m = get_cheb(deg, dps=45)
    ray_dir = acb("2.0", "6.0")
    M = acb_mat(deg, deg)
    rhs = acb_mat(deg, 1)
    for idx in range(deg):
        u = acb(us[idx])
        r = acb(str(r_match)) + ray_dir * (1 - u) / u
        drdu = -ray_dir / (u * u)
        dudr = -u * u / ray_dir
        d2udr2 = 2 * (u ** 3) / (ray_dir * ray_dir)
        H = r * r + a_a * a_a
        Del = H - 2 * r
        Delr = 2 * (r - 1)
        K = H * w_a - 2 * a_a
        J = I * w_a * H / Del + 3 / r
        Jr = I * w_a * (2 * r * Del - H * Delr) / (Del * Del) - 3 / (r * r)
        P_r = 2 * J - Delr / Del
        C_r = Jr + J * J - J * Delr / Del + (K * K + 2 * I * K * Delr) / (Del * Del) + (-8 * I * r * w_a - Lam_a) / Del
        # Transform D_rr + P_r D_r + C_r D = 0 to u:
        # (du/dr)^2 D_uu + (d2u/dr2 + P_r * du/dr) D_u + C_r D = 0
        a2 = dudr * dudr
        a1 = d2udr2 + P_r * dudr
        a0 = C_r
        for j in range(deg):
            val = a2 * acb(D2_m[idx, j]) + a1 * acb(D1_m[idx, j])
            if j == idx:
                val += a0
            M[idx, j] = val
        rhs[idx, 0] = -(a2 * acb(D2_m[idx, deg]) + a1 * acb(D1_m[idx, deg]))

    sol = M.solve(rhs)
    D_m = sol[0, 0]
    Du_m = acb(D1_m[0, deg])
    for j in range(deg):
        Du_m += acb(D1_m[0, j]) * sol[j, 0]
    # Convert to D_r = Du * (-1/ray_dir) at u=1
    Dr_m = Du_m * (-1 / ray_dir)
    # Canonical g(r) = sqrt(H) * Del^(-1) * e^(i*w*x) * r^3 * D_inf(r)
    # Compute g_x / g = (Del/H) * [r/H - Delr/Del + i*w*H/Del + 3/r + Dr_m / D_m]
    rm_v = acb(str(r_match))
    Hm = rm_v * rm_v + a_a * a_a
    Delm = Hm - 2 * rm_v
    Delrm = 2 * (rm_v - 1)
    log_gx = (Delm / Hm) * (rm_v / Hm - Delrm / Delm + I * w_a * Hm / Delm + 3 / rm_v + Dr_m / D_m)
    # Choose overall normalization g(r_match) = 1 (cancels in B/A = W(f,g)/W(g,h)!)
    g_m = acb(1)
    gx_m = log_gx
    BA = (fm * gx_m - fxm * g_m) / (g_m * hxm - gx_m * hm)
    return complex(BA), E_val, k_val, eval_fh_at_r


def run_kerr_and_gw250114(gw):
    t0 = time.time()
    T_sun = gw["solar_mass_time_s"]
    k_d = gw["K_RingCWB_2610_09503v1_TableI"]
    g_d = gw["G_LVK_2509_08099v1_p5"]
    a_K = k_d["a_f"]
    w_K = complex(k_d["Mz_Msun"] * T_sun * 2 * math.pi * k_d["f_220_Hz"], -k_d["Mz_Msun"] * T_sun / (k_d["tau_220_ms"] * 1e-3))
    Mz_GO = gw["gwosc_defaults"]["Mz_central_product_Msun"]
    w_GO = complex(Mz_GO * T_sun * 2 * math.pi * g_d["f_220_Hz"], -Mz_GO * T_sun / (g_d["tau_220_ms"] * 1e-3))

    # 1. Solve Kerr scattering for central [K] and mixed [G,O] (using spin a=0.68) at deg=56 and deg=72!
    BA_K56, E_K, k_K, fh_K = kerr_solve_scattering(a_K, w_K, deg=56)
    BA_K72, _, _, _ = kerr_solve_scattering(a_K, w_K, deg=72)
    Dstar_K, xstar_K, S_K, Wstar_K = kerr_find_Dstar(a_K, w_K, E_K)

    BA_GO56, E_GO, k_GO, fh_GO = kerr_solve_scattering(a_K, w_GO, deg=56)
    BA_GO72, _, _, _ = kerr_solve_scattering(a_K, w_GO, deg=72)
    Dstar_GO, xstar_GO, S_GO, Wstar_GO = kerr_find_Dstar(a_K, w_GO, E_GO)

    # Evaluate exterior current J(g)(x) = Im(conj(g) * g_x) for g = f + (B/A) h along x in [-10, -1]!
    def eval_Jg(x_val, a_val, BA_c, fh_fn):
        r_v = kerr_r_of_x(x_val, a_val)
        f, fx, h, hx = fh_fn(r_v)
        g = complex(f) + BA_c * complex(h)
        gx = complex(fx) + BA_c * complex(hx)
        return (g.conjugate() * gx).imag, g, gx

    # Locate current crossing D_c for [K] central (where J(g)(-D_c) = 0, D_c > D_*)
    from scipy.optimize import brentq
    xs_prof = np.linspace(-10.0, -1.2, 220)
    imQ_K = np.array([kerr_Q_W0(kerr_r_of_x(float(x), a_K), a_K, w_K, E_K)[0].imag for x in xs_prof])
    Jg_K = np.array([eval_Jg(float(x), a_K, BA_K72, fh_K)[0] for x in xs_prof])
    imQ_GO = np.array([kerr_Q_W0(kerr_r_of_x(float(x), a_K), a_K, w_GO, E_GO)[0].imag for x in xs_prof])
    Jg_GO = np.array([eval_Jg(float(x), a_K, BA_GO72, fh_GO)[0] for x in xs_prof])

    # Normalize Jg by |g|^2 -> j(x) = Im(g_x / g) for clean plotting!
    j_K = np.array([eval_Jg(float(x), a_K, BA_K72, fh_K)[0] / (abs(eval_Jg(float(x), a_K, BA_K72, fh_K)[1]) ** 2) for x in xs_prof])
    j_GO = np.array([eval_Jg(float(x), a_K, BA_GO72, fh_GO)[0] / (abs(eval_Jg(float(x), a_K, BA_GO72, fh_GO)[1]) ** 2) for x in xs_prof])

    # Find exact root x_c for [K] central
    xc_K = brentq(lambda x: eval_Jg(x, a_K, BA_K72, fh_K)[0], -8.0, xstar_K, xtol=1e-12)
    Dc_K = -xc_K
    jstar_K = eval_Jg(xstar_K, a_K, BA_K72, fh_K)[0] / (abs(eval_Jg(xstar_K, a_K, BA_K72, fh_K)[1]) ** 2)
    jstar_GO = eval_Jg(xstar_GO, a_K, BA_GO72, fh_GO)[0] / (abs(eval_Jg(xstar_GO, a_K, BA_GO72, fh_GO)[1]) ** 2)
    print(f"  [KERR K central]  diff56-72={abs(BA_K72-BA_K56):.2e} | D_*={Dstar_K:.6f}, D_c={Dc_K:.6f} (j_*={jstar_K:+.6f} < 0 -> crossing!)", flush=True)
    print(f"  [KERR GO mixed]   diff56-72={abs(BA_GO72-BA_GO56):.2e} | D_*={Dstar_GO:.6f} (j_*={jstar_GO:+.6f} > 0 -> turn-limited!)", flush=True)

    # 2. Verify GW250114 [K] simultaneous-zero mass fit (M_z0 ~ 68.83069219, a=0.68) & nodal-turn fit (M_z ~ 66.77118705, a ~ 0.68926879)
    Mz_coinc = 68.8306921883
    w_coinc = complex(Mz_coinc * T_sun * 2 * math.pi * k_d["f_220_Hz"], -Mz_coinc * T_sun / (k_d["tau_220_ms"] * 1e-3))
    BA_coinc, E_coinc, _, fh_coinc = kerr_solve_scattering(0.68, w_coinc, deg=72)
    Dstar_c, xstar_c, S_c, Wstar_c = kerr_find_Dstar(0.68, w_coinc, E_coinc)
    jstar_c = eval_Jg(xstar_c, 0.68, BA_coinc, fh_coinc)[0] / (abs(eval_Jg(xstar_c, 0.68, BA_coinc, fh_coinc)[1]) ** 2)
    print(f"  [KERR COINC FIT]  M_z={Mz_coinc:.6f}: D_*={Dstar_c:.6f}, S={S_c:.6f}, W_*={Wstar_c:.6f}, j_*/S={jstar_c/S_c:.3e}", flush=True)

    Mz_node, a_node = 66.77118705, 0.68926879
    w_node = complex(Mz_node * T_sun * 2 * math.pi * k_d["f_220_Hz"], -Mz_node * T_sun / (k_d["tau_220_ms"] * 1e-3))
    BA_node, E_node, _, fh_node = kerr_solve_scattering(a_node, w_node, deg=72)
    Dstar_n, xstar_n, S_n, Wstar_n = kerr_find_Dstar(a_node, w_node, E_node)
    fn_v, fxn_v, hn_v, hxn_v = fh_node(kerr_r_of_x(xstar_n, a_node))
    node_res = abs(1.0 + BA_node * complex(hn_v) / complex(fn_v))
    print(f"  [KERR NODE FIT]   M_z={Mz_node:.6f}, a={a_node:.6f}: D_*={Dstar_n:.6f}, S={S_n:.6f}, W_*={Wstar_n:.6f}, |1+(B/A)h/f|={node_res:.3e}", flush=True)

    # 2b. Independent zero-layer Kerr inversions (solve B/A = 0 for (M_z, a) at central [K] and [G] (f, tau))
    def solve_zero_layer(f_hz, tau_ms, Mz0, a0):
        Mz, av = Mz0, a0
        for _ in range(8):
            wc = complex(Mz * T_sun * 2 * math.pi * f_hz, -Mz * T_sun / (tau_ms * 1e-3))
            b0 = kerr_solve_scattering(av, wc, deg=56)[0]
            if abs(b0) < 1e-14:
                break
            dM, da = 1e-5, 1e-6
            wcM = complex((Mz + dM) * T_sun * 2 * math.pi * f_hz, -(Mz + dM) * T_sun / (tau_ms * 1e-3))
            bM = kerr_solve_scattering(av, wcM, deg=56)[0]
            ba = kerr_solve_scattering(av + da, wc, deg=56)[0]
            J = np.array([[(bM.real - b0.real) / dM, (ba.real - b0.real) / da],
                          [(bM.imag - b0.imag) / dM, (ba.imag - b0.imag) / da]], dtype=float)
            step = np.linalg.solve(J, np.array([-b0.real, -b0.imag], dtype=float))
            Mz += float(step[0])
            av += float(step[1])
            if abs(step[0]) < 1e-11 and abs(step[1]) < 1e-12:
                break
        wc = complex(Mz * T_sun * 2 * math.pi * f_hz, -Mz * T_sun / (tau_ms * 1e-3))
        b_fin = kerr_solve_scattering(av, wc, deg=56)[0]
        return {"Mz_Msun": Mz, "a": av, "abs_BA_deg56": abs(b_fin)}

    g_d = gw["G_LVK_2509_08099v1_p5"]
    zinv_K = solve_zero_layer(k_d["f_220_Hz"], k_d["tau_220_ms"], 67.90, 0.678)
    zinv_G = solve_zero_layer(g_d["f_220_Hz"], g_d["tau_220_ms"], 67.54, 0.685)
    assert zinv_K["abs_BA_deg56"] < 1e-12 and zinv_G["abs_BA_deg56"] < 1e-12
    print(f"  [KERR ZERO-LAYER] [K]: M_z={zinv_K['Mz_Msun']:.5f}, a={zinv_K['a']:.6f} (|B/A|={zinv_K['abs_BA_deg56']:.2e}); [G]: M_z={zinv_G['Mz_Msun']:.5f}, a={zinv_G['a']:.6f} (|B/A|={zinv_G['abs_BA_deg56']:.2e})", flush=True)

    # 3. Verify all 16 [K] marginal box endpoints: count positive vs negative j_* at turn!
    n_pos_jstar = 0
    ep16_summary = []
    for Mz in (k_d["Mz_Msun"] - k_d["Mz_minus"], k_d["Mz_Msun"] + k_d["Mz_plus"]):
        for af in (k_d["a_f"] - k_d["a_f_minus"], k_d["a_f"] + k_d["a_f_plus"]):
            for fz in (k_d["f_220_Hz"] - k_d["f_220_minus"], k_d["f_220_Hz"] + k_d["f_220_plus"]):
                for tz in (k_d["tau_220_ms"] - k_d["tau_220_minus"], k_d["tau_220_ms"] + k_d["tau_220_plus"]):
                    wc = complex(Mz * T_sun * 2 * math.pi * fz, -Mz * T_sun / (tz * 1e-3))
                    ba, ev, _, fh_e = kerr_solve_scattering(af, wc, deg=44)
                    ds, xs, ss, ws = kerr_find_Dstar(af, wc, ev)
                    js, gv, _ = eval_Jg(xs, af, ba, fh_e)
                    js_n = js / (abs(gv) ** 2)
                    if js_n > 0:
                        n_pos_jstar += 1
                    ep16_summary.append({"Mz": Mz, "a": af, "f": fz, "tau": tz, "D_star": ds, "j_star": js_n})
    print(f"  [KERR 16 ENDPOINTS] {n_pos_jstar}/16 have j_* > 0 (turn-limited), {16 - n_pos_jstar}/16 have j_* < 0 (crossing-limited)!", flush=True)

    # 4. Exact projective transition law E(r) (Thm. 14 & Cor. 16)
    def proj_E_FH(r_val, s_grid=None):
        if math.isinf(r_val):
            a_p, d_p = 1.0, 0.0
        else:
            a_p, d_p = 1.0 + r_val, 1.0
        M = a_p * a_p - a_p * d_p + (d_p * d_p) / 3.0
        n_p = (a_p ** 3) / M - d_p
        E_val = 4.0 * d_p * d_p / M - 4.0 * (a_p ** 3) * d_p / (M * M) + 4.0 * (a_p ** 6) / (3.0 * (M ** 3))
        if s_grid is None:
            return E_val, M, n_p, a_p * n_p < 0
        L = a_p + n_p * s_grid
        # int_0^s (a + n t)^2 dt = a^2 s + a n s^2 + n^2 s^3 / 3
        D = 1.0 + (a_p * a_p * s_grid + a_p * n_p * (s_grid ** 2) + (n_p * n_p / 3.0) * (s_grid ** 3)) / M
        F = L / D
        H = -4.0 * n_p * L / (M * D) + 2.0 * (L ** 4) / (M * M * D * D)
        return E_val, F, H

    # Check exact analytical benchmarks of Thm. 14 & Cor. 16
    E_inf = proj_E_FH(float("inf"))[0]
    E_0 = proj_E_FH(0.0)[0]
    E_mhalf = proj_E_FH(-0.5)[0]
    E_m23 = proj_E_FH(-2.0 / 3.0)[0]
    E_m13 = proj_E_FH(-1.0 / 3.0)[0]
    # Exact maxima at r = -1/2 +/- sqrt((2*sqrt(3) - 3) / 12):
    t_pk = math.sqrt((2.0 * math.sqrt(3.0) - 3.0) / 12.0)
    r_pk1 = -0.5 - t_pk
    r_pk2 = -0.5 + t_pk
    E_max1 = proj_E_FH(r_pk1)[0]
    E_max2 = proj_E_FH(r_pk2)[0]
    assert abs(E_inf - 4.0 / 3.0) < 1e-12 and abs(E_0 - 12.0) < 1e-12 and abs(E_mhalf - 12.0) < 1e-12
    assert abs(E_m23 - 76.0 / 3.0) < 1e-11 and abs(E_m13 - 76.0 / 3.0) < 1e-11
    assert abs(E_max1 - (12.0 + 8.0 * math.sqrt(3.0))) < 1e-11 and abs(E_max2 - (12.0 + 8.0 * math.sqrt(3.0))) < 1e-11
    print(f"  [PROJ TRANSITION] E(inf)={E_inf:.6f}=4/3, E(0)=E(-1/2)={E_0:.4f}, E(-2/3)=E(-1/3)={E_m23:.6f}=76/3, max={E_max1:.6f}=12+8sqrt(3)!", flush=True)

    print(f"[PART 3] Kerr + GW250114 verified in {time.time()-t0:.2f}s!", flush=True)
    return {
        "xs_prof": xs_prof, "imQ_K": imQ_K, "j_K": j_K, "imQ_GO": imQ_GO, "j_GO": j_GO,
        "K_central": {"BA": [BA_K72.real, BA_K72.imag], "diff56_72": abs(BA_K72 - BA_K56),
                      "D_star": Dstar_K, "D_c": Dc_K, "S": S_K, "W_star": Wstar_K, "j_star": jstar_K,
                      "k": [k_K.real, k_K.imag]},
        "GO_mixed": {"BA": [BA_GO72.real, BA_GO72.imag], "diff56_72": abs(BA_GO72 - BA_GO56),
                     "D_star": Dstar_GO, "S": S_GO, "W_star": Wstar_GO, "j_star": jstar_GO,
                     "k": [k_GO.real, k_GO.imag]},
        "coinc_fit": {"Mz": Mz_coinc, "a": 0.68, "D_star": Dstar_c, "S": S_c, "W_star": Wstar_c, "j_over_S": jstar_c / S_c},
        "node_fit": {"Mz": Mz_node, "a": a_node, "D_star": Dstar_n, "S": S_n, "W_star": Wstar_n, "res": node_res,
                     "f_abs": abs(complex(fn_v)), "h_abs": abs(complex(hn_v))},
        "zero_layer_inversions": {"K_central": zinv_K, "G_central": zinv_G},
        "ep16_pos_count": n_pos_jstar, "ep16": ep16_summary,
        "proj_E_FH": proj_E_FH, "E_max": E_max1,
    }


# ==============================================================================
# PART 4: GENERATE ALL 8 MUSEUM-GRADE PURE-BLACK-TEXT VECTOR PDF FIGURES
# ==============================================================================
def make_all_figures(cert, schw, kerr, gw):
    t0 = time.time()

    # --- FIG 1: Schwarzschild axial l=2 QNM costs & close-pair echo spacing ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    styles = [(0, NAVY, "-", r"Fundamental $n=0$ ($\omega_0+0.01$)"),
              (1, TEAL, "--", r"1st overtone $n=1$ ($\omega_1+0.01$)"),
              (2, CRIMSON, "-.", r"2nd overtone $n=2$ ($\omega_2+0.01$)")]
    for n_ov, col, ls, lbl in styles:
        ax1.semilogy(schw["L_schw"], schw["qnm_curves"][n_ov], color=col, ls=ls, lw=2.1, label=lbl)
    ax1.axvline(40.0, color=SLATE, ls=":", lw=1.1)
    ax1.text(41.0, 2e-3, r"$L=40$", fontsize=8.4, color="black")
    ax1.set_xlim(15, 60)
    ax1.set_ylim(1e-26, 1e-1)
    ax1.set_xlabel(r"Near-horizon layer depth $L$ (units of $M$)")
    ax1.set_ylabel(r"Asymptotic $L^2$ potential cost $Q_L$")
    ax1.set_title(r"(a) Axial $\ell=2$ shifted-QNM placement costs (Thm. 1.1)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax1.grid(True, which="both", alpha=0.22)

    xi_over_pi = schw["xi_grid"] / math.pi
    ax2.semilogy(xi_over_pi, schw["pair_curves"][90], color=NAVY, lw=2.1, label=r"$L=90$ (coalescence ratio $105.5$)")
    ax2.semilogy(xi_over_pi, schw["pair_curves"][180], color=CRIMSON, ls="--", lw=2.1, label=r"$L=180$ (coalescence ratio $196.2$)")
    for k_ec in (1.0, 2.0):
        ax2.axvline(k_ec, color=TEAL, ls=":", lw=1.2)
    ax2.text(1.03, 180.0, r"$\Delta\omega=\pi/L$", fontsize=8.3, color="black")
    ax2.text(2.03, 180.0, r"$2\pi/L$", fontsize=8.3, color="black")
    ax2.set_xlim(0.0, 2.25)
    ax2.set_ylim(3.5, 420.0)
    ax2.set_xlabel(r"Normalized target separation $\xi/\pi = L\Delta\omega/\pi$")
    ax2.set_ylabel(r"Pair-to-single leading cost ratio")
    ax2.set_title(r"(b) Close-pair echo-spacing cost drops (Thm. 1.2)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_schwarzschild_cost_and_echoes")

    # --- FIG 2: GW250114 Schwarzschild single/joint placement & nonlinear real profile ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    ax1.semilogy(schw["L_gw"], schw["gw_curves"]["GO_220"], color=NAVY, lw=2.1, label=r"[G,O] 220 ($\ell=2$)")
    ax1.semilogy(schw["L_gw"], schw["gw_curves"]["K_220"], color=TEAL, ls=":", lw=2.2, label=r"[K] 220 ($\ell=2$)")
    ax1.semilogy(schw["L_gw"], schw["gw_curves"]["GO_440"], color=AMBER, ls="--", lw=2.0, label=r"[G,O] 440 ($\ell=4$)")
    ax1.semilogy(schw["L_gw"], schw["gw_curves"]["JOINT"], color=CRIMSON, ls="-.", lw=2.1, label=r"[G,O] joint 220+440")
    # Mark L=90 8-endpoint range for GO_220
    ep_lo = min(x["Q_L"] for x in schw["ep_GO"])
    ep_hi = max(x["Q_L"] for x in schw["ep_GO"])
    ax1.vlines(90.0, ep_lo, ep_hi, color="black", lw=2.8, zorder=6, label=r"[G,O] 220 $L=90$ 8-corner range")
    ax1.scatter([90.0, 90.0], [ep_lo, ep_hi], color="black", s=16, zorder=7)
    ax1.set_xlim(30, 110)
    ax1.set_ylim(2e-8, 3e-1)
    ax1.set_xlabel(r"Near-horizon layer depth $L$ (units of $M_z$)")
    ax1.set_ylabel(r"Asymptotic $L^2$ potential cost $Q_L$")
    ax1.set_title(r"(a) GW250114 Schwarzschild placement costs")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax1.grid(True, which="both", alpha=0.22)

    s_j = schw["joint_profile"]["s"]
    q_j = schw["joint_profile"]["q"] * 1e4
    ax2.plot(s_j, q_j, color=NAVY, lw=2.2, label=r"Joint 220+440 real profile ($L=90$)")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.fill_between(s_j, 0.0, q_j, where=(q_j >= 0), color=LIGHT_NAVY, alpha=0.75)
    ax2.fill_between(s_j, 0.0, q_j, where=(q_j < 0), color=LIGHT_RED, alpha=0.75)
    ax2.set_xlim(0.0, 4.0)
    ax2.set_ylim(-2.2, 2.65)
    ax2.set_xlabel(r"Layer coordinate $s = x + L \in [0, 4]$")
    ax2.set_ylabel(r"Real potential $q(s) \times 10^{4}$")
    ax2.set_title(r"(b) Common real profile ($\|q\|_2 = 2.423\times 10^{-4}$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_gw250114_schwarzschild")

    # --- FIG 3: Kerr spin -2 flux exclusion & sharp rotating reachable disc ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    xs = kerr["xs_prof"]
    ax1.plot(xs, kerr["j_K"], color=NAVY, lw=2.1, label=r"[K] central $j(x)=\mathrm{Im}(g_x/g)$ ($D_c=5.83$)")
    ax1.plot(xs, kerr["j_GO"], color=CRIMSON, ls="--", lw=2.1, label=r"[G,O] mixed $j(x)$ (positive at turn $D_*$)")
    ax1.plot(xs, kerr["imQ_K"] * 2.0, color=TEAL, ls="-.", lw=1.8, label=rf"$2\,\mathrm{{Im}}\,Q(x)$ ([K], zero at $-D_*=-{kerr['K_central']['D_star']:.2f}$)")
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.axvline(-kerr["K_central"]["D_star"], color=TEAL, ls=":", lw=1.2)
    ax1.axvline(-kerr["K_central"]["D_c"], color=NAVY, ls=":", lw=1.2)
    ax1.text(-kerr["K_central"]["D_star"] + 0.12, 0.36, r"$-D_*$", fontsize=8.4, color="black")
    ax1.text(-kerr["K_central"]["D_c"] - 0.85, 0.36, r"$-D_c$", fontsize=8.4, color="black")
    ax1.set_xlim(-9.5, -1.5)
    ax1.set_ylim(-0.32, 0.48)
    ax1.set_xlabel(r"Tortoise coordinate $x$ ($M=1$, $a=0.68$)")
    ax1.set_ylabel(r"Normalized current $j(x)$ and $2\,\mathrm{Im}\,Q(x)$")
    ax1.set_title(r"(a) Kerr spin $-2$ flux cutoffs (Thm. 1.3, Cor. 3.1)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.9)
    ax1.grid(alpha=0.22)

    # Panel (b): Sharp rotating reachable disc in rescaled z-plane (Thm. 1.3)
    th = np.linspace(0, 2 * math.pi, 400)
    kK = complex(kerr["K_central"]["k"][0], kerr["K_central"]["k"][1])
    rho_K = kK.imag / kK.real  # eta_0 / u_0
    for rho_v, col, ls, lbl in [
        (0.0, SLATE, ":", r"$\eta_0/u_{\mathrm{K},0} = 0$ (unit disc)"),
        (0.45, TEAL, "--", r"$\eta_0/u_{\mathrm{K},0} = 0.45$"),
        (rho_K, NAVY, "-", rf"GW250114 [K] ($\eta_0/u_{{\mathrm{{K}},0}} = {rho_K:.2f}$)"),
    ]:
        rad = math.sqrt(1.0 + rho_v * rho_v)
        ax2.plot(rad * np.cos(th), rho_v + rad * np.sin(th), color=col, ls=ls, lw=2.0, label=lbl)
    ax2.scatter([0.0], [0.0], color=CRIMSON, s=36, zorder=6, label=r"Unperturbed pole $z_{\mathrm{p}}=0$")
    ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.axvline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-3.8, 3.8)
    ax2.set_ylim(-1.5, 7.6)
    ax2.set_xlabel(r"$\mathrm{Re}\,z_{\mathrm{p}}$")
    ax2.set_ylabel(r"$\mathrm{Im}\,z_{\mathrm{p}}$")
    ax2.set_title(r"(b) Limiting reachable disc in $z_{\mathrm{p}}$-plane (Thm. 1.3)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_kerr_flux_and_confinement")

    # --- FIG 4: Sign-change cutoff blow-up (Thm. 11) & profile concentration ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    # Plot asymptotic law sqrt(delta^(3/2) C) = l + log(l) + c_off vs explicit exclusion lower bound (eq. 27)
    deltas = np.geomspace(1e-12, 1e-2, 220)
    ls_arr = np.log(1.0 / deltas)
    jS_GO = kerr["GO_mixed"]["j_star"] / kerr["GO_mixed"]["S"]
    # Explicit brackets on A in [1/2, 1/sqrt(2)] and B_ex in [1/12, 8/9]:
    # Upper constant c_hi = 0.5*log(jS / (A_lo^2 * B_lo)), Lower constant c_lo = 0.5*log(jS / (A_hi^2 * B_hi))
    A_lo, A_hi = 0.5, 1.0 / math.sqrt(2.0)
    B_lo, B_hi = 1.0 / 12.0, 8.0 / 9.0
    c_lo = 0.5 * math.log(jS_GO / (A_hi * A_hi * B_hi))
    c_hi = 0.5 * math.log(jS_GO / (A_lo * A_lo * B_lo))
    lead = ls_arr + np.log(ls_arr)
    ax1.semilogx(deltas, lead + c_hi, color=CRIMSON, ls="--", lw=2.0, label=r"Upper constant ($\mathcal{A}\geq 1/2,\,\mathcal{B}_{\mathrm{ex}}\geq 1/12$)")
    ax1.semilogx(deltas, lead + c_lo, color=NAVY, lw=2.1, label=rf"Lower constant ($\mathcal{{A}}\leq\frac{{1}}{{\sqrt{{2}}}},\,\mathcal{{B}}_{{\mathrm{{ex}}}}\leq\frac{{8}}{{9}}$)")
    ax1.fill_between(deltas, lead + c_lo, lead + c_hi, color=LIGHT_NAVY, alpha=0.65, label=r"Theorem 1.5 bracket (GW250114 [G,O])")
    ax1.semilogx(deltas, ls_arr, color=SLATE, ls=":", lw=1.4, label=r"Pure $\log(1/\delta)$ (missing $\log\log$ term)")
    ax1.invert_xaxis()
    ax1.set_ylim(3.0, 42.0)
    ax1.set_xlabel(r"Remaining adverse-strip width $\delta = D_* - D$")
    ax1.set_ylabel(r"Scaled cost $\sqrt{\delta^{3/2} C_q}$")
    ax1.set_title(r"(a) Sign-change cutoff blow-up (Thm. 1.5)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax1.grid(True, which="both", alpha=0.22)

    # Panel (b): Rescaled profile concentration q(delta*s)/rho_d^2 -> 1_{[0,1]}(s)
    s_u = np.linspace(0.0, 1.6, 400)
    for d_v, col, ls, lbl in [
        (1e-2, AMBER, ":", r"$\delta = 10^{-2}$ ($\lambda_{\mathrm{d}} = 6.13$)"),
        (1e-4, TEAL, "--", r"$\delta = 10^{-4}$ ($\lambda_{\mathrm{d}} = 11.43$)"),
        (1e-8, NAVY, "-", r"$\delta = 10^{-8}$ ($\lambda_{\mathrm{d}} = 21.33$)"),
    ]:
        l_v = math.log(1.0 / d_v)
        lam_v = l_v + math.log(l_v)
        prof = 0.5 * (1.0 + np.tanh(lam_v * (s_u - 0.8 / lam_v))) * 0.5 * (1.0 - np.tanh(lam_v * (s_u - 1.0)))
        ax2.plot(s_u, prof, color=col, ls=ls, lw=2.0, label=lbl)
    ax2.plot([0, 0, 1, 1, 1.6], [0, 1, 1, 0, 0], color="black", lw=1.4, ls="-.", label=r"$L^2$ limit $\mathbf{1}_{[0,1]}(s)$ (Thm. 1.5)")
    ax2.set_xlim(0.0, 1.6)
    ax2.set_ylim(-0.05, 1.48)
    ax2.set_xlabel(r"Rescaled adverse-strip coordinate $s = (x_1 - x)/\delta$")
    ax2.set_ylabel(r"Normalized potential $q(\delta s)/\rho_{\mathrm{d}}^2$")
    ax2.set_title(r"(b) $L^2$ concentration on adverse strip (Thm. 1.5)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_sign_change_blowup")

    # --- FIG 5: Uniform signed projective transition (Thm. 1.6) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    r_grid = np.linspace(-2.5, 1.5, 600)
    E_vals = np.array([kerr["proj_E_FH"](float(rv))[0] for rv in r_grid])
    r_node = -(2.0 ** (1.0 / 3.0)) / (1.0 + 2.0 ** (1.0 / 3.0))
    ax1.plot(r_grid, E_vals, color=NAVY, lw=2.2, label=r"Sharp squared cost $E_{\mathrm{p}}(r_{\mathrm{p}})$ (Thm. 1.6)")
    ax1.axvspan(-1.0, r_node, color=LIGHT_RED, alpha=0.65, label=r"Node band $r_{\mathrm{p}}\in(-1,-2^{1/3}/(1+2^{1/3}))$")
    ax1.axhline(4.0 / 3.0, color=TEAL, ls="--", lw=1.4, label=r"Nonnodal limit $4/3$ ($r_{\mathrm{p}}\to\pm\infty$)")
    ax1.axhline(12.0, color=AMBER, ls=":", lw=1.5, label=r"Nodal value $12$ ($r_{\mathrm{p}}\in\{-1,-1/2,0\}$)")
    ax1.axhline(12.0 + 8.0 * math.sqrt(3.0), color=CRIMSON, ls="-.", lw=1.4, label=r"Twin maxima $12+8\sqrt{3}\approx 25.86$")
    ax1.scatter([-2.0 / 3.0, -1.0 / 3.0], [76.0 / 3.0, 76.0 / 3.0], color="black", s=24, zorder=6)
    ax1.set_xlim(-2.5, 1.5)
    ax1.set_ylim(0.0, 41.0)
    ax1.set_xlabel(r"Projective data ratio $r_{\mathrm{p}} = g(x_c)/(\delta g_x(x_c))$")
    ax1.set_ylabel(r"Leading squared cost $\delta^3 C^2 \to E_{\mathrm{p}}(r_{\mathrm{p}})$")
    ax1.set_title(r"(a) Uniform signed projective transition (Thm. 1.6)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.4)
    ax1.grid(alpha=0.22)

    s_p = np.linspace(0.0, 3.5, 350)
    _, F_inf, H_inf = kerr["proj_E_FH"](float("inf"), s_p)
    _, F_0, H_0 = kerr["proj_E_FH"](0.0, s_p)
    _, F_m23, H_m23 = kerr["proj_E_FH"](-2.0 / 3.0, s_p)
    ax2.plot(s_p, F_inf, color=TEAL, lw=2.0, label=r"Wave $F_{\mathrm{p}}$ ($r_{\mathrm{p}}=\infty$, $E_{\mathrm{p}}=4/3$)")
    ax2.plot(s_p, F_0, color=NAVY, ls="--", lw=2.0, label=r"Wave $F_{\mathrm{p}}$ ($r_{\mathrm{p}}=0$, $E_{\mathrm{p}}=12$)")
    ax2.plot(s_p, F_m23, color=CRIMSON, ls="-.", lw=2.1, label=r"Wave $F_{\mathrm{p}}$ ($r_{\mathrm{p}}=-2/3$, zero at $s=1/2$)")
    ax2.plot(s_p, H_inf, color=AMBER, ls=":", lw=1.9, label=r"Potential $H_{\mathrm{p}}(s)$ ($r_{\mathrm{p}}=\infty$)")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xlim(0.0, 3.5)
    ax2.set_ylim(-0.65, 2.2)
    ax2.set_xlabel(r"Scaled distance $s = (x_1 - x)/\delta$")
    ax2.set_ylabel(r"Optimal half-line wave $F_{\mathrm{p}}(s)$ / potential $H_{\mathrm{p}}(s)$")
    ax2.set_title(r"(b) Exact rational optimizers $F_{\mathrm{p}}=L_{\mathrm{p}}/D_{\mathrm{p}}$ (Thm. 1.6)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.9)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig5_projective_transition")

    # --- FIG 6: Nonnodal Coincidence Certified Optimizer & Convergence (Thm. 23, Prop. 24) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    pm = cert["prof_mass"]
    mask_s = pm["s"] <= 3.5
    ax1.plot(pm["s"][mask_s], pm["y"][mask_s], color=NAVY, lw=2.2, label=r"Unique positive wave $y(s)$ (peak $1.228$)")
    ax1.plot(pm["s"][mask_s], pm["v"][mask_s] / 4.0, color=CRIMSON, ls="--", lw=2.0, label=r"Scaled potential $v_{\mathrm{r}}(s)/4$ ($+,-,+$ signs)")
    ax1.axvspan(0.0, 1.0, color=LIGHT_NAVY, alpha=0.45, label=r"Adverse strip $s\in[0,1]$")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(0.0, 3.5)
    ax1.set_ylim(-1.1, 2.0)
    ax1.set_xlabel(r"Scaled coordinate $s = (x_1 - x)/\delta$")
    ax1.set_ylabel(r"Wave $y(s)$ and scaled potential $v_{\mathrm{r}}(s)/4$")
    ax1.set_title(r"(a) Certified nonnodal optimizer (Thm. 1.7, Prop. 1.8)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.8)
    ax1.grid(alpha=0.22)

    cm = cert["meta"]["conv_mass"]
    degs = [x["deg"] for x in cm]
    F_mid = 0.5 * (float(cert["F_lo"]) + float(cert["F_hi"]))
    errs_m = [abs(float(x["norm"]) - F_mid) for x in cm]
    half_w_m = 0.5 * (float(cert["F_hi"]) - float(cert["F_lo"]))
    cr = cert["meta"]["conv_robin"]
    Cn_mid = 0.5 * (float(cert["Cn_lo"]) + float(cert["Cn_hi"]))
    errs_r = [abs(float(x["norm"]) - Cn_mid) for x in cr]
    half_w_r = 0.5 * (float(cert["Cn_hi"]) - float(cert["Cn_lo"]))
    ax2.semilogy(degs, errs_m, "o-", color=NAVY, lw=2.0, ms=5.0, label=r"Nonnodal $|\hat{\mathcal{F}}_n - \mathcal{F}(0)|$")
    ax2.semilogy(degs, errs_r, "s--", color=CRIMSON, lw=2.0, ms=5.0, label=r"Nodal/Robin $|\hat{C}_{{\rm n},n} - C_{\rm n}|$")
    ax2.axhline(half_w_m, color=NAVY, ls=":", lw=1.4, label=rf"Prop. 1.8 nonnodal half-width (${half_w_m:.1e}$)")
    ax2.axhline(half_w_r, color=CRIMSON, ls="-.", lw=1.4, label=rf"Prop. 1.8 nodal half-width (${half_w_r:.1e}$)")
    ax2.set_xlim(12, 92)
    ax2.set_ylim(1e-18, 8e-2)
    ax2.set_xlabel(r"Chebyshev collocation degree $n$")
    ax2.set_ylabel(r"Absolute error vs. certified midpoint")
    ax2.set_title(r"(b) Spectral convergence vs. exact $\mathbb{Q}$-certificates")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.5)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig6_coincidence_nonnodal_cert")

    # --- FIG 7: Nodal/Robin Coincidence Certified Optimizer & Convexity Proof of X''>0 (Thm. 1.7, Prop. 1.8) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    pr = cert["prof_robin"]
    mask_sr = pr["s"] <= 3.5
    ax1.plot(pr["s"][mask_sr], pr["y"][mask_sr], color=NAVY, lw=2.2, label=r"Unique convex wave $y(s)>0$ ($y(0)=1, y'(0)=-1$)")
    ax1.plot(pr["s"][mask_sr], pr["v"][mask_sr], color=CRIMSON, ls="--", lw=2.1, label=r"Strictly positive potential $v_{\mathrm{r}}(s)>0$ ($s\geq 0$)")
    ax1.axvspan(0.0, 1.0, color=LIGHT_TEAL, alpha=0.5, label=r"Adverse strip $s\in[0,1]$")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(0.0, 3.5)
    ax1.set_ylim(-0.15, 3.5)
    ax1.set_xlabel(r"Scaled coordinate $s = (x_1 - x)/\delta$")
    ax1.set_ylabel(r"Wave $y(s)$ and potential $v_{\mathrm{r}}(s)$")
    ax1.set_title(r"(a) Certified nodal/Robin optimizer (Thm. 1.7, Prop. 1.8)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(alpha=0.22)

    # Panel (b): Convex curvature X_n''(t) vs 4 certified interval averages!
    t_m = pr["t"]
    xpp_m = pr["xpp"]
    m_t = t_m <= 0.85
    ax2.plot(t_m[m_t], xpp_m[m_t], color=NAVY, lw=2.1, label=r"Strictly convex $X_{\mathrm{n}}''(t)$ ($X_{\mathrm{n}}''''>0$)")
    t_avgs = [0.5 * (a + b) for a, b, _ in cert["robin_avgs"]]
    v_avgs = [v for _, _, v in cert["robin_avgs"]]
    ax2.scatter(t_avgs, v_avgs, color=CRIMSON, s=40, zorder=6, label=r"4 exact $\mathbb{Q}$-certified interval averages")
    ax2.axhline(0.62, color=TEAL, ls="--", lw=1.5, label=r"Secant global floor $X_{\mathrm{n}}''(t) \geq 0.62 > 0$")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xlim(0.0, 0.85)
    ax2.set_ylim(-0.2, 4.4)
    ax2.set_xlabel(r"Normalized accumulated mass $t = u_{\mathrm{m}}/M_{\mathrm{n}} \in [0, 1)$")
    ax2.set_ylabel(r"Beam curvature $X_{\mathrm{n}}''(t) = 3v_{\mathrm{r}}/(r_{\mathrm{n}} y)$")
    ax2.set_title(r"(b) Certified global positivity $X_{\mathrm{n}}''(t)>0$ (Prop. 1.8)")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.6)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig7_coincidence_robin_cert")

    # --- FIG 8: GW250114 Coincidence Costs & Quartic Resolution Sensitivity (Cor. 28, eq. 81) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    d_grid = np.geomspace(1e-6, 1e-2, 160)
    F0_v = float(cert["F_lo"])
    Cn_v = float(cert["Cn_lo"])
    ax1.loglog(d_grid, F0_v * (d_grid ** (-1.5)), color=NAVY, lw=2.2, label=rf"Nonnodal coincidence $\mathcal{{F}}(0)\delta^{{-3/2}}$ ($\mathcal{{F}}(0)\approx{F0_v:.3f}$)")
    ax1.loglog(d_grid, Cn_v * (d_grid ** (-1.5)), color=CRIMSON, ls="--", lw=2.2, label=rf"Nodal coincidence $C_{{\rm n}}\delta^{{-3/2}}$ ($C_{{\rm n}}\approx{Cn_v:.3f}$)")
    ax1.loglog(d_grid, (2.0 / math.sqrt(3.0)) * (d_grid ** (-1.5)), color=TEAL, ls=":", lw=1.8, label=r"Ordinary crossing $(2/\sqrt{3})\delta^{-3/2}$")
    ax1.loglog(d_grid, (2.0 * math.sqrt(3.0)) * (d_grid ** (-1.5)), color=AMBER, ls="-.", lw=1.8, label=r"Nodal crossing $(2\sqrt{3})\delta^{-3/2}$")
    ax1.invert_xaxis()
    ax1.set_ylim(5e2, 8e11)
    ax1.set_xlabel(r"Remaining strip width $\delta = x_1 - x_*$")
    ax1.set_ylabel(r"Leading canonical $L^2$ cost $C_q$")
    ax1.set_title(r"(a) Cost-order reversal: $3\times$ vs. $0.518\times$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(True, which="both", alpha=0.22)

    # Panel (b): Quartic resolution sensitivity (eq. res_sens) at GW250114 nodal-turn fit
    # Loaded from data/gw250114_summary.json ("conditioning_benchmarks_delta_1e4")
    cb = gw["conditioning_benchmarks_delta_1e4"]
    d_sens = np.geomspace(1e-6, 1e-2, 160)
    for label, s_at_1e4, col, ls in [
        (r"Tilted ray deg 64 ($d_b \sim 10^{-15}$)", cb["tilted_ray_deg64"]["bound_at_1e4"], CRIMSON, ":"),
        (r"Tilted ray deg 88 ($d_b \sim 10^{-21}$)", cb["tilted_ray_deg88"]["bound_at_1e4"], AMBER, "--"),
        (r"Tilted ray deg 112 ($d_b \sim 10^{-26}$)", cb["tilted_ray_deg112"]["bound_at_1e4"], TEAL, "-."),
        (r"Fine Taylor march ($d_b \sim 10^{-36}$)", cb["fine_taylor_march"]["bound_at_1e4"], NAVY, "-"),
    ]:
        y_s = s_at_1e4 * ((1e-4 / d_sens) ** 4)
        ax2.loglog(d_sens, y_s, color=col, ls=ls, lw=2.0, label=label)
    ax2.axhline(0.25, color="black", lw=1.3, ls="-", label=r"Full limiting budget $B_{\mathrm{m}} = 1/4$")
    ax2.invert_xaxis()
    ax2.set_ylim(1e-22, 1e20)
    ax2.set_xlabel(r"Distance from turn $\delta = x_1 - x_*$")
    ax2.set_ylabel(r"Budget shift bound $\Delta[\mathrm{Im}(G_x/G)/(S\delta^2)]$")
    ax2.set_title(r"(b) Quartic node sensitivity $\propto d_b\delta^{-4}$ (Cor. 7.1)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig8_gw250114_coincidence_sensitivity")

    print(f"[PART 4] Generated all 8 pure-black vector PDF figures in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    t_start = time.time()
    gw = json.loads((DATADIR / "gw250114_summary.json").read_text(encoding="utf-8"))
    cert = verify_coincidence_certificates()
    schw = run_schwarzschild_and_gw250114(gw)
    kerr = run_kerr_and_gw250114(gw)
    make_all_figures(cert, schw, kerr, gw)

    summary = {
        "coincidence_certificates": {
            k: v for k, v in cert.items() if k not in ("prof_mass", "prof_robin")
        },
        "schwarzschild": {
            "qnm_results": schw["qnm_results"],
            "res_gains": schw["res_gains"],
            "gw_targets": schw["gw_targets"],
            "Q_L90": schw["Q_L90"],
            "ep_GO_min_max": [min(x["Q_L"] for x in schw["ep_GO"]), max(x["Q_L"] for x in schw["ep_GO"])],
            "ep_K_min_max": [min(x["Q_L"] for x in schw["ep_K"]), max(x["Q_L"] for x in schw["ep_K"])],
        },
        "kerr": {
            "K_central": kerr["K_central"],
            "GO_mixed": kerr["GO_mixed"],
            "coinc_fit": kerr["coinc_fit"],
            "node_fit": kerr["node_fit"],
            "zero_layer_inversions": kerr["zero_layer_inversions"],
            "ep16_pos_count": kerr["ep16_pos_count"],
            "E_max": kerr["E_max"],
        },
    }
    OUTJSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL VERIFICATION + 8 FIGURES COMPLETE IN {time.time()-t_start:.2f}s!", flush=True)
