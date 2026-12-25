"""Independent C-speed rigorous rational Bernstein certification (via python-flint fmpq/fmpq_poly + arb_mat)
of both coincident-cutoff constants:
  1. Nonnodal coincidence F(0) = C(1,0; 1,1/2)  (Prop. 24 & Cor. 25)
  2. Nodal/Robin coincidence C_n = C(1,1; 1,1/4) (Prop. 27 & strict positivity of X'')

Computes Chebyshev-Lobatto collocation solutions from scratch in flint.arb_mat, rounds to exact
rational polynomial seeds, writes data/mass_seed.csv and data/robin_seed.csv, and certifies
EVERY single lower/upper bound, Bernstein positivity test, mass bracket, and sign test in
EXACT flint.fmpq / flint.fmpq_poly rational arithmetic (zero floating-point trust in the proof).
"""
import os, sys, csv, math, time, json
import flint
from flint import arb, arb_mat, fmpq, fmpq_poly, fmpz

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(OUT_DIR, exist_ok=True)


def fmpq_to_float(q):
    flint.ctx.dps = 30
    return float(arb(q))


def fmpq_isqrt_floor(q, digits=40):
    """Exact floor(10^digits * sqrt(q)) / 10^digits as flint.fmpq, certified <= sqrt(q)."""
    scale = 10 ** (2 * digits)
    qs = q * scale
    num = int(qs.p)
    den = int(qs.q)
    s = math.isqrt(num // den)
    res = fmpq(s, 10 ** digits)
    assert res * res <= q, "floor sqrt violated"
    return res


def power_to_bernstein_fmpq(poly):
    """Exact Bernstein coeffs d_j = sum_{i<=j} C(j,i)/C(n,i) b_i using flint.fmpq."""
    b = list(poly.coeffs())
    n = len(b) - 1
    if n < 0:
        return [fmpq(0)]
    comb_n = [math.comb(n, i) for i in range(n + 1)]
    # Precompute scaled b_i / C(n, i)
    bs = [b[i] / comb_n[i] for i in range(n + 1)]
    # Fast exact Pascal recursion for sum_{i<=j} C(j,i) bs[i]:
    # Note: this is the binomial transform! Wait: direct double loop for n<=352 takes ~0.1s in fmpq
    # Even faster: use exact fmpq_poly composition? Or direct O(n^2) in Python with fmpq:
    # Actually: P(z) = sum_{j=0}^n d_j C(n,j) z^j (1-z)^(n-j).
    # Substitute z = u/(1+u): (1+u)^n P(u/(1+u)) = sum_{j=0}^n d_j C(n,j) u^j!
    # Wait: (1+u)^n P(u/(1+u)) = sum_{i=0}^n b_i u^i (1+u)^(n-i)!
    # Reverse poly Q(x) = x^n P(1/x) = sum b_i x^(n-i), shift Q(1+w) = sum b_i (1+w)^(n-i),
    # then reverse again -> sum_{j=0}^n (d_j C(n,j)) u^j!!
    # Check: coeff of w^k in Q(1+w) is sum_{i=0}^{n-k} b_i C(n-i, k).
    # Reverse (k = n-j): coeff of u^j is sum_{i=0}^j b_i C(n-i, n-j) = sum_{i=0}^j b_i C(n-i, j-i).
    # And C(n-i, j-i) / C(n, j) = (n-i)! j! (n-j)! / ((j-i)! (n-j)! n!) = C(j, i) / C(n, i)!!
    # BOOM!! O(n log^2 n) C-SPEED VIA fmpq_poly COMPOSITION!!
    Q = fmpq_poly(list(reversed(b)))
    # Compose Q(1 + x) in C!
    Qshift = Q(fmpq_poly([1, 1]))
    cs = list(Qshift.coeffs())
    if len(cs) < n + 1:
        cs.extend([fmpq(0)] * (n + 1 - len(cs)))
    # Reverse back and divide by C(n, j)
    return [cs[n - j] / comb_n[j] for j in range(n + 1)]


def bernstein_bounds_fmpq(poly, splits=2):
    """Exact Bernstein min/max on 2^splits equal subintervals of [0,1] via C-speed fmpq_poly reparameterization!"""
    # On [a, b], P(a + (b-a) t) is an fmpq_poly in t in [0,1], whose Bernstein coeffs give exact bounds!
    # Note: this is algebraically IDENTICAL to repeated De Casteljau splitting (exact convex hull on each piece)!
    pieces = 1 << splits
    h = fmpq(1, pieces)
    lo = None
    hi = None
    for k in range(pieces):
        a = fmpq(k, pieces)
        sub = poly(fmpq_poly([a, h]))
        d = power_to_bernstein_fmpq(sub)
        mlo = min(d)
        mhi = max(d)
        lo = mlo if lo is None else min(lo, mlo)
        hi = mhi if hi is None else max(hi, mhi)
    return lo, hi


def L_i_arb(i, z):
    a = arb(15 + i) / 8
    if z == 0:
        return arb(4096) / 945 if i == 0 else arb(0)
    if i == 1:
        return (8 * z * z.log() + z - z ** 9) / (-2)
    elif i == 9:
        return (8 * (z ** 9) * z.log() + z - z ** 9) / 6
    else:
        return (z ** i + (a - 3) * z + (2 - a) * (z ** 9)) / (a * (a - 1) * (a - 2) * (a - 3))


def solve_collocation_arb(mode, n=64, dps=160):
    """C-speed damped Newton collocation for Sec. 32 (mode='mass') or Sec. 36 (mode='robin')."""
    t0 = time.time()
    flint.ctx.dps = dps
    pi = arb.pi()
    zs = [(1 - (pi * j / n).cos()) / 2 for j in range(n + 1)]

    # Build Chebyshev T_k(2z-1) -> power coeffs in arb
    Tpow = [[arb(0)] * (n + 1) for _ in range(n + 1)]
    Tpow[0][0] = arb(1)
    Tpow[1][0] = arb(-1)
    Tpow[1][1] = arb(2)
    for k in range(2, n + 1):
        for i in range(k):
            Tpow[k][i] -= 2 * Tpow[k - 1][i]
            Tpow[k][i + 1] += 4 * Tpow[k - 1][i]
        for i in range(k - 1):
            Tpow[k][i] -= Tpow[k - 2][i]

    Cmat = [[arb(0)] * (n + 1) for _ in range(n + 1)]
    for k in range(n + 1):
        fac = arb(1) / n if (k == 0 or k == n) else arb(2) / n
        for m in range(n + 1):
            j = n - m
            w = arb('0.5') if (m == 0 or m == n) else arb(1)
            Cmat[k][j] = fac * w * (pi * k * m / n).cos()

    # Multiply in C via arb_mat!
    T_m = arb_mat([[Tpow[k][i] for k in range(n + 1)] for i in range(n + 1)])
    C_m = arb_mat(Cmat)
    P_m = T_m * C_m  # P_m[i, j] maps nodal vals[j] -> power coeff d_i

    L_m = arb_mat([[L_i_arb(i, zs[j]) for i in range(n + 1)] for j in range(n + 1)])
    K_m = L_m * P_m  # K_m[j, m] maps nodal fvals[m] -> sum d_i L_i(z_j)

    # Extract Python lists of midpoints (zero radius) for fast Newton assembly
    def mid(x):
        return arb(x.mid())

    Pmat = [[mid(P_m[i, j]) for j in range(n + 1)] for i in range(n + 1)]
    Kmat = [[mid(K_m[i, j]) for j in range(n + 1)] for i in range(n + 1)]

    wI = [mid(sum((arb(8) / (i + 6)) * Pmat[i][m] for i in range(n + 1))) for m in range(n + 1)]
    wQ = [mid(sum((arb(24) / (i + 7) - arb(16) / (i + 15)) * Pmat[i][m] for i in range(n + 1))) for m in range(n + 1)]
    wBR = [mid(sum((arb(8) / (i + 7) - arb(8) / (i + 15)) * Pmat[i][m] for i in range(n + 1))) for m in range(n + 1)]

    c0 = arb(15 * 7 * 9) / 4096
    if mode == 'mass':
        h_val = arb('0.5295')
        k_val = arb('328.0')
        A0_est = (k_val / c0) ** (arb(3) / 8)
        A = [mid(A0_est * (1 - z) + h_val * z) for z in zs]
    else:
        r_val = arb('1.3143266')
        k_val = arb('65.0')
        A0_est = (k_val / c0) ** (arb(3) / 8)
        A = [mid(A0_est * (1 - z) + (r_val ** 3) * z) for z in zs]

    Ntot = n + 3
    p_m53 = -arb(5) / 3
    p_m83 = -arb(8) / 3
    p_m23 = -arb(2) / 3
    p_23 = arb(2) / 3
    p_m13 = -arb(1) / 3
    p_m43 = -arb(4) / 3

    cub_P = [mid(3 * z - 2 * (z ** 9)) for z in zs]
    cub_R = [mid(z - (z ** 9)) for z in zs]

    maxr = arb(1)
    for it in range(35):
        fvals = [mid(a ** p_m53) for a in A]
        dfvals = [mid(p_m53 * (a ** p_m83)) for a in A]
        gvals = [mid(a ** p_m23) for a in A]
        dgvals = [mid(p_m23 * (a ** p_m53)) for a in A]

        res = [arb(0)] * Ntot
        Jrows = [[arb(0)] * Ntot for _ in range(Ntot)]

        if mode == 'mass':
            for j in range(n + 1):
                kf = sum(Kmat[j][m] * fvals[m] for m in range(n + 1))
                res[j] = A[j] - h_val * cub_P[j] - k_val * kf
                row = Jrows[j]
                for m in range(n + 1):
                    row[m] = (arb(1) if j == m else arb(0)) - k_val * Kmat[j][m] * dfvals[m]
                row[n + 1] = -cub_P[j]
                row[n + 2] = -kf

            Ival = sum(wI[m] * gvals[m] for m in range(n + 1))
            res[n + 1] = Ival - (1 - arb('0.5') * (h_val ** p_23))
            for m in range(n + 1):
                Jrows[n + 1][m] = wI[m] * dgvals[m]
            Jrows[n + 1][n + 1] = (arb(1) / 3) * (h_val ** p_m13)

            Qval = sum(wQ[m] * fvals[m] for m in range(n + 1))
            res[n + 2] = k_val * (Qval - arb('0.5') * (h_val ** p_m13)) - 12 * h_val
            for m in range(n + 1):
                Jrows[n + 2][m] = k_val * wQ[m] * dfvals[m]
            Jrows[n + 2][n + 1] = k_val * (arb(1) / 6) * (h_val ** p_m43) - 12
            Jrows[n + 2][n + 2] = Qval - arb('0.5') * (h_val ** p_m13)
        else:
            r2 = r_val * r_val
            r3 = r2 * r_val
            for j in range(n + 1):
                cub = r3 * cub_P[j] - 3 * r_val * cub_R[j]
                dcub = 3 * r2 * cub_P[j] - 3 * cub_R[j]
                kf = sum(Kmat[j][m] * fvals[m] for m in range(n + 1))
                res[j] = A[j] - cub - k_val * kf
                row = Jrows[j]
                for m in range(n + 1):
                    row[m] = (arb(1) if j == m else arb(0)) - k_val * Kmat[j][m] * dfvals[m]
                row[n + 1] = -dcub
                row[n + 2] = -kf

            Ival = sum(wI[m] * gvals[m] for m in range(n + 1))
            res[n + 1] = Ival - (1 - r2 / 4)
            for m in range(n + 1):
                Jrows[n + 1][m] = wI[m] * dgvals[m]
            Jrows[n + 1][n + 1] = r_val / 2

            Qval = sum(wQ[m] * fvals[m] for m in range(n + 1))
            BRval = sum(wBR[m] * fvals[m] for m in range(n + 1))
            bracket = Qval - BRval / r2 - arb(1) / (4 * r_val)
            res[n + 2] = k_val * bracket - (12 * r3 - 24 * r_val + 12 / r_val)
            for m in range(n + 1):
                Jrows[n + 2][m] = k_val * (wQ[m] - wBR[m] / r2) * dfvals[m]
            Jrows[n + 2][n + 1] = k_val * (2 * BRval / r3 + arb(1) / (4 * r2)) - (36 * r2 - 24 - 12 / r2)
            Jrows[n + 2][n + 2] = bracket

        maxr = max(float(abs(x)) for x in res)
        if maxr < 1e-100:
            break
        Jmat = arb_mat(Jrows)
        rhs = arb_mat([[-x] for x in res])
        step_m = Jmat.solve(rhs)
        step = [mid(step_m[i, 0]) for i in range(Ntot)]

        alpha = arb(1)
        for _ in range(25):
            A_new = [mid(A[j] + alpha * step[j]) for j in range(n + 1)]
            if mode == 'mass':
                h_new = mid(h_val + alpha * step[n + 1])
                k_new = mid(k_val + alpha * step[n + 2])
                ok = all(float(a) > 1e-4 for a in A_new) and 0.2 < float(h_new) < 1.0 and float(k_new) > 1.0
            else:
                r_new = mid(r_val + alpha * step[n + 1])
                k_new = mid(k_val + alpha * step[n + 2])
                ok = all(float(a) > 1e-4 for a in A_new) and 0.5 < float(r_new) < 1.95 and float(k_new) > 1.0
            if ok:
                break
            alpha /= 2
        A = A_new
        if mode == 'mass':
            h_val, k_val = h_new, k_new
        else:
            r_val, k_val = r_new, k_new

    Cvals = [mid(a ** p_m13) for a in A]
    Apow = [mid(sum(Pmat[i][m] * A[m] for m in range(n + 1))) for i in range(n + 1)]
    Cpow = [mid(sum(Pmat[i][m] * Cvals[m] for m in range(n + 1))) for i in range(n + 1)]

    # Check half-angle source discrepancy
    d_src = [mid(sum(Pmat[i][m] * (A[m] ** p_m53) for m in range(n + 1))) for i in range(n + 1)]
    max_half_err = 0.0
    for j in range(n):
        zh = (1 - (pi * (j + arb('0.5')) / n).cos()) / 2
        # Evaluate sum d_i zh^i and A_rec(zh)
        src_val = arb(0)
        zp = arb(1)
        k_sum = arb(0)
        for i in range(n + 1):
            src_val += d_src[i] * zp
            k_sum += d_src[i] * L_i_arb(i, zh)
            zp *= zh
        if mode == 'mass':
            A_rec = h_val * (3 * zh - 2 * (zh ** 9)) + k_val * k_sum
        else:
            A_rec = (r_val ** 3) * (3 * zh - 2 * (zh ** 9)) - 3 * r_val * (zh - (zh ** 9)) + k_val * k_sum
        err = float(abs((A_rec ** (arb(5) / 3)) * src_val - 1))
        if err > max_half_err:
            max_half_err = err

    dt = time.time() - t0
    if mode == 'mass':
        M = h_val ** (-p_23)
        lam = k_val / (3 * M)
        E = lam * (M - 1) / 3
        norm = E.sqrt()
        r_out = h_val ** (arb(1) / 3)
        print(f"[MASS  n={n:2d}] it={it:2d} maxr={maxr:.2e} half_err={max_half_err:.3e} dt={dt:.2f}s | norm={norm.str(18, radius=False)} M={M.str(11, radius=False)} r={r_out.str(14, radius=False)}", flush=True)
        return Apow, Cpow, r_out, k_val, norm, max_half_err
    else:
        M = 1 / (r_val * r_val)
        BRval = sum(wBR[m] * (A[m] ** p_m53) for m in range(n + 1))
        p0 = (r_val / 3) * (k_val * BRval - 6 * (r_val ** 3) + 12 * r_val)
        norm = abs(p0) / arb(3).sqrt()
        print(f"[ROBIN n={n:2d}] it={it:2d} maxr={maxr:.2e} half_err={max_half_err:.3e} dt={dt:.2f}s | C_n ={norm.str(19, radius=False)} M={M.str(11, radius=False)} r0={r_val.str(15, radius=False)}", flush=True)
        return Apow, Cpow, r_val, k_val, norm, max_half_err


def arb_round_int(x, scale_pow10):
    """Round an arb midpoint to nearest Python int after multiplying by 10^scale_pow10."""
    flint.ctx.dps = max(flint.ctx.dps, scale_pow10 + 40)
    y = x * (arb(10) ** scale_pow10)
    # Round to nearest integer string via arb
    s = y.str(scale_pow10 + 30, radius=False)
    # Parse decimal string safely via Decimal or split
    from decimal import Decimal, ROUND_HALF_EVEN
    d = Decimal(s)
    return int(d.to_integral_value(rounding=ROUND_HALF_EVEN))


def int_z5(poly, mul=8):
    """Exact integral mul * int_0^1 z^5 poly(z) dz in flint.fmpq."""
    cs = poly.coeffs()
    s = fmpq(0)
    for i, c in enumerate(cs):
        if c:
            s += c * fmpq(mul, i + 6)
    return s


def certify_mass_fmpq(Apow_arb, Cpow_arb, r_arb, scale_exp=36):
    t0 = time.time()
    flint.ctx.dps = 180
    scale = 10 ** scale_exp
    r_num = arb_round_int(r_arb, 12)
    r_q = fmpq(r_num, 10 ** 12)
    r3 = r_q ** 3
    g = fmpq(1) - (r_q ** 2) / 2

    C_int = [arb_round_int(c, scale_exp) for c in Cpow_arb]
    A_int = [arb_round_int(a, scale_exp) for a in Apow_arb]

    assert (r3 * scale).q == 1
    target_sum = int((r3 * scale).p)
    target_deriv = -15 * target_sum
    A_int[1] = target_deriv - sum(i * A_int[i] for i in range(2, len(A_int)))
    A_int[0] = target_sum - sum(A_int[i] for i in range(1, len(A_int)))

    C_poly = fmpq_poly([fmpq(c, scale) for c in C_int])
    A_poly = fmpq_poly([fmpq(a, scale) for a in A_int])
    assert A_poly(fmpq(1)) == r3
    assert A_poly.derivative()(fmpq(1)) == -15 * r3

    C2 = C_poly * C_poly
    C3 = C2 * C_poly
    C5 = C2 * C3
    S = int_z5(C2, 8)
    c5_cs = C5.coeffs()
    Q = sum(f * (fmpq(24, i + 7) - fmpq(16, i + 15)) for i, f in enumerate(c5_cs))
    G_poly = fmpq_poly([f * fmpq(1, (i + 7) * (i + 15)) for i, f in enumerate(c5_cs)])
    D = int_z5(G_poly * G_poly, 8 ** 5)

    T = fmpq_isqrt_floor((S ** 5) / (g ** 3), digits=40)
    alpha = T / (2 * r_q * g)
    beta = T - alpha * r3
    assert beta > 0
    E_lo = (beta ** 2) / (9 * (D + ((Q - alpha) ** 2) / 12))

    def eval_I_plus(Ap):
        R = Ap * C3 - fmpq_poly([1])
        inner = fmpq_poly([1]) - (fmpq(2, 3) * R) + (4 * (R * R))
        return int_z5(C2 * inner, 8)

    # Exact quadratic I_plus(delta) = c0 + c1*delta + c2*delta^2 for A_poly + delta*(1-z)^2
    dA = fmpq_poly([1, -2, 1])
    R0 = A_poly * C3 - fmpq_poly([1])
    U_d = dA * C3
    c0 = int_z5(C2 * (fmpq_poly([1]) - fmpq(2, 3) * R0 + 4 * (R0 * R0)), 8)
    c1 = int_z5(C2 * (-fmpq(2, 3) * U_d + 8 * (R0 * U_d)), 8)
    c2 = int_z5(C2 * (4 * (U_d * U_d)), 8)
    # Solve c0 + c1*d + c2*d^2 = g - target_gap (pick root nearest 0 with c1 + 2*c2*d < 0)
    target_gap = fmpq(1, 10 ** 25)
    flint.ctx.dps = 120
    c0a, c1a, c2a, ga = arb(c0), arb(c1), arb(c2), arb(g - target_gap)
    disc = c1a * c1a - 4 * c2a * (c0a - ga)
    assert float(disc.lower()) > 0, f"Quadratic I_plus(delta) has no feasible root: disc={disc}"
    # Root closer to 0 (since c1 < 0, c2 > 0, smaller root is (-c1 - sqrt(disc))/(2 c2) — wait, -c1 > 0 so (-c1 - sqrt)/(2 c2) is closest to 0!)
    d_root = (-c1a - disc.sqrt()) / (2 * c2a)
    delta_int = arb_round_int(d_root, scale_exp)
    # Ensure I_plus(delta_int/scale) < g strictly
    for _ in range(10):
        dq = fmpq(delta_int, scale)
        I_plus = c0 + c1 * dq + c2 * (dq * dq)
        if I_plus < g:
            break
        delta_int += 1  # slope c1 + 2*c2*d < 0 near d_root so +1 decreases I_plus
    A_poly = A_poly + fmpq(delta_int, scale) * dA
    assert eval_I_plus(A_poly) == I_plus
    assert A_poly(fmpq(1)) == r3 and A_poly.derivative()(fmpq(1)) == -15 * r3
    assert I_plus < g

    # Exact Bernstein checks on quarters (splits=2)
    c_lo, c_hi = bernstein_bounds_fmpq(C_poly, splits=2)
    assert c_lo > 0 and c_hi < 2
    ac3_lo, ac3_hi = bernstein_bounds_fmpq(A_poly * C3, splits=2)
    assert ac3_lo > fmpq(1, 2) and ac3_hi < 2

    A_cs = list(A_poly.coeffs())
    D2 = fmpq_poly([fmpq((i + 15) * (i + 7)) * a for i, a in enumerate(A_cs)])
    E_hi = int_z5(D2 * D2, 1) / (9 * 512)
    assert E_lo <= E_hi

    F_lo = fmpq_isqrt_floor(E_lo, digits=18)
    F_hi = fmpq_isqrt_floor(E_hi, digits=18) + fmpq(1, 10 ** 18)
    assert F_lo * F_lo <= E_lo and F_hi * F_hi >= E_hi

    dh_sq = fmpq(3, 4) * (E_hi - E_lo)
    dh = fmpq_isqrt_floor(dh_sq, digits=18) + fmpq(1, 10 ** 18)
    assert dh * dh >= dh_sq
    h_lo, h_hi = r3 - dh, r3 + dh
    flint.ctx.dps = 50
    M_lo_num = int(float((arb(h_hi) ** (-arb(2) / 3) * 10**8).floor().mid()))
    M_hi_num = int(float((arb(h_lo) ** (-arb(2) / 3) * 10**8).ceil().mid()))
    M_lo = fmpq(M_lo_num, 10 ** 8)
    M_hi = fmpq(M_hi_num, 10 ** 8)
    while (M_lo ** 3) * (h_hi ** 2) >= 1:
        M_lo -= fmpq(1, 10 ** 8)
    while (M_hi ** 3) * (h_lo ** 2) <= 1:
        M_hi += fmpq(1, 10 ** 8)
    assert (M_lo ** 3) * (h_hi ** 2) < 1 and (M_hi ** 3) * (h_lo ** 2) > 1
    lam_lo = 3 * E_lo / (M_hi - 1)
    lam_hi = 3 * E_hi / (M_lo - 1)

    # Cor. 25 slope polynomial U(z) = -sum_i (i+15)/8 A_i z^(i+7)
    U_poly = fmpq_poly([fmpq(0)] * 7 + [-fmpq(i + 15, 8) * a for i, a in enumerate(A_cs)])
    err_slope = fmpq_isqrt_floor(9 * (E_hi - E_lo), digits=18) + fmpq(1, 10 ** 18)
    assert err_slope * err_slope >= 9 * (E_hi - E_lo)
    for j_num, expected_sign in [(97712, 1), (97708, -1), (82330, -1), (82325, 1)]:
        b = fmpq(j_num, 10 ** 5)
        c = b - fmpq(1, 10 ** 5)
        diff = U_poly(c) - U_poly(b)
        len_t = b ** 8 - c ** 8
        assert (diff > 0 if expected_sign > 0 else diff < 0)
        assert diff * diff > (err_slope ** 2) * len_t
    u_hi = U_poly(fmpq(933550, 10 ** 6))
    u_lo = U_poly(fmpq(933549, 10 ** 6))
    assert u_hi > err_slope and u_lo < -err_slope

    # Save mass_seed.csv (pre-delta integers so adjustment is explicit, or final exact A_int_final)
    A_int_final = [int((a * scale).p) for a in A_cs]
    with open(os.path.join(OUT_DIR, 'mass_seed.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['i', 'A_int', 'C_int'])
        for i in range(len(A_int_final)):
            w.writerow([i, A_int_final[i], C_int[i]])

    dt = time.time() - t0
    flint.ctx.dps = 30
    print(f"=== MASS CERTIFIED IN {dt:.2f}s (EXACT fmpq_poly) ===", flush=True)
    print(f"  deg={len(A_int_final)-1}, r={r_q}, delta_int={delta_int}", flush=True)
    print(f"  g - I_+ = {float(arb(g - I_plus)):.4e} > 0", flush=True)
    print(f"  C in [{float(arb(c_lo)):.6f}, {float(arb(c_hi)):.6f}] subset (0,2)", flush=True)
    print(f"  AC^3 in [{float(arb(ac3_lo)):.6f}, {float(arb(ac3_hi)):.6f}] subset (1/2,2)", flush=True)
    print(f"  E_lo = {arb(E_lo).str(18, radius=False)}", flush=True)
    print(f"  E_hi = {arb(E_hi).str(18, radius=False)}  (gap = {float(arb(E_hi - E_lo)):.3e})", flush=True)
    print(f"  F(0) in ({arb(F_lo).str(18, radius=False)}, {arb(F_hi).str(18, radius=False)})", flush=True)
    print(f"  M    in ({arb(M_lo).str(10, radius=False)}, {arb(M_hi).str(10, radius=False)})", flush=True)
    print(f"  lam  in ({arb(lam_lo).str(9, radius=False)}, {arb(lam_hi).str(9, radius=False)})", flush=True)
    print(f"  Cor 25 PASS! err_slope={float(arb(err_slope)):.3e}", flush=True)
    return {
        'deg': len(A_int_final) - 1, 'scale_exp': scale_exp, 'r': str(r_q), 'delta_int': delta_int,
        'g_minus_Iplus': float(arb(g - I_plus)),
        'E_lo': arb(E_lo).str(18, radius=False), 'E_hi': arb(E_hi).str(18, radius=False),
        'E_gap': float(arb(E_hi - E_lo)),
        'F_lo': arb(F_lo).str(18, radius=False), 'F_hi': arb(F_hi).str(18, radius=False),
        'M_lo': arb(M_lo).str(10, radius=False), 'M_hi': arb(M_hi).str(10, radius=False),
        'lam_lo': arb(lam_lo).str(9, radius=False), 'lam_hi': arb(lam_hi).str(9, radius=False),
        'C_poly': C_poly, 'C5': C5, 'S': S, 'Q': Q, 'D': D,
    }


def certify_robin_fmpq(Apow_arb, Cpow_arb, r0_arb, mass_cert, scale_exp=42):
    t0 = time.time()
    flint.ctx.dps = 180
    scale = 10 ** scale_exp
    r0_num = arb_round_int(r0_arb, 14)
    r0 = fmpq(r0_num, 10 ** 14)
    r0_3 = r0 ** 3
    g0 = fmpq(1) - (r0 ** 2) / 4

    # Step 1: Small-r exclusion 0 <= r <= 1 using mass_cert's C_poly
    c5_m = mass_cert['C5'].coeffs()
    S_m, Q_m, D_m = mass_cert['S'], mass_cert['Q'], mass_cert['D']
    BR_m = sum(f * (fmpq(8, i + 7) - fmpq(8, i + 15)) for i, f in enumerate(c5_m))
    assert (S_m ** 5) > fmpq(370, 1000) ** 2
    assert D_m < fmpq(1023, 1000000)
    assert 3 * BR_m < fmpq(238, 1000)
    assert Q_m - 6 * BR_m < fmpq(163, 1000)
    p_small = fmpq_poly([
        fmpq(340) * fmpq(370, 1000) - fmpq(170 * 170) * fmpq(1023, 1000000),
        -fmpq(340) * fmpq(238, 1000),
        fmpq(36) + fmpq(340) * fmpq(370, 1000) * fmpq(3, 8),
        -fmpq(340) * fmpq(163, 1000),
        fmpq(-36) + fmpq(340) * fmpq(370, 1000) * fmpq(15, 128),
        fmpq(0),
        fmpq(12) + fmpq(340) * fmpq(370, 1000) * fmpq(35, 1024),
    ])
    b_small = power_to_bernstein_fmpq(p_small)
    assert min(b_small) > 38

    # Step 2: Upper certificate at r = r0
    C_int = [arb_round_int(c, scale_exp) for c in Cpow_arb]
    A_int = [arb_round_int(a, scale_exp) for a in Apow_arb]
    assert (r0_3 * scale).q == 1
    target_sum = int((r0_3 * scale).p)
    target_deriv = int(((24 * r0 - 15 * r0_3) * scale).p)
    A_int[1] = target_deriv - sum(i * A_int[i] for i in range(2, len(A_int)))
    A_int[0] = target_sum - sum(A_int[i] for i in range(1, len(A_int)))

    C_poly = fmpq_poly([fmpq(c, scale) for c in C_int])
    A_poly = fmpq_poly([fmpq(a, scale) for a in A_int])
    assert A_poly(fmpq(1)) == r0_3
    assert A_poly.derivative()(fmpq(1)) == 24 * r0 - 15 * r0_3

    C2 = C_poly * C_poly
    C3 = C2 * C_poly
    C5 = C2 * C3
    S = int_z5(C2, 8)
    c5_cs = C5.coeffs()
    Q = sum(f * (fmpq(24, i + 7) - fmpq(16, i + 15)) for i, f in enumerate(c5_cs))
    BR = sum(f * (fmpq(8, i + 7) - fmpq(8, i + 15)) for i, f in enumerate(c5_cs))
    G_poly = fmpq_poly([f * fmpq(1, (i + 7) * (i + 15)) for i, f in enumerate(c5_cs)])
    D = int_z5(G_poly * G_poly, 8 ** 5)

    def eval_I_plus(Ap):
        R = Ap * C3 - fmpq_poly([1])
        inner = fmpq_poly([1]) - (fmpq(2, 3) * R) + (4 * (R * R))
        return int_z5(C2 * inner, 8)

    # Exact quadratic I_plus(delta) = c0 + c1*delta + c2*delta^2 for A_poly + delta*(1-z)^2
    dA = fmpq_poly([1, -2, 1])
    R0 = A_poly * C3 - fmpq_poly([1])
    U_d = dA * C3
    c0 = int_z5(C2 * (fmpq_poly([1]) - fmpq(2, 3) * R0 + 4 * (R0 * R0)), 8)
    c1 = int_z5(C2 * (-fmpq(2, 3) * U_d + 8 * (R0 * U_d)), 8)
    c2 = int_z5(C2 * (4 * (U_d * U_d)), 8)
    target_gap = fmpq(1, 10 ** 34)
    flint.ctx.dps = 120
    c0a, c1a, c2a, ga = arb(c0), arb(c1), arb(c2), arb(g0 - target_gap)
    disc = c1a * c1a - 4 * c2a * (c0a - ga)
    assert float(disc.lower()) > 0
    d_root = (-c1a - disc.sqrt()) / (2 * c2a)
    delta_int = arb_round_int(d_root, scale_exp)
    for _ in range(10):
        dq = fmpq(delta_int, scale)
        I_plus = c0 + c1 * dq + c2 * (dq * dq)
        if I_plus < g0:
            break
        delta_int += 1
    A_poly = A_poly + fmpq(delta_int, scale) * dA
    assert eval_I_plus(A_poly) == I_plus
    assert I_plus < g0

    c_lo, c_hi = bernstein_bounds_fmpq(C_poly, splits=1)
    assert c_lo > 0 and c_hi < 2
    ac3_lo, ac3_hi = bernstein_bounds_fmpq(A_poly * C3, splits=1)
    assert ac3_lo > fmpq(1, 2) and ac3_hi < 2

    A_cs = list(A_poly.coeffs())
    D2 = fmpq_poly([fmpq((i + 15) * (i + 7)) * a for i, a in enumerate(A_cs)])
    E_hi = int_z5(D2 * D2, 1) / (9 * 512)
    assert 9 * E_hi < 31

    # Step 3: Optimal K and degree-14 lower polynomial L(r)
    T = fmpq_isqrt_floor((S ** 5) / (g0 ** 3), digits=40)
    J0 = r0_3 * Q - 3 * r0 * BR
    K_opt = (T - J0) / D
    K_num = arb_round_int(arb(K_opt), 14)
    K_q = fmpq(K_num, 10 ** 14)

    x_poly = fmpq_poly([-(r0 ** 2) / (4 * g0), fmpq(0), fmpq(1) / (4 * g0)])
    a_coeff = fmpq(1)
    tay = fmpq_poly([0])
    xp = fmpq_poly([1])
    for i in range(8):
        tay = tay + a_coeff * xp
        a_coeff = a_coeff * fmpq(2 * i + 3, 2 * i + 2)
        if i < 7:
            xp = xp * x_poly

    U_poly = fmpq_poly([0, 0, 36, 0, -36, 0, 12])
    J_poly = fmpq_poly([0, -3 * BR, 0, Q])
    L_poly = U_poly + (2 * K_q) * (T * tay - J_poly) - fmpq_poly([(K_q ** 2) * D])

    v0 = L_poly(r0)
    u0 = L_poly.derivative()(r0)
    tang = fmpq_poly([v0 - u0 * r0, u0])
    rem_poly = L_poly - tang
    lin_sq = fmpq_poly([-r0, 1]) ** 2
    Q2, r_rem = divmod(rem_poly, lin_sq)
    assert r_rem == 0

    # Shift to r = 1 + t on [0, 1]
    Q2_shift = Q2(fmpq_poly([1, 1]))
    b_quad = power_to_bernstein_fmpq(Q2_shift)
    c_quad = min(b_quad)
    assert c_quad > 136

    E_lo = (v0 - (u0 ** 2) / 544) / 9
    assert E_lo <= E_hi

    Cn_lo = fmpq_isqrt_floor(E_lo, digits=19)
    Cn_hi = fmpq_isqrt_floor(E_hi, digits=19) + fmpq(1, 10 ** 19)
    assert Cn_lo * Cn_lo <= E_lo and Cn_hi * Cn_hi >= E_hi

    rhs = 9 * E_hi - v0
    flint.ctx.dps = 50
    u0_a = abs(arb(u0))
    dr_a = (u0_a + (u0_a ** 2 + 4 * 136 * arb(rhs)).sqrt()) / (2 * 136)
    dr_num = int(float((dr_a * (10 ** 11)).ceil().mid())) + 1
    dr = fmpq(dr_num, 10 ** 11)
    assert 136 * (dr ** 2) - abs(u0) * dr > rhs
    r_lo, r_hi = r0 - dr, r0 + dr
    assert r_lo > fmpq(23, 20)
    M_lo = fmpq(1) / (r_hi ** 2)
    M_hi = fmpq(1) / (r_lo ** 2)

    # Step 4: X'' > 0 certificate
    p0_hi = fmpq_isqrt_floor(3 * E_hi, digits=12) + fmpq(1, 10 ** 12)
    diff_norm_sq = 9 * (E_hi - E_lo) + 6 * p0_hi * (2 * r_hi + r0) * (dr ** 2) / (r_lo ** 3)
    assert diff_norm_sq < fmpq(1, 10 ** 12)

    U_slope = fmpq_poly([fmpq(0)] * 7 + [-fmpq(i + 15, 8) * a for i, a in enumerate(A_cs)])
    avgs = []
    for z_num, (lo_b, hi_b) in [(92, (96, 98)), (91, (86, 88)), (90, (86, 88)), (89, (95, 97))]:
        zb = fmpq(z_num, 100)
        zc = zb - fmpq(1, 10000)
        len_t = zb ** 8 - zc ** 8
        assert len_t > fmpq(3, 10000)
        avg = (U_slope(zc) - U_slope(zb)) / len_t
        assert diff_norm_sq < (fmpq(1, 10000) ** 2) * len_t
        assert avg - fmpq(1, 10000) > fmpq(lo_b, 100)
        assert avg + fmpq(1, 10000) < fmpq(hi_b, 100)
        avgs.append((z_num / 100.0, float(arb(avg))))

    A_int_final = [int((a * scale).p) for a in A_cs]
    with open(os.path.join(OUT_DIR, 'robin_seed.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['i', 'A_int', 'C_int'])
        for i in range(len(A_int_final)):
            w.writerow([i, A_int_final[i], C_int[i]])

    dt = time.time() - t0
    flint.ctx.dps = 30
    print(f"=== ROBIN CERTIFIED IN {dt:.2f}s (EXACT fmpq_poly) ===", flush=True)
    print(f"  deg={len(A_int_final)-1}, r0={r0}, K={arb(K_q).str(16, radius=False)}, delta_int={delta_int}", flush=True)
    print(f"  small-r Bernstein min = {float(arb(min(b_small))):.4f} > 38 (9E_+={float(arb(9*E_hi)):.4f}<31)", flush=True)
    print(f"  g0 - I_+ = {float(arb(g0 - I_plus)):.4e} > 0, quad Bernstein min = {float(arb(c_quad)):.4f} > 136", flush=True)
    print(f"  E_lo = {arb(E_lo).str(20, radius=False)}", flush=True)
    print(f"  E_hi = {arb(E_hi).str(20, radius=False)}  (gap = {float(arb(E_hi - E_lo)):.3e})", flush=True)
    print(f"  C_n  in ({arb(Cn_lo).str(19, radius=False)}, {arb(Cn_hi).str(19, radius=False)})", flush=True)
    print(f"  |r-r0| < {float(arb(dr)):.3e}, M in ({arb(M_lo).str(11, radius=False)}, {arb(M_hi).str(11, radius=False)})", flush=True)
    print(f"  X''>0 PASS! diff_norm_sq={float(arb(diff_norm_sq)):.3e}, avgs={avgs}", flush=True)
    return {
        'deg': len(A_int_final) - 1, 'scale_exp': scale_exp, 'r0': str(r0), 'K': arb(K_q).str(16, radius=False),
        'delta_int': delta_int, 'small_r_min': float(arb(min(b_small))), 'quad_min': float(arb(c_quad)),
        'g0_minus_Iplus': float(arb(g0 - I_plus)),
        'E_lo': arb(E_lo).str(20, radius=False), 'E_hi': arb(E_hi).str(20, radius=False),
        'E_gap': float(arb(E_hi - E_lo)),
        'Cn_lo': arb(Cn_lo).str(19, radius=False), 'Cn_hi': arb(Cn_hi).str(19, radius=False),
        'dr': float(arb(dr)), 'M_lo': arb(M_lo).str(11, radius=False), 'M_hi': arb(M_hi).str(11, radius=False),
        'diff_norm_sq': float(arb(diff_norm_sq)), 'avgs': avgs,
    }


if __name__ == '__main__':
    t_all = time.time()
    conv_mass, conv_robin = [], []
    for n in [16, 24, 40, 64, 88]:
        dps = 95 + n
        Ap_m, Cp_m, r_m, k_m, norm_m, he_m = solve_collocation_arb('mass', n=n, dps=dps)
        conv_mass.append({'deg': n, 'norm': norm_m.str(18, radius=False), 'half_err': he_m})
        Ap_r, Cp_r, r_r, k_r, norm_r, he_r = solve_collocation_arb('robin', n=n, dps=dps)
        conv_robin.append({'deg': n, 'norm': norm_r.str(19, radius=False), 'half_err': he_r})

    mcert = certify_mass_fmpq(Ap_m, Cp_m, r_m, scale_exp=36)
    rcert = certify_robin_fmpq(Ap_r, Cp_r, r_r, mcert, scale_exp=42)

    out = {
        'conv_mass': conv_mass,
        'conv_robin': conv_robin,
        'mass_cert': {k: v for k, v in mcert.items() if k not in ('C_poly', 'C5', 'S', 'Q', 'D')},
        'robin_cert': rcert,
    }
    with open(os.path.join(OUT_DIR, 'coincidence_certificates.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f"ALL COINCIDENCE CERTIFICATES VERIFIED IN {time.time() - t_all:.2f}s!", flush=True)
