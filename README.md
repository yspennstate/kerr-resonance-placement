# Near-Horizon Resonance Placement, Flux Exclusion, and Coincident Cutoff Laws for Schwarzschild and Kerr Black Holes

**Zenodo Preprint:** DOI [10.5281/zenodo.25633198](https://doi.org/10.5281/zenodo.25633198) — [Zenodo Record 25633198](https://zenodo.org/record/25633198)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; work done while in research partnership with Axia / BRAG Research Partnership)

## Overview

This repository contains the complete LaTeX source, compiled PDF, 8 pure-black vector PDF figures, independent `python-flint` (`acb`/`arb` + exact `fmpq_poly` rational Bernstein) verification scripts, exact degree-88 integer certificate tables, and primary-source GW250114 ringdown data summaries for:

> **Near-Horizon Resonance Placement, Flux Exclusion, and Coincident Cutoff Laws for Schwarzschild and Kerr Black Holes**

### Main Mathematical Results

1. **Schwarzschild Multi-Target & Higher-Multiplicity Placement (Theorem 1.1, Corollary 2.1):** For a compact real additive Regge--Wheeler potential supported in $[-L, -L+w]$ shared across finitely many angular channels $\ell_j$, a positive-definite real Gram matrix $G_\infty$ determines the sharp placement cost $\inf\|q\|_2 = Q_L[1+O(\epsilon_L)]$ and wave-energy perturbation norm $\inf\mathcal{B}_L(q) = \sqrt{L}\,Q_L[1+O(L^{-1}+\epsilon_L)] \asymp L^{m-1/2}e^{-2bL}$, alongside finite-depth exclusion/realization bounds and the outgoing moving-window resolvent gain $\|\mathcal{R}_{0,L}\|$.
2. **Close-Pair Echo-Spacing Transition (Theorem 1.2):** Placing a pair $\omega, \omega+\xi/L$ in one channel costs $\inf\mathcal{B}_L \asymp \sqrt{L}\,e^{-2bL}(1 + L|\sin\xi/\xi|)$, dropping to single-target cost at echo spacing $\Delta\omega = k\pi/L$ with crossover width $O(L^{-2})$ while coalescence incurs an extra $O(L)$ penalty.
3. **Kerr Spin $-2$ Flux Exclusion, Pole Confinement, & Fast-Damping Laws (Theorems 1.3–1.4, Corollary 3.1):** Radial current conservation $\partial_x\mathcal{J}(Y) = -(\mathrm{Im}\,Q)|Y|^2$ establishes the exact reachability cutoff $D_c$ for $0 < b < 2\kappa$, sharp rotating pole-confinement discs centered at $i\eta_0/u_{\mathrm{K},0}$ of radius $\sqrt{1+(\eta_0/u_{\mathrm{K},0})^2}$, and distinct canonical/local Gram laws for $b > 2\kappa$.
4. **Sign-Change Cutoff Blow-Up & Concentration (Theorem 1.5):** At a turn-limited cutoff ($D_c = D_*$, $j_* > 0$), $\sqrt{\delta^{3/2}C} = \log(1/\delta) + \log\log(1/\delta) + \frac{1}{2}\log(j_*/(S\mathcal{A}^2\mathcal{B}_{\mathrm{ex}})) + o(1)$ with strong $L^2$ concentration $q(\delta s)/\rho_{\mathrm{d}}^2 \to \mathbf{1}_{[0,1]}(s)$.
5. **Uniform Signed Projective Transition Across Current Crossings (Theorem 1.6):** Across projective exterior data $r_{\mathrm{p}} = g(x_c)/(\delta g_x(x_c)) \in \mathbb{RP}^1$, exact rational optimizers $F_{\mathrm{p}}=L_{\mathrm{p}}/D_{\mathrm{p}}$ achieve the sharp squared cost $E_{\mathrm{p}}(r_{\mathrm{p}}) \in [4/3, 12+8\sqrt{3}]$, with reflection symmetry $E_{\mathrm{p}}(-1-r_{\mathrm{p}})=E_{\mathrm{p}}(r_{\mathrm{p}})$ and interior simple node iff $r_{\mathrm{p}} \in (-1,-1/2)$.
6. **Coincident Cutoff Positivity, Uniqueness, & Exact Rational Certificates (Theorem 1.7, Proposition 1.8, Corollary 7.1):** Via cubic accumulated-mass reduction ($u_{\mathrm{m}}=\int_0^s y^2$, $Z_{\mathrm{c}}=y^3$) and clamped fourth-order cone projection, both nonnodal and nodal coincident cutoffs admit unique strictly positive optimizers, rigorously enclosed in exact `flint.fmpq_poly` rational arithmetic by:
   - $3.54816215858986983 < \mathcal{F}(0) < 3.54816215858987019$ (`data/mass_seed.csv`, gap $2.51 \times 10^{-15}$),
   - $1.837345915365225272 < C_{\mathrm{n}} < 1.837345915365225295$ (`data/robin_seed.csv`, gap $8.35 \times 10^{-17}$, plus certified global curvature positivity $X_{\mathrm{n}}''(t) \ge 0.62 > 0$).
7. **GW250114 Ringdown Confrontation (Section 8):** Independent verification against primary LVK (arXiv:2509.08099v1), RingCWB (arXiv:2610.09503v1), and GWOSC (`GW250114_082203-v2`) ringdown summaries (quantifying model sensitivities and quartic node conditioning $\propto d_b\delta^{-4}$ without claiming any astrophysical detection of a near-horizon layer or GR violation).

## Repository Layout

- `tex/main.tex` — Complete self-contained LaTeX manuscript with linked Table of Notation.
- `tex/main.pdf` — Compiled manuscript PDF.
- `tex/figures/` — All 8 vector PDF figures generated directly by `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — Independent verification (`flint.fmpq_poly` + `acb`/`arb`) and 8-figure script.
- `code/certify_coincidence.py` — Standalone Chebyshev--Lobatto collocation + exact rational Bernstein certificate generator.
- `code/verification_summary.json` — Machine-readable verification output.
- `data/mass_seed.csv`, `data/robin_seed.csv` — Degree-88 exact integer rational certificate tables.
- `data/gw250114_summary.json` — Verbatim primary GW250114 ringdown spectroscopy data summary.

## Reproducibility

Requires Python 3.10+ with `numpy`, `scipy`, `matplotlib`, and `python-flint`.

```bash
python code/verify_and_plot.py
cd tex
pdflatex main.tex
pdflatex main.tex
pdflatex main.tex
```

## Funding & Acknowledgements

The research presented in this paper was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation program (grant agreement No. 101041711). It was also supported by the Simons Foundation as part of the Collaboration on the Mathematical and Scientific Foundations of Deep Learning, by Convex Nexus Capital, by the Israel Science Foundation (grant number 2258/19 and ISF Grant 4101/25), and by Axia through the BRAG Research Partnership. Computational resources were provided in part by Google Cloud through its education credits program (credit 530550103). This work was carried out within the Math Brain program (`yspennstate/math-brain-public`) and the Brain framework (`yspennstate/brain-framework-public`).
