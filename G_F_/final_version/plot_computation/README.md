# plot_computation -- the figures of a run

The codes of this folder draw the figures of one run of the driver from its stored files: the vacua of
the potential, the bounce, the dangerous mode eigenvalues and contributions, the unrenormalized
projected core equation, lnD_ren in its numerical and analytical part and the high-n fit function.  None
of them solves the h-ODE: they draw stored arrays and numbers recomputed from them, and each stops with
`[ABORT]` when a file it needs is missing or was not computed from the bounce of the run.

## The tree

```
the files of the run (their stages)                 the plot code and its figure
vacua_vgeneral_phi_v2.npz (step 1)              --> plot_vacua: the vacua in -V
bounce_data_<tag>.npz (stage 0)                 --> plot_bounce_gallery: the bounce
eig_n0, eig_n1 (stages 0a, 0b)                  --> plot_det_C: |det C(n, s2)| of n = 0, 1
sector_n0, sector_n1 (stages 2a, 2b)            --> plot_G_partial_trace_n0, plot_G_partial_trace_n1:
                                                    the negative and the zero mode contribution
the band slices (1), lnD_ren (7)                --> plot_core_eq_fictitious_vs_s2: the core equation
the band slices, sector_n0, sector_n1,
lnD_ren, the bounce file                        --> plot_lnD_ren_<part>_vs_<s2|n>: lnD_ren in its parts
lnD_ren (with the fit of stage 4)               --> plot_lnD_ren_high_n_fit: the high-n fit function
```

Every code name ends in `_vgeneral_phi_v2.py`; the stage files are `<name>_<tag>.npz`, the band slices
`residual_band_<tag>_s2<v>.npz`.  The driver (the main `README.md`) draws the vacua in step 1 and the
bounce right after stage 0; the plot runner draws every figure but the vacua on a finished run.

## Running the codes

All figures of a finished run but the vacua, in the order of the entries below:

```
plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh results
plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh <DATA_DIR> [TAG] [BOUNCE_NPZ] [OUT_DIR]
```

(`PY=<python> plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh ...` chooses the Python;
`--help` prints its usage.)  One code alone:

```
python3 plot_computation/plot_det_C_vgeneral_phi_v2.py --data-dir results
```

Every code but `plot_vacua` takes the same four options; what is not given is found and printed:

| option | default |
|---|---|
| `--data-dir` | `$VGENERAL_PHI_DATA`, else the current folder |
| `--tag` | the tag of the run (below) |
| `--bounce-npz` | `$VGENERAL_PHI_BOUNCE_NPZ`, else `bounce_data_<tag>.npz` in the data folder, else its only bounce file |
| `--out-dir` | the figure folder of the run (below) |

Without `--tag` the tag is that of the name `bounce_data_<tag>.npz` of `--bounce-npz`, else that of the
newest `lnD_ren_*.npz`, else of the newest `bounce_data_*.npz`, in `--data-dir` or one folder below it.

Every picture but that of `plot_vacua` is named `<plot code>_<bounce>.png`, with `<bounce>` the bounce
name (the key `pair_name` of the bounce file, e.g. `M1_TV`), never the run tag; `plot_bounce_gallery`
writes `..._<bounce>_profiles.png` and `..._<bounce>_potential.png`.  The figure folder of a run is
`pictures/pictures_<potential>_<bounce>/<group>/` inside the pipeline, with the group `computation`
(`bounce_gallery` for the bounce): `<potential>` is the fields and every non-zero coupling in front of
its monomial, to 6 significant digits, e.g.
`pictures/pictures_x-y_1.2c_-2x2_-2y2_1xy2_1x4_0.15x2y2_1y4_M1_TV/` for the example run (a label longer
than 60 characters becomes `<N>fields_<n>couplings_<8 hex digits>`).  The folder also holds the note
`potential_and_bounce.txt` (the fields, the bounce, every non-zero coupling).  Two runs of one
potential and bounce share the folder: a new picture overwrites the one of the same name.
`plot_common` sets the font sizes, the line widths and the grid of every figure once.

## The figures, in the order they are drawn

**`plot_vacua_vgeneral_phi_v2.py`** (step 1) -- the vacua in the landscape, the inverted potential -V
in the original field space frame (V without its constant term c), every vacuum a dot with its label
TV, M0, M1, ..., FV and its height -V: one field the curve -V(phi_1); two fields -V as a contour map
over a rectangle that holds all vacua; three fields the positions of the vacua in field space, colored
by their height; more fields no picture (the list of step 1 holds the same).  Reads
`<data-dir>/vacua_vgeneral_phi_v2.npz`; writes `plot_vacua_vgeneral_phi_v2.png` into `--out-dir`
(default `--data-dir`).  Options `--data-dir`, `--out-dir` only.

**`plot_bounce_gallery_vgeneral_phi_v2.py`** -- the pictures of the bounce of the run, from its bounce
file.  The profiles picture (any N): the bounce profiles `phi'_i(r)` in the primed field space frame
against r, the tree-level action S_E in the legend (one field: the two vacua as dotted levels).  The
potential picture (two or three fields), in the original frame, V without c, every vacuum a blue dot
with its label: two fields the surface V(phi_1, phi_2) with the bounce path (red) next to the landscape
-V as a contour map with the same path; three fields the bounce path in field space, colored by V.  A
bounce that the gate of stage 0 stopped (its mode census did not confirm exactly one negative
eigenvalue and the zero mode eigenvalue: `census_accept` False) is drawn dashed.  Writes into
`pictures/pictures_<potential>_<bounce>/bounce_gallery/`.

**`plot_det_C_vgeneral_phi_v2.py`** -- the search for the dangerous mode eigenvalues: |det C| against
s2 at the nodes of the curves of stages 0a, 0b, for n = 0 (top panel, the negative mode) and n = 1
(bottom, the zero mode), each with its zero crossing s2_z = -omega2_00, -omega2_10 (dashed), on one
linear s2 window,

```
C_ab(n, s2) = delta_ab + h^-_{ab}(inf),
det C(n, s2_z) = 0   <=>   omega^2 = -s2_z is an eigenvalue of the partial wave n.
```

Reads `eig_n0`, `eig_n1` (`s2_scan`, `det_scan`, `omega2_00`, `omega2_10`).

**`plot_G_partial_trace_n0_vgeneral_phi_v2.py`, `plot_G_partial_trace_n1_vgeneral_phi_v2.py`** -- the negative mode
contribution (n = 0) and the zero mode contribution (n = 1): three curves against s2,

```
Gbar_n(s2)                                 the partial trace of the partial wave n alone, its radial
                                           integral cut at r_max (G_partial_trace_n_minus_fv
                                           + G_partial_trace_n_fv of the sector file)
Pbar_n(s2)  = (n+1)^2/(omega^2_{n,0} + s2)   = 1/(omega2_00 + s2) (n = 0),  4/(omega2_10 + s2) (n = 1)
Gbar'_n(s2) = Gbar_n(s2) - Pbar_n(s2)      the partial trace without the dangerous mode contribution
```

on a linear y axis cut at 4 times the largest `|Gbar'_n|` (n = 0: a dash-dotted line marks the pole
s2_z = -omega2_00).  Reads `sector_n0`, `sector_n1` (`s2_sector`, `G_partial_trace_n_minus_fv`,
`G_partial_trace_n_fv`, `deg`, `omega2_00`, `omega2_10`); the drawing is `partial_trace_sector_common_vgeneral_phi_v2.py`.

**`plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2.py`** -- the unrenormalized projected core equation
against the upper limit Lambda^2 <= s2_max of its s2 integral, with the sum over the partial waves
n = 0..n_max:

```
Jbar''(Lambda^2) - Jbar''(0) + 5 ln(m_f^2 + Lambda^2)
    = Int_0^{Lambda^2} ds2 [Gbar(s2) - Gbar^v(s2) - 1/(omega2_00 + s2) - 4/(omega2_10 + s2)
                            + 5/(m_f^2 + s2)] + 5 ln(m_f^2)
```

The integrand, a true trace (`G_trace_core_eq`), comes from the partial traces of the band slices
(the waves n = 2..n_max and, at the same s2 nodes, n = 0, 1), with the negative mode and the zero mode
contributions subtracted and the five fictitious modes of eigenvalue m_f^2 added; the integral is the
s2 quadrature of the pipeline (`pipeline_quadrature.I_n_from_G_partial_trace_n`), one point at every
node from the third on.  Without renormalization the curve has no plateau: it keeps changing with
Lambda^2.  Reads the band slices and `lnD_ren` (`n_max`, `s2_max`, `omega2_00`, `omega2_10`,
`m2_f`, `deg1`).

**`plot_lnD_ren_<part>_vs_<cutoff>_vgeneral_phi_v2.py`** -- six codes, one picture each: lnD_ren in its
numerical part, its analytical part and both together (`<part>` = `numerical_part`, `analytical_part`,
`numerical_plus_analytical_part`), against Lambda^2, the upper limit of every s2 integral
(`<cutoff>` = `s2`), or against n_c, the upper limit of every sum over the partial waves (`n`), with

```
lnD_ren        = Sigma_dang + sum_{n=2..n_max} I_n(s2_max) + sum_{n=2..n_max} T_n(s2_max) + Zcal
                 + A1_fin - A2_fin/2
numerical part = -Int_0^{Lambda^2} ds2 sigma_dang(s2) - 5 ln(m_f^2) + ln|omega2_00|
                 + sum_{n=2..n_max} I_n(Lambda^2) + A1_fin - A2_fin/2
```

* numerical part (blue), what the pipeline computes inside its cutoffs, up to s2_max; against n_c the
  same at Lambda^2 = s2_max with the waves n <= n_c (the wave n = 0 with one of the five fictitious
  modes, n = 1 with four), up to n_max;
* analytical part, what the cutoffs leave out, each with its complete value:
  `-Int_{s2_max}^{Lambda^2} ds2 sigma_dang` (violet), the high-s2 tail between s2_max and Lambda^2
  (green) and Zcal (orange, independent of Lambda^2); against n_c the violet and the green part end at
  n = 1 and at n_max, and the high-n tail grows as `sum_{m=n_max+1..n_c} I_m(inf)` of the fit;
* numerical + analytical part: the numerical part and the sum of both parts (black), which runs onto
  lnD_ren (red).

sigma_dang(s2) is the integrand of Sigma_dang, whose partial traces of n = 0, 1 are set to zero above
s2_max; against n_c every curve is drawn as points at the integers.  Reads `lnD_ren`, `sector_n0`,
`sector_n1`, the band slices and the bounce file (for the high-s2 tail); the numbers and the drawing are
`lnD_ren_parts_common_vgeneral_phi_v2.py`.  It stops with `[ABORT]` unless the running band sum at
s2_max is the stored sum_n I_n(s2_max), the running Delta_0, Delta_1 at s2_max are the stored ones, the
T_n(s2_max) recomputed from the band slices are the stored ones and numerical plus analytical part is
the stored lnD_ren (each within 1e-9 times the larger of 1 and the stored value).

**`plot_lnD_ren_high_n_fit_vgeneral_phi_v2.py`** -- the fit function behind the high-n tail Zcal:
(n+1)^3 I_n(s2 = inf) of the computed waves n = 2..n_max (points), the fit function times (n+1)^3,
`a + b/(n+1)^2 + c/(n+1)^4`, on its window and continued to 3 n_max (line), the fit window
[fit_n_start, n_max] (dotted, dashed) and the two limits for n -> inf, the fit coefficient a and
the analytical coefficient A3,

```
I_n(inf) = I_n(s2_max) + T_n(s2_max) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7   (fitted on n = fit_n_start..n_max)
Zcal     = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2)
A3       = (1/16) Int_0^inf dr r^5 tr[U_int^3]
```

Nothing is refitted; it stops with `[ABORT]` if the stored Zcal is not the zeta sum of the stored
coefficients.  Reads `lnD_ren` (`band_n`, `I_n_inf`, `fit_a`, `fit_b`, `fit_c`, `fit_n_start`, `A3`,
`n_max`, `Zcal`; stage 7 copies the fit of stage 4).

## The libraries

* `plot_common_vgeneral_phi_v2.py`: what every plot code shares, drawing nothing itself: the partial
  traces of the band slices as tables over (n, s2) (`load_band_tables`: only the slices that
  `band_manifest_<tag>.json` lists, each checked for the bounce, the potential and the engine version),
  every stage file of a run (`load_run`, each checked for the fingerprint of the bounce file), the
  command line and the run lookup (`make_cli`, `resolve_run`), the figure folder (`figure_folder`), the
  bounce name (`bounce_label`), the legend outside the axes (`legend_outside`), the writer (`save`)
  and the sizes of every figure.
* `partial_trace_sector_common_vgeneral_phi_v2.py`: the three curves of the two dangerous mode figures.
* `lnD_ren_parts_common_vgeneral_phi_v2.py`: the numbers, the checks and the drawing of the six figures
  of lnD_ren in its parts.
