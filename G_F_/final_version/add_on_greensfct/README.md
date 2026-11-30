# add_on_greensfct -- the Green's function on the bounce

The codes of this folder compute the Green's function of the fluctuation operator on the bounce, an
N x N matrix in field space: the radial off-coincident Green's function `[G_n(r, r', s2)]_ij` of one
partial wave n, its sums over the partial waves in x-space, and the renormalized coincident Green's
function `[G_ren(x, x, s2)]_ij` (dimensional regularization and the MSbar scheme), the second end
product of the pipeline next to `lnD_ren`.  They are run by hand on the files of a run of the driver
(the main `README.md` describes the driver and its stages) and solve the h-ODE with the engine of the
determinant, `computation/greens_function_vgeneral_phi_v2.py`.

## The tree

```
from the run:  bounce_data_<tag>.npz (stage 0)    R, phi_b, m_i^2, mu, and from them
                                                  U_int(r) = H'(phi_b(r)) - diag(m_i^2)
               band_cutoffs_<tag>.npz (stage 1)   n_max, the cutoff of the sums over n
               eig_n0_<tag>.npz, eig_n1_<tag>.npz (stages 0a, 0b)   omega2_00, omega2_10
                      |
                      v
the h-ODE engine, the partial waves at one s2 (toolbox: solve_waves):
h^-, h^+, the constant Wronskian C, the matrix G_matrix and its Born orders 1, 2, >= 3 in U_int
                      |
         +------------+---------------------------+
         v                                        v
[G_n(r, r', s2)]_ij                         the coincident wave [G_n(r, r, s2)]_ij
  greensfct_off_coincident_radial_v2          (toolbox: coincident_wave)
         |                                        |
         +-> [G(x, x', s2)]_ij at one theta       +-> [G(x, x, s2)]_ij, cut at n_max
         |     greensfct_off_coincident_v2        |     greensfct_coincident_unrenorm_v2
         +-> [G(x, x', s2)]_ij against theta      +-> [G_ren(x, x, s2)]_ij
               greensfct_off_coincident_vs_theta_v2     = G_dyson_geq2_matrix + G0_fv_ren_addback_matrix + G1_ren_addback_matrix
                                                        greensfct_coincident_renorm_v2

beside them, the free Green's function G^v of the false vacuum (no h-ODE):
  [G^v(x, x', s2)]_ij                greensfct_fv_off_coincident_v2
  [G^v_n(r, r, s2)]_ij and G^(0)     greensfct_fv_coincident_v2
  G0_fv_ren_addback_matrix           greensfct_fv_coincident_renorm_v2  (a term of G_ren)
and the dangerous modes, n = 0 and n = 1:
  phi^f_i(r) phi^f_j(r')/(omega^2_{n,0} + s2)     greensfct_dangerous_modes_v2
```

Every code reads only files of the run and writes one file; no code reads the output of another, and
the driver reads none of them.  `greensfct_off_coincident_v2` and `greensfct_off_coincident_vs_theta_v2`
build every wave with `build_G_n` of the radial code, and `greensfct_coincident_renorm_v2` computes
`G0_fv_ren_addback_matrix` with `fv_coincident_renorm_matrix` of `greensfct_fv_coincident_renorm_v2`.  The
field components i, j are those of the primed field space frame of the false vacuum, component 1 the
heaviest (`m_1^2 >= m_2^2 >= ...`).

G_n is not projected: in the partial waves n = 0 and n = 1 every code keeps the negative mode and the
zero mode contributions `phi^f_i(r) phi^f_j(r')/(omega^2_{n,0} + s2)`; `greensfct_dangerous_modes_v2`
computes them, and the determinant takes them out in its sector stages 2a, 2b.  The determinant reads
none of these files, but its partial traces are those of the same waves: `(n+1)^2 sum_i Int dr r^3 [.]_ii`
of the coincident wave minus the free wave is the partial trace `G_partial_trace_n_minus_fv(n, s2)` of the
engine, and of its part of Dyson order >= 2 in U_int it is
`G_partial_trace_n_born_order_2 + G_partial_trace_n_geq3`.

## Running the codes

Every code runs from the pipeline folder for one spectral parameter s2, `kappa_i = sqrt(m_i^2 + s2)`:

```
python3 add_on_greensfct/greensfct_off_coincident_radial_v2.py --s2 0.5 --n 3 --data-dir results
```

Every code takes the first four options of the table; the entries below name the others each code takes.

| option | meaning | default |
|---|---|---|
| `--s2` | the spectral parameter s2 | required |
| `--data-dir` | the data folder of the run; the output is written there | `$VGENERAL_PHI_DATA`, else the current folder |
| `--bounce-npz` | the bounce file | `$VGENERAL_PHI_BOUNCE_NPZ`, else the only `bounce_data_*.npz` in `--data-dir` |
| `--tag` | the run tag in the output name | from the name `bounce_data_<tag>.npz` |
| `--n-r` | radii of the output grid, equal steps from r_start (just above r = 0) to r_max | 300 |
| `--n-max` | the cutoff n_max of the sum over the partial waves | the run's n_max, from `band_cutoffs_<tag>.npz` |
| `--mu` | the renormalization scale mu | mu = sum_i m_i |

A code stops before any wave is solved when `--s2` does not exceed `-min_i m_i^2` (the threshold of the
continuous spectrum: every kappa_i must be positive), when `--n` or `--n-max` is negative or `--mu` is
not positive.  A wave whose constant Wronskian is singular at this s2 within the accuracy of the solve,
det C(n, s2) = 0, stops the code with `[ABORT CROSSING]`: omega^2 = -s2 is an eigenvalue of the wave and
G_n has a pole there (e.g. s2 = -omega2_00 in n = 0, s2 = -omega2_10 ~ 0 in n = 1); choose another s2.
A file of the run (`band_cutoffs`, `eig_n0`, `eig_n1`) is read only if it carries the fingerprint of the
bounce file (its key `bounce_sha`).

Each code writes `<code name>_<tag>[_n<n>]_s2<v>.npz` into `--data-dir` (`_n<n>` only the radial code;
`<v>` is s2 to six decimals with the point written `p`: s2 = 0.5 gives `s20p500000`), with the keys
listed below and the three stamps `bounce_sha`, `potential_id`, `code_version` of every file of the run.
The name holds nothing else: a second run with other options (another `--n-max`, `--mu`, `--n-r`,
`--theta`, ...) overwrites the file.

## The codes

**`greensfct_toolbox_v2.py`** -- the functions the codes share (no output file of its own).
* `solve_waves`: the two branches of the partial waves at one s2, solved by the engine in one call
  per branch for all these waves (`GreensFunction.solve_on_grid`, as the band solves the waves of
  one s2) and assembled wave by wave by `GreensFunction.branch_objects`: the
  h-fundamental matrices h^-, h^+, the constant Wronskian C and C^-1, the matrix G_matrix and its
  parts G_matrix_born_order_1, G_matrix_born_order_2, G_matrix_geq3 of Born order 1, 2 and >= 3
  in U_int (the engine's word; Dyson order k of a wave is [W]_ij times Born order k of G_matrix);
  here `[ABORT CROSSING]` stops.  `solve_branches` is the same for one wave.
* `fv_weight_matrix`: the product of the free modefunctions in every coincident wave,
  `[W(r)]_ij = B^+_i(r) B^-_j(r) = K_nu(kappa_i r) I_nu(kappa_j r)/r^2`.
* `coincident_wave`: `[G_n(r, r, s2)]_ij = [W]_ij [G_matrix]_ij` and its part of Dyson order >= 2,
  `[W]_ij [G_matrix_born_order_2 + G_matrix_geq3]_ij` (G_n_matrix_coinc_dyson_geq2), from the solved
  wave (`solve_waves`).
* `chebyshev_U`: the Chebyshev polynomials `U_n(cos theta)` of the x-space sums.
* the command line, the bounce file and tag (`resolve_bounce`), n_max of the run (`read_n_max`), the
  output grid (`radial_grid`) and the writer of every output file (`save_greensfct_npz`).

**`greensfct_off_coincident_radial_v2.py`** -- the radial off-coincident Green's function
`[G_n(r, r', s2)]_ij` of one partial wave n (`build_G_n`), from the fundamental matrices of the - branch
(regular at r = 0) and of the + branch (decaying), with nu = n + 1:

```
phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
B^-_i(r) = I_nu(kappa_i r)/r,   B^+_i(r) = K_nu(kappa_i r)/r,   C_ab = delta_ab + h^-_{ab}(inf)
r > r':  [G_n(r, r', s2)]_ij = sum_ab phi^+_{ia}(r) [C^-1]_ba phi^-_{jb}(r')
r < r':  [G_n(r, r', s2)]_ij = sum_ab phi^-_{ia}(r) [C^-1]_ab phi^+_{jb}(r')
```

Options `--n` (required), `--n-r`.  Writes `greensfct_off_coincident_radial_v2_<tag>_n<n>_s2<v>.npz`:
`r_grid`, `G_n_matrix` (axes r, r', i, j), `C_matrix`, `kappa_i`, `n`, `s2`, `coincident_sym_dev` (the largest
`|[G_n(r, r)]_ij - [G_n(r, r)]_ji|`, at each radius relative to the largest entry of `G_n(r, r)`: the
continuity of G_n at r' = r), and for the figures `h_minus_matrix`, `h_plus_matrix` (axes r, i, a) and
`log_B_minus_fv`, `log_B_plus_fv` (`ln B^-_i(r)`, `ln B^+_i(r)`).

```
python3 add_on_greensfct/greensfct_off_coincident_radial_v2.py --s2 0.5 --n 3 --data-dir results
```

**`greensfct_off_coincident_v2.py`** -- the off-coincident Green's function in x-space at one angle
theta between x and x' (`--theta`, in radians; default 0, both points on one ray), on the grid of
r = |x| and r' = |x'|, every wave from `build_G_n`:

```
[G(x, x', s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta) [G_n(r, r', s2)]_ij
```

On the diagonal r = r' the sum does not converge and is stored as NaN; next to it the truncated sum is
too small (at theta = 0 it misses the fraction `(1 + x) e^(-x)` of the diagonal entries of G,
`x = (n_max+1) |r - r'|/r_>`).  Options `--theta`, `--n-max`, `--n-r`.  Writes `r_grid`,
`G_matrix_off_coincident` (axes r, r', i, j), `theta`, `n_max`, `s2`, `last_wave_magnitude` (the largest
term of the wave n_max off the diagonal, in modulus).

```
python3 add_on_greensfct/greensfct_off_coincident_v2.py --s2 0.5 --theta 0.5 --data-dir results
```

**`greensfct_off_coincident_vs_theta_v2.py`** -- the same sum against theta in [0, pi] at one pair of
radii r0, r0' (`--r`, `--r-prime`; default the bubble wall radius r_w and r_w/2; they must differ), on
`--n-theta` angles (default 361), always with the n_max of the run.  Its errors are absolute, the waves
left out (about `last_wave_magnitude`) and the round-off: where G has fallen to them (large theta at
large radii) the curve shows the errors; both are printed.  Writes `theta_grid`, `G_matrix_theta` (axes theta,
i, j), `G_n_matrix_at_r0_pair` (`G_n(r0, r0')` of every wave), `G_matrix_partial_sums_theta0` (entry K: the sum at
theta = 0 up to the wave K), `r0`, `r0_prime`, `r_w`, `s2`, `n_max`, `last_wave_magnitude`.

```
python3 add_on_greensfct/greensfct_off_coincident_vs_theta_v2.py --s2 0.5 --data-dir results
```

**`greensfct_coincident_unrenorm_v2.py`** -- the unrenormalized coincident Green's function in position
space, which diverges with the cutoff n_max (through the free wave and the tadpole wave of every
partial wave, the zeroth and the first Dyson term):

```
[G(x, x, s2)]_ij   = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij
[G_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 [G_matrix(r)]_ij
[G_matrix]_ij     = sum_ab [delta_ia + h^+_{ia}] [C^-1]_ba [delta_jb + h^-_{jb}]
```

Options `--n-max`, `--n-r`.  Writes `r_grid`, `G_unren_matrix` (the sum up to n_max), `G_unren_matrix_half` (up to
n_half = n_max/2; its difference from G_unren_matrix shows the divergence), `n_max`, `n_half`, `s2`.

```
python3 add_on_greensfct/greensfct_coincident_unrenorm_v2.py --s2 0.5 --data-dir results
```

**`greensfct_coincident_renorm_v2.py`** -- the end product, the renormalized coincident Green's function
in position space at the renormalization scale mu:

```
[G_ren(x, x, s2)]_ij = G_dyson_geq2_matrix + G0_fv_ren_addback_matrix + G1_ren_addback_matrix
G_dyson_geq2_matrix      = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 K_nu(kappa_i r) I_nu(kappa_j r)/r^2
                                                 [G_matrix_born_order_2 + G_matrix_geq3]_ij(r)
G0_fv_ren_addback_matrix = delta_ij tau_fin_fv(kappa_i^2),   tau_fin_fv(W^2) = W^2/(16 pi^2) [ln(W^2/mu^2) - 1]
G1_ren_addback_matrix    = 1/(64 pi^4 r) Int_0^inf dq q^2 J_1(q r) [Utilde(q)]_ij
                                         Int_0^1 dxi ln(Delta_ij(xi, q^2)/mu^2)
Delta_ij                 = (1 - xi) kappa_i^2 + xi kappa_j^2 + xi (1 - xi) q^2
```

G_dyson_geq2_matrix is the sum over the partial waves of their Dyson orders k >= 2: every wave without its
two subtractionwaves, the free wave and the tadpole wave (the zeroth and the first Dyson term), whose sums
diverge.  It is formed from the Born orders 2 and >= 3 of G_matrix; its weighted waves fall like (n+1)^-3.
The two finite addback terms are the MSbar values of
the two subtracted Dyson terms: G0_fv_ren_addback_matrix from `greensfct_fv_coincident_renorm_v2`, and
G1_ren_addback_matrix from the Fourier transform Utilde(q) of U_int and the finite part of the loop integral
of two free Green's functions (`Utilde_matrix`, `Pi_fin_fv_q` of
`computation/addback_fish_vgeneral_phi_v2.py`, here at the squared masses kappa_i^2, kappa_j^2); its q
integral ends at 12 times the largest mass of the Hessian along the bounce.  The default n_max, that
of the determinant, is not checked for this sum: compare with a run at a larger `--n-max` (into another
`--data-dir`, with `--bounce-npz`, so that the first file is kept).  Options `--n-max`, `--mu`, `--n-r`.
Writes `r_grid`, `G_ren_matrix`, `G_dyson_geq2_matrix`, `G1_ren_addback_matrix` (axes r, i, j),
`G0_fv_ren_addback_matrix` (N x N), `n_max`, `s2`, `mu`.

```
python3 add_on_greensfct/greensfct_coincident_renorm_v2.py --s2 0.5 --data-dir results
```

**`greensfct_fv_off_coincident_v2.py`** -- the free off-coincident Green's function of the false
vacuum `[G^v(x, x', s2)]_ij`, the sum of `greensfct_off_coincident_v2` over the free waves (no h-ODE),

```
[G^v_n(r, r', s2)]_ij = delta_ij I_nu(kappa_i r_<) K_nu(kappa_i r_>)/(r r'),
r_< = min(r, r'),   r_> = max(r, r'),
```

checked against its closed form `[G^v(x, x', s2)]_ii = kappa_i K_1(kappa_i d)/(4 pi^2 d)`, d = |x - x'|.
Options `--theta`, `--n-max`, `--n-r`.  Writes `r_grid`, `G_fv_matrix_off_coincident` (axes r, r', i, j;
NaN on r = r'), `theta`, `n_max`, `s2`, `kappa_i`, `free_propagator_fv_dev` (the largest relative deviation
from the closed form on the grid pairs the truncated sum resolves, where the waves left out and the
round-off are both below 1e-10 of G^v; NaN when it resolves none).

```
python3 add_on_greensfct/greensfct_fv_off_coincident_v2.py --s2 0.5 --theta 0.5 --data-dir results
```

**`greensfct_fv_coincident_v2.py`** -- the free coincident Green's function wave by wave, the zeroth
Dyson term, and its sum, the first subtractionwave G^(0), which diverges with n_max (no h-ODE):

```
[G^v_n(r, r, s2)]_ij        = delta_ij K_nu(kappa_i r) I_nu(kappa_i r)/r^2
[G^(0)(x, x, s2, n_max)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^v_n(r, r, s2)]_ij
```

Options `--n-max`, `--n-r`.  Writes `r_grid`, `G_n_fv_coinc_diag` (axes n, r, i: the diagonals of the
waves, without the weight), `G_fv_matrix_sum` = G^(0), `G_fv_matrix_sum_half` (up to n_half = n_max/2), `kappa_i`,
`n_max`, `n_half`, `s2`.

```
python3 add_on_greensfct/greensfct_fv_coincident_v2.py --s2 0.5 --data-dir results
```

**`greensfct_fv_coincident_renorm_v2.py`** -- the first finite addback term, what dimensional
regularization and the MSbar scheme leave of the zeroth Dyson term, the free coincident Green's function,
`[G^(0)_{dim-reg,MSbar}]_ij = [G0_fv_ren_addback_matrix]_ij = delta_ij tau_fin_fv(kappa_i^2)` (`tau_fin_fv` of
`computation/addback_tadpole_vgeneral_phi_v2.py`); it does not depend on r, and no h-ODE is solved.  It
does not enter lnD_ren, where the free term cancels in the ratio of the bounce to the false vacuum.
Option `--mu`.  Writes `G0_fv_ren_addback_matrix` (N x N), `kappa_i`, `s2`, `mu`.

```
python3 add_on_greensfct/greensfct_fv_coincident_renorm_v2.py --s2 0.5 --data-dir results
```

**`greensfct_dangerous_modes_v2.py`** -- the contributions of the dangerous modes to G_n, the
negative mode (n = 0) and the four zero modes (n = 1),

```
phi^f_i(r) phi^f_j(r')/(omega^2_{n,0} + s2),
```

the term the projection operator removes (G_n minus it is the projected `G^perp_n`).  The eigenvalues
omega2_00, omega2_10 come from `eig_n0_<tag>.npz`, `eig_n1_<tag>.npz`.  At `s2_z = -omega^2_{n,0}` the
constant Wronskian C is singular; its right and left null vectors a, b give the eigenfunction from the
basisfunctions, `psi^f_i = sum_alpha a_alpha phi^-_{i alpha} = sum_alpha b_alpha phi^+_{i alpha}` (the
form of the - branch inside, that of the + branch outside, joined inside the bubble wall), normalized
to `sum_i Int dr r^3 phi^f_i(r)^2 = 1`.  The contribution carries no factor (n+1)^2: the (n+1)^2
degenerate modes of the wave share phi^f.  At the same `--n-r` its radial grid is that of the radial
code, so the two outputs can be subtracted point by point.  An s2 on an eigenvalue,
`s2 = -omega^2_{n,0}`, where the contribution is infinite, stops the code.  Option `--n-r`.  Writes
`r_grid`, `s2`, `omega2_00`, `omega2_10`, `phi_f_n0`, `phi_f_n1` (axes r, i), `pole_term_matrix_coinc_n0`,
`pole_term_matrix_coinc_n1` (the contribution at r' = r; axes r, i, j), `pole_term_matrix_offc_n0`,
`pole_term_matrix_offc_n1` (axes r, r', i, j), `null_quality_n0`, `null_quality_n1` (the smallest singular
value of C relative to `1 + max|C - 1|`; above `VERIFY_FRAC` of the mode census, C is not singular at
the stored eigenvalue and the code stops with `[ABORT DANG-MODES]`), `match_dev_n0`, `match_dev_n1`
(the jump of psi^f at the grid radius after the joining point) and `overlap_dphi_n1` (the overlap of
phi^f of n = 1 with the normalized dphi_b/dr, near 1 for the zero mode).

```
python3 add_on_greensfct/greensfct_dangerous_modes_v2.py --s2 0.5 --data-dir results
```

## Plot codes (`plot_add_on_greensfct/`)

Each plot code reads the file of its add-on code with the same `--s2` (and `--n`) in `--data-dir`,
where the bounce file `bounce_data_<tag>.npz` must lie too (the tag: `--tag`, else that of the only
bounce file there), and writes `<plot code>_<bounce>[_n<n>]_s2<v>.png` into
`pictures/pictures_<potential>_<bounce>/add_on_greensfct/` of the pipeline (`--out-dir`: another
folder); `<bounce>` is the bounce name, e.g. `M1_TV`.  The first 4 % of the radial grid (at least
three radii), next to r = 0, are left out of every figure.

```
python3 plot_add_on_greensfct/plot_h_functions_v2.py --s2 0.5 --n 3 --data-dir results
```

* `plot_fv_free_modes_v2.py` (`--n`): the free modefunctions `ln B^-_i(r) = ln[I_nu(kappa_i r)/r]` and
  `ln B^+_i(r) = ln[K_nu(kappa_i r)/r]` of one partial wave, from the radial file.
* `plot_h_functions_v2.py` (`--n`): every entry `h^pm_{ia}(r)` of the two h-fundamental matrices (the
  h-basisfunctions), from the radial file.
* `plot_greensfct_off_coincident_radial_v2.py` (`--n`): every entry `[G_n(r, r', s2)]_ij` as a 3-D
  surface over (r, r'), all on one color scale, from the radial file (name ending `_3d_surface.png`).
* `plot_greensfct_coincident_unrenorm_v2.py`: every entry of `G(x, x, s2)` against r, summed to n_max
  and to n_max/2.
* `plot_greensfct_coincident_renorm_v2.py`: every entry of `G_ren_matrix` against r, with its three terms
  G_dyson_geq2_matrix, G0_fv_ren_addback_matrix and G1_ren_addback_matrix.

`plot_toolbox_v2.py` holds what they share: the command line, the reader of the add-on file, the writer
of the figure, the grid of 3-D surfaces of the radial figure and the cut of the small-r edge.
