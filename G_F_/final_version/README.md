# pipeline_rk_vgeneral_phi_v2

For N scalar fields, coupled or decoupled, with a polynomial potential V of degree <= 4, the
pipeline computes the bounce phi_b(r) between two vacua that the user chooses, its tree-level
action S_E, the renormalized coincident Green's function G_ren(x, x, s2) and the logarithm of
the renormalized and projected fluctuation determinant, lnD_ren = ln(D'_{dim-reg,MSbar}), in
dimensional regularization and the MSbar scheme at the renormalization scale mu = sum_i m_i
(m_i^2 the squared masses at the false vacuum).  The driver `run_vgeneral_phi_v2_production.sh`
computes the bounce and, for a bounce with exactly one negative eigenvalue, lnD_ren; the codes
of `add_on_greensfct/`, run by hand, compute the Green's function.  S_E and lnD_ren give the
decay rate per unit volume gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren/2), which the run prints
at its end together with ln gamma.

## 1. Install and run

### Install

```bash
git clone https://github.com/dp-2510/G_project.git pipeline_rk_vgeneral_phi_v2
cd pipeline_rk_vgeneral_phi_v2
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pipeline needs Python 3.11 or newer and bash (Linux, macOS; on Windows inside WSL; on
Debian and Ubuntu `python3 -m venv` needs the package `python3-venv`), no compiler;
`requirements.txt` lists the packages and the versions it was tested with.  Run every command
below from the pipeline folder, in a shell in which the environment is active
(`source env/bin/activate`); without it, write `env/bin/python` for `python3` and put
`PY=env/bin/python` in front of the two shell scripts, `run_vgeneral_phi_v2_production.sh` and
`plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh`.

### Step 1: the potential and its vacua

Every letter of `--fields` is one field (`x,y` two fields, `x,y,z` three); the letters are
distinct lowercase letters other than `c`.  `--couplings` gives V by the coefficients of its
monomials of total degree <= 4.  A monomial is named by its field letters in the order of
`--fields`, each followed by its power, power 1 left out: `x2` = x^2, `xy2` = x y^2 (not
`y2x`), `c` the constant.  A monomial that is not given has the coefficient 0; an unknown name
stops the run.  Write the values of the options without spaces.  The worked example,
V = 1.2 - 2 x^2 - 2 y^2 + x y^2 + 0.15 x^2 y^2 + x^4 + y^4:

```bash
./run_vgeneral_phi_v2_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --data-dir results
```

Without `--pair` the run finds the vacua of V, prints them and stops:

```text
The vacua of the potential, in the original field space frame.  TV = the true vacuum, the highest
point of the inverted potential -V; M0, M1, ... the vacua below it; FV = the false vacuum, the lowest
(equal heights: ordered by their coordinates).  The heights are given without the constant term c of V:
  label     height -V    position (x, y)
  TV         3.085444    (-1.104972, -1.208683)
  M0         3.085444    (-1.104972,  1.208683)
  M1         1.203647    ( 0.912077, -0.693953)
  FV         1.203647    ( 0.912077,  0.693953)
```

The list is stored in `results/vacua_vgeneral_phi_v2.npz` and, for one to three fields, drawn
in `results/plot_vacua_vgeneral_phi_v2.png`.  The vacua are the local minima of V among the
critical points grad V = 0 that a root search finds from a grid of start points in a box that
holds every critical point (or in the box of `--seed-range`); a vacuum whose basin holds no
start point can be missed.

### Step 2: the bounce, down to lnD_ren

Choose two vacua of different height and start again with the same options and
`--pair <false>_<true>`, the false vacuum (lower in -V) first.  For the example, the decay of
the false vacuum M1 into the true vacuum TV:

```bash
./run_vgeneral_phi_v2_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --data-dir results --pair M1_TV
```

Stage 0 shifts and rotates the potential into the primed field space frame of the false vacuum
(the false vacuum at the origin), computes this one bounce and runs its mode census, the search
for the dangerous mode eigenvalues of the partial waves n = 0 and n = 1.  Then the gate: a
bounce with exactly one negative eigenvalue goes on,

```text
[CENSUS M1_TV] exactly one negative eigenvalue, omega^2 = -3.028940e-01 (partial wave n = 0), and the zero mode eigenvalue omega^2 = -2.237e-12 (n = 1): the computation continues.
```

and every other bounce stops the run with `[ABORT NEGATIVE-EIGENVALUES <pair>]`, which lists
each negative eigenvalue omega^2 found with its partial wave n.  The driver then draws the
pictures of the bounce and runs the stages 0a to 7 of the workflow tree (part 2).  Every stage
prints what it computes into the terminal and into `results/run.log`; the run ends with the
six terms of lnD_ren, then lnD_ren, ln gamma and the decay rate gamma,

```text
  lnD_ren                       =   +26.334223   the logarithm of the renormalized and projected fluctuation determinant
  ln gamma                      =  -288.415330   2 ln(S_E/(2 pi)) - S_E - lnD_ren/2, S_E = 282.862385
  gamma                         = 5.53113e-126   the decay rate per unit volume at one loop (a mass^4)
```

(gamma in the mass unit of the potential to the fourth power), and the line

```text
[<time>] vgeneral_phi_v2 run done: lnD_ren -> <data-dir>/lnD_ren_<tag>.npz (n_max=80 s2_max=340.646 fit_n_start=23)
```

The stage files of the run lie in the data folder with the run tag in their names, here the
automatic tag `rk_vgeneral_phi_v2_M1_TV_2_7_<date>_<time>` (the bounce, the number of fields
and of couplings, the start): lnD_ren and every term it is assembled from in
`lnD_ren_<tag>.npz`, the bounce and S_E in `bounce_data_<tag>.npz`; part 3 names the file of
every code.

**Check values of the example** (`--pair M1_TV`): S_E = 282.8624, omega2_00 = -0.302894,
lnD_ren = +26.3342 at mu = 4.3624, ln gamma = -288.4153, with the cutoffs n_max = 80,
s2_max = 340.646 and the fit window from fit_n_start = 23 found by the watchers.

**Reading the result** in Python:

```python
import glob, numpy as np
f = sorted(glob.glob('results/lnD_ren_*.npz'))[-1]
d = np.load(f)
b = np.load(f.replace('lnD_ren_', 'bounce_data_'))
print(float(d['lnD_ren']), float(d['mu']), float(b['S_E']))
```

**Stops and limits.**  A wrong `--pair` (not two vacua of the potential, two of one height, or
the higher one in -V first) stops at once with `[ABORT PAIR]` and the list of the vacua; a pair
whose bounce is not found stops with the message of the step that failed (for example
`[ABORT BOUNCE-SEED]`, `[ABORT BOUNCE-SOLVE]`).  The limits of the method:

- Stage 0 finds one bounce per pair of vacua, the one that the path deformation of
  CosmoTransitions reaches from the straight line between them; another bounce of the same
  pair, along another path, is not searched.
- Field components of very different masses, coupled on a large bubble, exhaust the 16 digits
  of float64: the entries of C grow like exp[(m_max - m_min) r_w], with m_max, m_min the masses
  of two field components the bounce couples and r_w the bubble wall radius (stage 0 prints
  the m_i^2 and `m_min*r_w`).  For couplings of order one the run goes through up to
  (m_max - m_min) r_w of about 7, the band stops above about 9 (`[ABORT MATRIX-SPLIT]`), and
  for still larger values the mode census of stage 0 cannot settle and stops the run.
- The high-s2 tail, the high-n tail and the watchers rest on the term of Born order 3 in U_int:
  stage 1 stops a bounce along which tr[U_int^3] vanishes (`[ABORT TR-U-INT3]`; for two fields:
  tr U_int = 0) or whose moment A3 or baacke_c cancels between the two signs of tr[U_int^3]
  (`[ABORT MOMENT-A3]`, `[ABORT MOMENT-BAACKE-C]`).

### Step 3: the figures

The plot codes only read the stored files of a run; they solve nothing.  A picture goes into
`pictures/pictures_<potential>_<bounce>/<group>/` in the pipeline folder: `<potential>` is the
fields and every non-zero coupling in front of its monomial
(`x-y_1.2c_-2x2_-2y2_1xy2_1x4_0.15x2y2_1y4` for the example), or
`<N>fields_<n>couplings_<8 hex digits>` when that is longer than 60 characters (the note
`potential_and_bounce.txt` in `pictures_<potential>_<bounce>/` names the potential and the
bounce); `<bounce>` is the bounce name and `<group>` the folder of the plot code without
`plot_` (the pictures of the bounce have a group of their own).  `--out-dir <folder>` puts the
pictures of one plot code elsewhere.

For the example the block below makes every figure (`D` the data folder, `B` the bounce file:
set it by hand when the folder holds several runs, `T` the tag).  It first computes what the
figures of the Green's function and of the Hessian draw, the coincident Green's functions at
s2 = 0.5 and the radial wave n = 3 (the add-on solves the h-ODE again), then draws.

```bash
D=results
B=$(ls $D/bounce_data_*.npz | head -1)
T=$(basename $B .npz); T=${T#bounce_data_}
for c in greensfct_coincident_unrenorm_v2 greensfct_coincident_renorm_v2; do
  python3 add_on_greensfct/$c.py --s2 0.5 --data-dir $D --bounce-npz $B --tag $T
done
python3 add_on_greensfct/greensfct_off_coincident_radial_v2.py --s2 0.5 --n 3 --data-dir $D --bounce-npz $B --tag $T
python3 computation_aside/hessian_components_wall_vgeneral_phi_v2.py --bounce-npz $B --data-dir $D --tag $T
python3 computation_aside/hessian_eigenproblem_vgeneral_phi_v2.py --bounce-npz $B --data-dir $D --tag $T
plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh $D $T $B
for c in plot_greensfct_coincident_unrenorm_v2 plot_greensfct_coincident_renorm_v2; do
  python3 plot_add_on_greensfct/$c.py --s2 0.5 --data-dir $D --tag $T
done
for c in plot_fv_free_modes_v2 plot_h_functions_v2 plot_greensfct_off_coincident_radial_v2; do
  python3 plot_add_on_greensfct/$c.py --s2 0.5 --n 3 --data-dir $D --tag $T
done
for c in components eigenvalues eigenframe_rotation_two_field; do
  python3 plot_computation_aside/plot_hessian_${c}_vgeneral_phi_v2.py --data-dir $D --tag $T --bounce-npz $B
done
```

## 2. The workflow tree

From the potential down to the two end products, every object with the codes that compute it
(`computation/<name>_vgeneral_phi_v2.py`, `add_on_greensfct/<name>_v2.py`,
`computation_aside/<name>_vgeneral_phi_v2.py`) and the stage [0] .. [7] of the driver:

```text
the potential V(phi), a polynomial of degree <= 4 in N fields,    [0], step 1
and its vacua TV, M0, M1, ..., FV
    potential, bounce
                       |
                       |  the user chooses the bounce: --pair <false>_<true>
                       v
the primed field space frame of the false vacuum,                 [0], step 2
phi = phi_fv + L phi'; the bounce phi_b(r): the CT-bounce as first
guess, the polished bounce and its tree-level action S_E; the mode
census of the partial waves n = 0, 1 and the gate
    bounce, bounce_polish, mode_census
                       |
                       v
the interaction Hessian                                           every stage,
[U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij                the add-on
    pipeline_helpers
  aside, by hand: the entries of H'(phi_b(r)), its eigenvalues
  and eigenvectors
    hessian_components_wall, hessian_eigenproblem
                       |
                       v
for a partial wave n and an s2: the h-basisfunctions h^- and h^+  [0] to [2b],
of the two branches, the constant Wronskian C = 1 + h^-(inf),     the add-on
the matrix G_matrix of the coincident Green's function, its
partial traces
    greens_function (the engine), fv_analytic_toolbox
                       |
       +---------------+---------------------------+
       |                                           |
the Green's function, by hand               the determinant, the driver
       |                                           |
G_n(r, r', s2), the radial off-coincident   [0a], [0b]  omega2_00, omega2_10, read
Green's function of one partial wave        from the mode census
    greensfct_off_coincident_radial             eigenvalue_neg, eigenvalue_zero
its negative mode and zero mode                    |
contributions                               [1]  G_partial_trace_n_geq3(n, s2), the band
    greensfct_dangerous_modes               n = 2..n_max, 0 < s2 <= s2_max
       |                                        band_adaptive, watchers_guards
G(x, x', s2) in x-space at an angle                |
theta, and G^v(x, x', s2)                   [2a], [2b]  Delta_0, Delta_1 of the
    greensfct_off_coincident,               dangerous partial waves n = 0, 1
    greensfct_off_coincident_vs_theta,          partial_trace_sector
    greensfct_fv_off_coincident                    |
       |                                    [3]  I_n(s2_max), the high-s2 tail
G(x, x, s2), unrenormalized, and the        T_n(s2_max), I_n(inf)
first subtractionwave G^(0)                     band_integrals, pipeline_quadrature
    greensfct_coincident_unrenorm,                 |
    greensfct_fv_coincident                 [4]  Zcal, the high-n tail
       |                                        tail_high_n_zeta
G_ren(x, x, s2), renormalized:                     |
the end product                             [5], [6]  the addbacks A1_fin (the
    greensfct_coincident_renorm,            tadpole) and A2_fin (the fish)
    greensfct_fv_coincident_renorm              addback_tadpole, addback_fish
                                                   |
                                            [7]  lnD_ren: the end product
                                                assemble_lnD
```

The two end products rest on the same engine function (`branch_objects`: h^pm, C and
G_matrix).  lnD_ren integrates over s2 the partial traces of Born order >= 3 in U_int and adds back
the MSbar finite parts of the Born orders 1 and 2: in dimensional regularization -Int_0^inf ds2
of the traced G1_ren_addback_matrix is A1_fin; the fish, of Born order 2, is finite in G(x, x, s2) at
fixed s2 and stays in G_dyson_geq2_matrix, but its s2 integral diverges, so its addback -A2_fin/2 exists
only in lnD_ren; G0_fv_ren_addback_matrix cancels in the ratio of the determinants on the bounce and
on the false vacuum.

Where the order of the run differs from the order of the objects, and why:

- The mode census belongs to the dangerous mode eigenvalues and needs C of the engine, but it
  runs inside stage 0: the gate must stop a bounce with more than one negative eigenvalue
  before anything else is computed.  Stages 0a, 0b only read it.
- Sigma_dang, built from Delta_0 and Delta_1, is the first term of lnD_ren, but the band
  (stage 1) runs before stages 2a, 2b: Delta_0 and Delta_1 are integrated up to s2_max, which
  the watchers of the band find.
- The driver does not form the Green's function: lnD_ren needs only the partial traces of
  G_matrix, and G_n on an (r, r') grid at every (n, s2) of the band would multiply the time.
- The finite addback terms of G_ren are formed by functions of stages 5 and 6 (`tau_fin_fv` of
  `addback_tadpole`; `Utilde_matrix`, `Pi_fin_fv_q` of `addback_fish`), which the add-on
  imports.
- The Born orders h1, h2, h_geq3 of the h-basisfunctions in U_int, which the subtractions need, are
  integrated together with h: one LSODA solve with common steps keeps h = h1 + h2 + h_geq3
  to round-off (GUARD BORN-SPLIT checks it).

## 3. The codes that compute

In the order of the tree: what each code computes and the file it writes into the data folder.

**`run_vgeneral_phi_v2_production.sh`**, the driver: step 1 and step 2 of part 1; step 2 runs
the stages 0, 0a, 0b, 1, 2a, 2b, 3, 4, 5, 6, 7 and reuses what an earlier run of the same tag
has computed (Resume, part 4) -> `run.log`.

### The potential, the bounce, the background

**`computation/potential_vgeneral_phi_v2.py`** (library).  V(phi) from `--fields` and
`--couplings` with grad V, the Hessian H and the third derivatives; the vacua and their labels
(`find_all_minima`); and the primed field space frame of a false vacuum phi_fv
(`PrimedPotential`): phi = phi_fv + L phi', V'(phi') = V(phi) - V(phi_fv), H' = L^T H L with
H'(0) = diag(m_i^2), m_1^2 >= ... >= m_N^2 (L the rotationmatrix), and the third derivatives
gbar_ijk of V' at phi' = 0.

**`computation/bounce_vgeneral_phi_v2.py`** (stage 0).  Without `--pair`: the vacua ->
`vacua_vgeneral_phi_v2.npz`.  With `--pair`: the primed frame of the false vacuum, the
CT-bounce (the path deformation of CosmoTransitions), the polished bounce, the mode census, the
reference profile phi_b_ref (the same solve at a tighter tolerance, for eps_bounce of stage 7)
and the gate -> `bounce_data_<tag>.npz` (the radial grid R, phi_b, S_E, the census, phi_b_ref,
the potential and L).  A bounce file that exists is not solved again.

**`computation/bounce_polish_vgeneral_phi_v2.py`** (library of stage 0).  The polished bounce
and S_E: scipy's `solve_bvp` of the radial equation of motion with dphi_b/dr (0) = 0 and, at
the radial grid endpoint r_max = r_w + 10/m_min of the CT-bounce (at least the end of its grid;
m_min the smallest mass of the field components the bounce acts on), the Robin condition of the
decaying false-vacuum solution b_i K_1(m_i r)/r, started from the CT-bounce.

**`computation/mode_census_vgeneral_phi_v2.py`** (library of stage 0).  The mode census: at an
eigenvalue omega^2 of the partial wave n the constant Wronskian is singular,
det C(n, s2_z) = 0 with s2_z = -omega^2, so for n = 0 and n = 1 it finds every zero crossing
s2_z of an eigenvalue of C (a coarse s2-grid, refined where an eigenvalue of C changes sign or
comes close to zero, then brentq); and the gate (`assert_one_negative_eigenvalue`).  Stages 0a,
0b compute the curves det C(n, s2) with its functions.

**`computation/pipeline_helpers_vgeneral_phi_v2.py`** (library of every code).
`load_background` rebuilds from the bounce file R, phi_b, the m_i^2, mu and the interaction
Hessian U_int with tr[U_int^3]; `wall_radius` gives r_w, the radius of the steepest slope of
the bounce; and it names, writes and reads the stage files and the band slices.

**`computation_aside/hessian_components_wall_vgeneral_phi_v2.py`** (by hand).  The entries
[H'(phi_b(r))]_ij = m_i^2 delta_ij + [U_int(r)]_ij along the bounce and the radius r_w,i of the
steepest slope of every bounce profile phi^b_i -> `hessian_components_wall_<tag>.npz`.

**`computation_aside/hessian_eigenproblem_vgeneral_phi_v2.py`** (by hand).  The eigenvalues
lambda'^(a)(r) and eigenvectors e'^(a)(r) of H'(phi_b(r)), followed continuously in r, and the
angle of every eigenvector from its primed axis -> `hessian_eigenproblem_<tag>.npz`.

### The engine

**`computation/greens_function_vgeneral_phi_v2.py`** (the engine; run as a program, the band
worker of stage 1).  For a partial wave n and an s2 (nu = n + 1, kappa_i = sqrt(m_i^2 + s2)):
the fundamental matrices phi^pm_{ia} = B^pm_i [delta_ia + h^pm_{ia}], with the free
modefunctions B^-_i = I_nu(kappa_i r)/r, B^+_i = K_nu(kappa_i r)/r, of the - branch (regular
at r = 0, integrated outwards from r_start = R[1]/2) and the + branch (decaying, integrated
inwards from r_max): the h-basisfunctions h^pm from the h-ODE, with their Born orders h1, h2,
h_geq3 in U_int, by LSODA, one call for many points (n, s2) (all waves of an s2 node of the band or
of a wave sum of the add-on, or the new s2 nodes of a grid of the mode census or of a sector);
C = 1 + h^-(inf); the matrix
G_matrix of the coincident Green's function with its parts of Born order 1, 2 and >= 3 in U_int;
their partial traces G_partial_trace_n_born_order_1 (the traced tadpole),
G_partial_trace_n_born_order_2, G_partial_trace_n_geq3 = Gbar^(k>=3)_n(s2), and
G_partial_trace_n_minus_fv of G_n - G^v_n (traced over the field components, the radius and the
(n+1)^2 copies of the wave n).  As band worker -> the slices
`residual_band_<tag>_s2<v>[_n<lo>to<hi>].npz`.

**`computation/fv_analytic_toolbox_vgeneral_phi_v2.py`** (library of the engine and the
add-on).  ln I_nu, ln K_nu, their derivatives and I_nu K_nu of the free modefunctions, from
scipy's scaled Bessel functions and, where these leave the range of float64 (small kappa_i r at
large nu), from the leading term of the uniform expansion for large order.

### The Green's function (add_on_greensfct/, by hand)

Every add-on code runs as `python3 add_on_greensfct/<code>.py --s2 <s2> [...]` (the options:
`add_on_greensfct/README.md`) and writes `<code name>_<tag>[_n<n>]_s2<v>.npz`.  Its sums over
the partial waves stop at the n_max of the run (`band_cutoffs_<tag>.npz` of stage 1), or at
`--n-max` where the code has this option.

**`greensfct_toolbox_v2.py`**.  What the add-on codes share: the command line, the bounce and
the engine, the solve of both branches of the waves at one s2, all in one call (it stops at a
wave with det C(n, s2) = 0, where G_n has a pole), the coincident wave G_n(r, r, s2) and n_max.

**`greensfct_off_coincident_radial_v2.py`**.  The radial off-coincident Green's function
G_n(r, r', s2) of one partial wave n from the two fundamental matrices and C^-1 (`build_G_n`),
on a radial grid; for n = 0, 1 it contains the negative mode and the zero mode contribution.

**`greensfct_dangerous_modes_v2.py`**.  These contributions,
phi^f_i(r) phi^f_j(r')/(omega^2_{n,0} + s2) for n = 0 (the negative mode) and n = 1 (the four
zero modes), with the normalized eigenfunction phi^f from the basisfunctions at s2_z; omega2_00,
omega2_10 from `eig_n0`, `eig_n1` of stages 0a, 0b.

**`greensfct_off_coincident_v2.py`**.  The off-coincident Green's function in x-space
G(x, x', s2) at one angle theta between x and x', the sum of the waves G_n(r, r', s2) with the
weights (n+1) U_n(cos theta)/(2 pi^2) (U_n the Chebyshev polynomials of the second kind), on
the (r, r') grid; NaN on r = r', where the sum does not converge.

**`greensfct_off_coincident_vs_theta_v2.py`**.  The same against theta in [0, pi] at one pair
of radii (default r_w and r_w/2).

**`greensfct_fv_off_coincident_v2.py`**.  G^v(x, x', s2) of the false vacuum from the free
waves, compared with its closed form kappa_i K_1(kappa_i d)/(4 pi^2 d), d = |x - x'|.

**`greensfct_coincident_unrenorm_v2.py`**.  The unrenormalized coincident Green's function
[G(x, x, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij, and the same sum up
to n_max/2: it diverges with n_max, which regularizes it.

**`greensfct_fv_coincident_v2.py`**.  The free coincident waves G^v_n(r, r, s2) and their sum
G^(0), the first subtractionwave (also up to n_max/2).

**`greensfct_fv_coincident_renorm_v2.py`**.  The first finite addback term, the MSbar value of
the free coincident Green's function, [G0_fv_ren_addback_matrix]_ij = delta_ij tau_fin_fv(kappa_i^2)
with tau_fin_fv(W^2) = W^2/(16 pi^2) [ln(W^2/mu^2) - 1].

**`greensfct_coincident_renorm_v2.py`**.  The renormalized coincident Green's function, the end
product of the add-on: G_ren = G_dyson_geq2_matrix + G0_fv_ren_addback_matrix + G1_ren_addback_matrix,
with G_dyson_geq2_matrix the sum to n_max of the waves without their two subtractionwaves (their parts of
Dyson order 2 and >= 3 in U_int) and G1_ren_addback_matrix the second finite addback term, the MSbar
value of the subtracted Dyson order 1, the tadpole, from the Fourier transform Utilde of U_int.  The
n_max of the run is not checked for this sum: compare a run with a larger `--n-max` in another `--data-dir` (the output
file name holds only the tag and s2).

### The determinant (the driver)

**`computation/eigenvalue_neg_vgeneral_phi_v2.py`** (stage 0a).  The negative mode eigenvalue
omega2_00 = -s2_z of n = 0, read from the mode census of the bounce file, and the curve
det C(n = 0, s2) for its figure; it stops unless stage 0 accepted the bounce ->
`eig_n0_<tag>.npz`.

**`computation/eigenvalue_zero_vgeneral_phi_v2.py`** (stage 0b).  The zero mode eigenvalue
omega2_10 = -s2_z of n = 1 (the zero crossing nearest s2 = 0; exactly 0 for the exact bounce),
read from the mode census, and the curve det C(n = 1, s2); it stops unless stage 0 accepted the
bounce (the gate stops a bounce with omega2_10 < -zero_mode_tol: n = 1 would hold four negative
modes), and warns when |omega2_10| lies above the trust level zero_mode_trust of the census
(`[WARN ZERO-MODE]`) -> `eig_n1_<tag>.npz`.

**`computation/band_adaptive_vgeneral_phi_v2.py`** (stage 1).  The band: the partial traces
G_partial_trace_n_geq3(n, s2) of the waves n = 2..n_max on the s2 grid of the band up to s2_max, computed in rounds by
`BAND_JOBS` engine workers until the watchers have fixed s2_max, n_max and fit_n_start; a rerun
computes only the missing slices -> the slices, `band_manifest_<tag>.json` and the cutoffs
n_max, s2_max, fit_n_start in `band_cutoffs_<tag>.npz`.

**`computation/watchers_guards_vgeneral_phi_v2.py`** (library of stages 1, 3, 4, 7).  A watcher
decides in stage 1 when a cutoff is high enough, a guard tests the same again in a later stage.
They compare with two moments of tr[U_int^3], A3 = (1/16) Int_0^inf dr r^5 tr[U_int^3] and
baacke_c = -(1/48) Int_0^inf dr r^3 tr[U_int^3]:

```text
s2_max   S2-PLATEAU, S2-BAACKE: at the top nodes Lambda^2 of the s2 grid the band sum follows
         sum_{n=2..n_max} I_n(Lambda^2) = const + baacke_c/(Lambda^2 + m_min2), and its
         predicted error after the high-s2 tail is <= EPS_S2
s2_max   SECTOR-CUTOFF: the part of the n = 0, 1 partial traces above s2_max that Sigma_dang drops is
         <= SECTOR_REMAINDER_TOL
fit_n_start
         N-ONSET: |(n+1)^3 I_n(inf)/A3 - 1| <= ONSET_TOL for every n >= fit_n_start;
         N-ASYMPTOTE: |a/A3 - 1| <= A3_TOL for the fitted a
n_max    N-TAIL-BOUND: |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2) <= EPS_N and
         |a - A3| zeta(3, n_max+2) <= EPS_N
```

**`computation/pipeline_quadrature_vgeneral_phi_v2.py`** (library of stages 1 to 4).  The s2
integral of a partial trace (Simpson's rule in ln s2; below the lowest node the parabola through the
three lowest nodes), the high-s2 tail T_n, the fit function of the high-n tail with its Hurwitz
zeta sum, and for the dangerous partial waves the s2 grid and Delta_n.

**`computation/partial_trace_sector_vgeneral_phi_v2.py`** (stages 2a, 2b: `--sector-n 0` or `1`).  For a
dangerous partial wave
Delta_n = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(n, s2) - (n+1)^2/(omega^2_{n,0} + s2)], the
partial trace without the negative mode (n = 0) or zero mode (n = 1) contribution, from the engine on the
sector's own s2 grid, whose nodes are doubled until SECTOR-STEP passes; omega2_00 or omega2_10
from `eig_n0` or `eig_n1`, s2_max from `band_cutoffs` -> `sector_n0_<tag>.npz`,
`sector_n1_<tag>.npz`.

**`computation/band_integrals_vgeneral_phi_v2.py`** (stage 3).  For every wave n = 2..n_max
I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2), the high-s2 tail
T_n(s2_max) = -Int_{s2_max}^inf ds2 G_partial_trace_n_geq3(n, s2), with G_partial_trace_n_geq3 above
s2_max taken to follow its term of Born order 3 in U_int scaled to its value at s2_max, and
I_n(inf) = I_n(s2_max) + T_n(s2_max) -> `band_integrals_<tag>.npz`.

**`computation/tail_high_n_zeta_vgeneral_phi_v2.py`** (stage 4).  The high-n tail
Zcal = sum_{n>n_max} I_n(inf) = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2),
with the fit function I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 fitted on the fit window
n = fit_n_start..n_max -> `tail_high_n_<tag>.npz`.

**`computation/addback_tadpole_vgeneral_phi_v2.py`** (stage 5).  The tadpole addback, the MSbar
finite part of the term of Born order 1 in U_int of ln D,
A1_fin = (1/8) sum_i m_i^2 [ln(m_i^2/mu^2) - 1] Int_0^inf dr r^3 [U_int(r)]_ii, with the radial
integral beyond r_max in closed form (the radial tail of the tadpole) ->
`addback_tadpole_<tag>.npz`.

**`computation/addback_fish_vgeneral_phi_v2.py`** (stage 6).  The fish addback A2_fin, the MSbar
finite part of Tr[(G^v U_int)^2], from the Fourier transform Utilde of U_int: the fish, the term
of Born order 2 in U_int of ln D, enters lnD_ren as -A2_fin/2.  The momentum integral is
repeated on larger and finer momentum grids until A2_fin no longer changes ->
`addback_fish_<tag>.npz`.

**`computation/assemble_lnD_vgeneral_phi_v2.py`** (stage 7).  The end product, printed as its
six terms (T1)-(T6),

```text
lnD_ren = (T1) Sigma_dang + (T2) sum_{n=2..n_max} I_n(s2_max) + (T3) sum_{n=2..n_max} T_n(s2_max)
          + (T4) Zcal + (T5) A1_fin + (T6) (-A2_fin/2),
Sigma_dang = Delta_0 + Delta_1 - ln(omega2_00 + s2_max) - 4 ln(omega2_10 + s2_max) + ln|omega2_00|,
```

the bounce sensitivity indicator eps_bounce (A1_fin, A2_fin and A3 again from phi_b_ref, and
A1_fin again on the radial grid refined by its midpoints; not a part of lnD_ren) and, at its
end, lnD_ren, ln gamma = 2 ln(S_E/(2 pi)) - S_E - lnD_ren/2 and the decay rate gamma (printed,
not stored) -> `lnD_ren_<tag>.npz` (lnD_ren and every term).

## 4. Settings and what a run costs

**Options of the driver.**

| option | meaning |
|---|---|
| `--fields x,y,...` | the fields (required) |
| `--couplings 'x2=-2,...'` | the coefficients of the monomials of V and the constant term c (required) |
| `--pair FALSE_TRUE` | the bounce `<false>_<true>`; without it the run lists the vacua and stops |
| `--seed-range LO,HI` | the box [LO,HI]^N of the start points of the vacuum search (default: from a bound of the roots of grad V) |
| `--data-dir DIR` | the data folder (default `results`; a relative DIR lies in the pipeline folder) |
| `--tag TAG` | the run tag in every file name (default: automatic); it must contain `vgeneral_phi_v2` |

Each option can also come from an environment variable, which the command line overrides:
`FIELDS_ARG`, `COUPLINGS_ARG` and `SEEDRANGE_ARG` hold the option with its value
(`FIELDS_ARG='--fields x,y'`, `SEEDRANGE_ARG='--seed-range=LO,HI'`), `PAIR`, `DATA_DIR` and
`TAG` the value alone.  A variable left exported in the shell takes part in every run.

**Settings**, as environment variables in front of the command (`BAND_JOBS=4 ./run_...`):

| variable | default | meaning |
|---|---|---|
| `PY` | `python3` | the Python interpreter |
| `BAND_JOBS` | 2 | the engine workers of stage 1 that run at the same time, one core each |
| `EPS_S2`, `EPS_N` | 1e-2 | the accuracy targets in lnD_ren of the watchers S2-PLATEAU (s2_max) and N-TAIL-BOUND (n_max) |
| `ONSET_TOL`, `A3_TOL` | 0.2, 0.10 | the tolerances of N-ONSET (fit_n_start) and N-ASYMPTOTE (the fitted a) |
| `S2_STEP_TOL`, `SECTOR_STEP_TOL` | 0.005, 1e-3 | the largest change of an s2 integral when every second node is left out: of I_n(s2_max), in units of the largest \|I_n(s2_max)\| (stage 3), and of Delta_n (stages 2a, 2b) |
| `PIN_NMAX`, `PIN_S2MAX`, `PIN_FIT_N_START` | unset | fix the cutoffs, to repeat a stored run: `PIN_NMAX` and `PIN_S2MAX` together fix n_max and s2_max (the first node of the s2 grid >= `PIN_S2MAX`), `PIN_FIT_N_START` fixes fit_n_start; the guards still test |
| `SECTOR_S2_LO` | derived | the lowest s2 node of stages 2a, 2b; set it only with the pins, to repeat a stored run |
| `VGENERAL_PHI_POLISH_TOL` | 1e-10 | stage 0: the tolerance of the solve of the bounce |
| `VGENERAL_PHI_POLISH_MAX_NODES` | 200000 | stage 0: the largest number of grid nodes of that solve |
| `VGENERAL_PHI_SEED_PHITOL` | 1e-8 | stage 0: the profile tolerance of the CT-bounce |

The last three act only in a new `--data-dir` (or under a new `--tag`): a bounce file that
exists is not solved again.  The renormalization scale of lnD_ren is mu = sum_i m_i; it is not
a setting.  The codes of G_ren take `--mu` (default sum_i m_i).  A code run by hand finds its
run through `--data-dir`, `--bounce-npz` and `--tag` (its `--help` gives the defaults).

**Resume.**  Started again with the same command, the run continues where it stopped: stage 0
does not solve the bounce of the tag again, stage 1 computes only its missing slices, and every
other stage is skipped when its file exists, is not older than the files it is computed from
and holds the cutoffs and tolerances of this run.  The automatic tag is kept per bounce and
potential in `autotag_<hash>.txt` of the data folder, so write `--fields` and `--couplings`
exactly as before.  One data folder can hold the runs of several bounces and potentials, each
under its own tag; step 1 overwrites its two files there.  After an update of the code start
new runs in a new `--data-dir`: a resumed run reuses the files of the older code.

**What a run costs.**  A full run of the example, steps 1 to 3, takes about 8 minutes on a
two-core laptop with `BAND_JOBS=2` (step 2, down to lnD_ren, about 5 to 6 of them, step 3 about
2.5) and writes about 6 MB into the data folder and about 2 MB of pictures.  Stage 1, the band,
takes most of the time; set `BAND_JOBS` to the number of free cores.  The band needs more
partial waves the larger the bubble wall radius r_w is in units of the inverse masses: a large
bubble takes longer.

## 5. The plot codes

`plot_computation/` (the driver draws the first two in steps 1 and 2; the runner, the last
entry, draws all but the first for a finished run):

- `plot_vacua_vgeneral_phi_v2.py`: the vacua of step 1 with their labels and heights in the inverted potential -V: the curve -V for one field, the contour map of -V for two, the vacua in field space colored by their height for three.
- `plot_bounce_gallery_vgeneral_phi_v2.py`: the bounce of the run: its profiles phi'_i(r) with S_E and, for two or three fields, its path on the potential with the labeled vacua.
- `plot_det_C_vgeneral_phi_v2.py`: |det C(n, s2)| against s2 for n = 0 and n = 1, with the zero crossings s2_z = -omega2_00 and -omega2_10.
- `plot_G_partial_trace_n0_vgeneral_phi_v2.py`: the traced Green's function of the partial wave n = 0 against s2, the negative mode contribution 1/(omega2_00 + s2) and their difference.
- `plot_G_partial_trace_n1_vgeneral_phi_v2.py`: the same for n = 1 with the zero mode contribution 4/(omega2_10 + s2).
- `partial_trace_sector_common_vgeneral_phi_v2.py`: draws the curves of the two figures above.
- `plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2.py`: the unrenormalized projected core equation against the upper limit Lambda^2 of its s2 integral; it keeps changing with Lambda^2, the UV divergence of the unrenormalized determinant.
- `plot_lnD_ren_<part>_vs_<cutoff>_vgeneral_phi_v2.py`, six codes with `<part>` = `numerical_part`, `analytical_part`, `numerical_plus_analytical_part` and `<cutoff>` = `s2` (Lambda^2 of the s2 integrals) or `n` (n_c of the wave sums): that part of lnD_ren against that cutoff.
- `lnD_ren_parts_common_vgeneral_phi_v2.py`: computes and draws the curves of these six figures.
- `plot_lnD_ren_high_n_fit_vgeneral_phi_v2.py`: (n+1)^3 I_n(inf) against n with the fit function of the high-n tail, its fit window and the two limits a and A3.
- `plot_common_vgeneral_phi_v2.py`: draws nothing; reads the stage files of a run and gives every plot code its figure folder, sizes and saving.
- `run_diagnostic_plots_vgeneral_phi_v2.sh <DATA_DIR> [TAG] [BOUNCE_NPZ] [OUT_DIR]`: runs the plot codes of this folder on one run.

`plot_add_on_greensfct/` (each reads the file of its add-on code at the same s2 and n):

- `plot_fv_free_modes_v2.py`: the free modefunctions B^-_i = I_nu(kappa_i r)/r and B^+_i = K_nu(kappa_i r)/r of one partial wave, as ln B^pm against r.
- `plot_h_functions_v2.py`: every entry of h^-(r) and h^+(r) of one partial wave against r.
- `plot_greensfct_off_coincident_radial_v2.py`: every entry of G_n(r, r', s2) as a surface over (r, r').
- `plot_greensfct_coincident_unrenorm_v2.py`: every entry of the unrenormalized G(x, x, s2) against r, the wave sum cut at n_max and at n_max/2.
- `plot_greensfct_coincident_renorm_v2.py`: every entry of G_ren(x, x, s2) against r with its three terms G_dyson_geq2_matrix, G0_fv_ren_addback_matrix and G1_ren_addback_matrix.
- `plot_toolbox_v2.py`: the shared part of these figures: the command line, the reader of the add-on files, the grid of surfaces of the radial figure and the saving.

`plot_computation_aside/`:

- `plot_hessian_components_vgeneral_phi_v2.py`: every entry of H'(phi_b(r)) against r with its false-vacuum value m_i^2 delta_ij and the radii r_w,i.
- `plot_hessian_eigenvalues_vgeneral_phi_v2.py`: the eigenvalues lambda'^(a)(r) of H'(phi_b(r)) against r, with the m_i^2 and r_w.
- `plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2.py`: for two fields only, the eigenvectors e'^(a)(r) of H'(phi_b(r)) along the bounce and their rotation angle theta'(r).
- `plot_aside_common_vgeneral_phi_v2.py`: draws nothing; the command line and the reader of the aside files.
