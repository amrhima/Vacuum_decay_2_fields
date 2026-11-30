# computation_aside -- the Hessian along the bounce

The two codes of this folder describe the Hessian in the primed field space frame along the bounce,
the potential term of the fluctuation operator: its entries, with the radius of the steepest slope of
every bounce profile, and its eigenvalues and eigenvectors.  It is an aside: no stage of the driver
(the main `README.md`) runs it, and lnD_ren and G_ren do not use it.

In the primed field space frame of the false vacuum, phi = phi_fv + L phi' with the rotationmatrix L,
the Hessian at the false vacuum is diagonal, H'(0) = diag(m_i^2), component 1 the heaviest.  With the
bounce inserted it is

```
[H'(phi_b(r))]_ij = [L^T H(phi_fv + L phi_b(r)) L]_ij = m_i^2 delta_ij + [U_int(r)]_ij,
```

in general neither diagonal nor constant in r: its off-diagonal entries couple the field components.
Deep in the false vacuum region it relaxes onto diag(m_i^2).

## The tree

```
bounce_data_<tag>.npz (stage 0)   R, phi_b and the potential; load_background builds m_i^2, U_int(r)
          |
          v
H_b_matrix(r) = [H'(phi_b(r))]_ij = diag(m_i^2) + U_int(r)          (hessian_matrix_along_bounce)
          |
          +--> its entries and the radius r_w,i of every bounce profile
          |      hessian_components_wall_vgeneral_phi_v2   -> hessian_components_wall_<tag>.npz
          +--> its eigenvalues lambda'^(a)(r), eigenvectors e'^(a)(r) and tilt angles
                 hessian_eigenproblem_vgeneral_phi_v2      -> hessian_eigenproblem_<tag>.npz
```

The two codes run side by side: the eigenproblem builds H_b_matrix with `hessian_matrix_along_bounce` of
the first code and does not read its file.

## Running the codes

From the pipeline folder, once the bounce file of the run exists:

```
python3 computation_aside/hessian_components_wall_vgeneral_phi_v2.py \
        --bounce-npz results/bounce_data_<tag>.npz --data-dir results --tag <tag>
python3 computation_aside/hessian_eigenproblem_vgeneral_phi_v2.py \
        --bounce-npz results/bounce_data_<tag>.npz --data-dir results --tag <tag>
```

`--bounce-npz` is the bounce file (default `$VGENERAL_PHI_BOUNCE_NPZ`), `--data-dir` the folder the
output is written into (default `$VGENERAL_PHI_DATA`, else the current folder), `--tag` the run tag in
the output name, by which the figures find the file (default: the tag of the bounce file name
`bounce_data_<tag>.npz`).  Each code prints a summary of its result and writes its file of the tree
into `--data-dir`, with the keys below and the stamps `bounce_sha`, `potential_id`, `code_version`.

## The codes

**`hessian_components_wall_vgeneral_phi_v2.py`** -- every entry of H_b_matrix(r) along the bounce, and
the radius of the steepest slope of every bounce profile,

```
r_w,i = the radius of the largest |dphi^b_i/dr|,
```

with dphi^b_i/dr from second-order differences on the radial grid R.  The profile phi^b_i(r) is the
bounce along the false-vacuum eigenvector e^(i), column i of L, not in general the field i of
`--fields`.  It prints r_w,i of every profile, the bubble wall radius r_w (the steepest slope of the
whole bounce) and, for every entry i <= j, its false-vacuum value, its value at r_max and its largest
departure.  Writes `R`, `H_b_matrix` (axes r, i, j), `r_w_per_field` (r_w,i;
NaN for a profile the bounce does not move, whose largest slope is at most `ROUNDOFF_REL` = 1e-8 of
the largest slope of all profiles), `wall_slope` (|dphi^b_i/dr| at r_w,i), `r_w`, `m2`, `N`.

**`hessian_eigenproblem_vgeneral_phi_v2.py`** -- the eigenvalues lambda'^(a)(r) and the eigenvectors
e'^(a)(r) of H_b_matrix at every radius r_k of the radial grid R, and the tilt of every eigenvector away
from its own primed axis,

```
[H'(phi_b(r_k))]_ij e'^(a)_j(r_k) = lambda'^(a)(r_k) e'^(a)_i(r_k),   a = 1..N
tilt_a(r) = arccos |e'^(a)_a(r)|   in [0, pi/2]
```

The eigenvalues are the local curvatures of the potential along the bounce, the tilts the mixing of
the field components.  The eigenvalue curves are followed continuously in r from r_max inwards: curve
a starts on m_a^2 with its eigenvector on the primed axis a (`e'^(a)_a > 0`), and at every radius the
eigenvectors are paired one to one with those of the next radius outwards by the largest sum of
overlaps, so a curve keeps its label where two curves cross.  Where two eigenvalue curves come closer
than 1e-6 of the spread of all eigenvalues the code warns: there the eigenvectors, and the tilt angles,
are not unique (for equal masses m_i = m_j only the small tail of U_int fixes the eigenvectors of that
pair at r_max, so their tilt there need not vanish).  For two fields with m_1 > m_2 both tilts equal
|theta'(r)|, the rotation angle of the eigenvectors against the primed axes, as long as the two
eigenvalues do not cross.
Writes `R`, `H_b_matrix`, `eigenvalues` (axes r, a), `eigenvectors_matrix` (axes r, i, a:
column a is e'^(a)), `tilt_angles` (axes r, a), `r_w`, `m2`, `N`.

## Plot codes (`plot_computation_aside/`)

Each plot code reads one output file of this folder from `--data-dir`, found by `--tag` (default: the
tag of the bounce file name), and writes `<plot code>_<bounce>.png` into
`pictures/pictures_<potential>_<bounce>/computation_aside/` of the pipeline (`--out-dir`: another
folder); the bounce file (`--bounce-npz`, default `$VGENERAL_PHI_BOUNCE_NPZ`, else
`bounce_data_<tag>.npz` in `--data-dir`, without `--tag` the one bounce file there) names the picture
and its folder.

```
python3 plot_computation_aside/plot_hessian_eigenvalues_vgeneral_phi_v2.py \
        --data-dir results --tag <tag>
```

* `plot_hessian_components_vgeneral_phi_v2.py`: every entry `[H'(phi_b(r))]_ij` against r, with its
  false-vacuum value `m_i^2 delta_ij` (dotted) and r_w,i of every bounce profile (dashed); one panel
  for one or two fields, one panel per entry i <= j for three or more.
* `plot_hessian_eigenvalues_vgeneral_phi_v2.py`: the eigenvalue curves `lambda'^(a)(r)`, the
  false-vacuum values m_a^2 they settle on, and the bubble wall radius r_w.
* `plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2.py` (two fields only): the rotation angle
  `theta'(r) = 1/2 atan2(2 [H']_12, [H']_11 - [H']_22)` in degrees and the eigenvectors
  `e'^(1) = (cos theta', sin theta')`, `e'^(2) = (-sin theta', cos theta')` as arrows along the bounce
  (e'^(1) the eigenvector of the larger eigenvalue).

`plot_aside_common_vgeneral_phi_v2.py` holds their command line and the reader of the files of this
folder.
