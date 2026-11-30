"""pipeline_helpers_vgeneral_phi_v2.py -- the library that every stage code,
the add-on and the tests import: the background of every stage, built from
the bounce file of stage 0, and the handling of the stage files.

The background (load_background), in the primed field space frame:
    R, phi_b(r)       the radial grid, R[-1] = r_max, and the bounce on it
    m_i^2             the squared tree-level masses at the false vacuum,
                      H'(0) = diag(m_i^2), heaviest first
    mu = sum_i m_i    the renormalization scale (the pipeline's choice)
    [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij, the interaction
                      Hessian, and tr[U_int(r)^3]
and the bubble wall radius r_w (wall_radius).  The number of fields N is
read from the bounce file; nothing here assumes a value of N.

The stage files: every stage writes its result file <stage>_<tag>.npz
(stage_paths, atomic_savez); from stage 0a on this file carries three stamps
(provenance_stamp), one of them the fingerprint of the bounce file it was
computed from, and a later stage reads it through load_stage_npz, which
checks that fingerprint.
The band slices of stage 1 are read through read_band_tables.

READS   the bounce file bounce_data_<tag>.npz (R, phi_b, params, fields,
        false_vac, true_vac, L_matrix, pair_name), the stage files, the
        band slices residual_band_<tag>_s2<v>[_n<lo>to<hi>].npz and
        band_manifest_<tag>.json.
WRITES  nothing itself (atomic_savez writes the files of the stages).
"""
import glob
import hashlib
import json
import os
import numpy as np
import potential_vgeneral_phi_v2 as potential_mod

# The version stamps, stored under the key code_version: the pipeline's in
# every stage file, the engine's in every band slice.  read_band_tables refuses
# a slice of another engine version, so the engine stamp is raised whenever
# the content of a slice changes (its numbers beyond the LSODA tolerances, its
# keys, its s2 nodes): a stored slice of the older engine then stops stage 1
# ([ABORT BAND-TABLES]) and is computed again only after it is deleted.
VGENERAL_PHI_PIPELINE_VERSION = 'vgeneral_phi_v2.5'
VGENERAL_PHI_ENGINE_VERSION = 'vgeneral_phi_v2.5'


# --------------------------------------------------------------------------- #
#  The background of every stage: the bounce, m_i^2, mu, U_int, r_w           #
# --------------------------------------------------------------------------- #
def read_bounce_npz(bounce_data):
    """The bounce of an open bounce file `bounce_data` (np.load):
        R (nR,), phi_b (nR, N) in the primed field space frame, params (the
        couplings of V), false_vac (N,) in the original frame, fields.
    GUARD BOUNCE-SCHEMA: the file holds phi_b and fields, one coupling per
    monomial of degree <= 4 in the N fields (C(N+4, 4) of them) and a bounce
    of N components."""
    R = np.asarray(bounce_data['R'], float)
    false_vac = np.asarray(bounce_data['false_vac'], float)
    if 'phi_b' not in bounce_data.files or 'fields' not in bounce_data.files:
        raise RuntimeError(
            '[ABORT BOUNCE-SCHEMA] the bounce file holds no phi_b or no '
            'fields: it was not written by stage 0 (bounce_vgeneral_phi_v2).')
    phi_b = np.asarray(bounce_data['phi_b'], float)
    fields = tuple(str(f) for f in np.asarray(bounce_data['fields']).ravel())
    params = np.asarray(bounce_data['params'], float)
    n_monomials = len(potential_mod.monomial_order(fields))
    if params.size != n_monomials:
        raise RuntimeError(
            f'[ABORT BOUNCE-SCHEMA] the bounce file holds {params.size} '
            f'couplings, but V of the fields {fields} has {n_monomials} '
            f'monomials of degree <= 4: it was solved for other fields.')
    if phi_b.ndim != 2 or phi_b.shape[1] != len(fields):
        raise RuntimeError(
            f'[ABORT BOUNCE-SCHEMA] the bounce phi_b has the shape '
            f'{phi_b.shape}, not (nR, {len(fields)}) for the fields {fields}.')
    return R, phi_b, params, false_vac, fields


def load_background(bounce_npz):
    """The background of every stage from the bounce file `bounce_npz`, a dict:
        R         (nR,)     the radial grid, R[-1] = r_max
        phi_b     (nR, N)   the bounce in the primed field space frame
        fields, N, params   the field names, their number, the couplings
        pot_prime           V' and its derivatives (PrimedPotential)
        m2        (N,)      m_i^2, heaviest first;  m_min2 = min_i m_i^2
        mu                  the renormalization scale, mu = sum_i m_i
        U_int_matrix (nR,N,N)  [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij
        U_int3_trace (nR,)     tr[U_int(r)^3]"""
    if not bounce_npz:
        raise RuntimeError('[ABORT] --bounce-npz (or VGENERAL_PHI_BOUNCE_NPZ) is required.')
    bounce_data = np.load(bounce_npz)
    R, phi_b, params, false_vac, fields = read_bounce_npz(bounce_data)
    true_vac = np.asarray(bounce_data['true_vac'], float)
    N = len(fields)
    pot_prime = potential_mod.PrimedPotential(params, false_vac, fields)
    # ---- GUARD BOUNCE-BASIS: phi_b is stored in the primed field space frame
    # of the rotationmatrix L of H(phi_fv) = L diag(m_i^2) L^T, kept in the
    # bounce file as L_matrix.  numpy.linalg.eigh fixes L only up to the
    # sign of each column (and a rotation among equal masses), so the L built
    # here again must be the stored one.
    L_matrix_stored = np.asarray(bounce_data['L_matrix'], float)
    dev_L = float(np.max(np.abs(L_matrix_stored - pot_prime.L_matrix)))
    if dev_L > 1e-10:
        raise RuntimeError(
            f'[ABORT BOUNCE-BASIS] the rotationmatrix L built here differs '
            f'from the stored L_matrix by up to {dev_L:.2e} (limit '
            f'1e-10): eigh chose other signs of its columns (or another '
            f'basis for equal masses) on this installation.  Solve the '
            f'bounce again: start again with another --tag or --data-dir '
            f'(stage 0 does not solve an existing bounce file again).')
    # ---- GUARD FV-STATIONARITY: the primed origin phi_fv must be a
    # critical point of V: the bounce decays to it, so that U_int vanishes
    # outside the wall.  The test of GUARD FALSE-VACUUM of stage 0: one Newton
    # step (fv_newton_step) of at most FALSE_VAC_OFFSET_MAX times the distance
    # of the two vacua.
    vacuum_separation = float(np.linalg.norm(true_vac - false_vac))
    fv_newton_offset = fv_newton_step(pot_prime)
    if fv_newton_offset > FALSE_VAC_OFFSET_MAX * vacuum_separation:
        raise RuntimeError(
            f'[ABORT FV-STATIONARITY] one Newton step moves the stored false '
            f'vacuum {np.array2string(false_vac, precision=10)} by {fv_newton_offset:.3e} '
            f'= {fv_newton_offset / vacuum_separation:.2e} of the vacuum separation {vacuum_separation:.6g} (limit '
            f'{FALSE_VAC_OFFSET_MAX:g}) -- phi_fv is not a critical point of '
            f"V, so the bounce comes to rest away from phi_fv and U_int = "
            f"H'(phi_b) - diag(m_i^2) does not vanish outside the wall.  "
            f'Start again with another --tag or --data-dir: stage 0 does not '
            f'solve an existing bounce file again, and its GUARD FALSE-VACUUM '
            f'tests the new one.')

    m2, mu = m2_and_mu(pot_prime)
    m_min2 = float(m2.min())
    U_int_matrix = interaction_hessian_matrix(pot_prime, phi_b)
    U_int3_trace = trace_U_int_cubed(U_int_matrix)
    return dict(R=R, phi_b=phi_b, fields=fields, N=N, params=params,
                pot_prime=pot_prime, m2=m2,
                m_min2=m_min2, mu=mu, U_int_matrix=U_int_matrix, U_int3_trace=U_int3_trace)


# FALSE_VAC_OFFSET_MAX: the largest Newton step |H'(0)^-1 grad' V'(0)| allowed
# at the stored false vacuum, as a fraction of the distance of the two vacua
# (GUARDS FALSE-VACUUM of stage 0 and FV-STATIONARITY; stage 0 also compares
# the vacua of a stored bounce file with the requested ones to this
# precision).  It is small because lnD_ren reacts strongly: if the critical
# point lies at delta (primed frame), the bounce rests at delta outside the
# wall, [U_int]_ii = sum_k gbar_iik delta_k (gbar_ijk = d^3V'/dphi'_i dphi'_j
# dphi'_k at the origin) stays nonzero out to r_max, and the tadpole moment
# M_i = 2 pi^2 Int dr r^3 [U_int]_ii moves lnD_ren by about
#     (r_max^4/32) sum_i m_i^2 [ln(m_i^2/mu^2) - 1] sum_k gbar_iik delta_k.
# The vacua of find_all_minima end with a Newton step and lie far below the
# limit (unless V is written with its origin far from its vacua: then its
# coefficients cancel, and the origin should be moved towards the vacua).
FALSE_VAC_OFFSET_MAX = 1e-9


def fv_newton_step(pot_prime):
    """|delta| of one Newton step for grad V = 0 from the primed origin,
    delta = H'(0)^-1 grad' V'(0): how far the stored false vacuum lies from
    the critical point (the length is the same in both frames: L is
    orthogonal).  GUARD FALSE-VACUUM: aborts when H'(0) is singular."""
    origin = np.zeros(pot_prime.N)
    try:
        step = np.linalg.solve(pot_prime.H_matrix(origin), pot_prime.dV(origin))
    except np.linalg.LinAlgError:
        raise RuntimeError(
            f'[ABORT FALSE-VACUUM] the Hessian at the false vacuum '
            f'{np.round(pot_prime.false_vac, 6)} is singular: the false '
            f'vacuum is no nondegenerate minimum (a flat direction, a '
            f'massless field component).')
    return float(np.linalg.norm(step))


def m2_and_mu(pot_prime):
    """(m2, mu): the squared tree-level masses at the false vacuum, m_i^2 =
    PrimedPotential.m2 (H'(0) = diag(m_i^2), heaviest first), and the
    renormalization scale mu = sum_i m_i.
    mu is a choice: at fixed couplings lnD_ren depends on mu only through the
    two addbacks A1_fin and -A2_fin/2,
        mu d lnD_ren/dmu = -sum_i m_i^2 M_i/(8 pi^2)
                           - (1/8) Int dr r^3 tr[U_int^2],
        M_i = 2 pi^2 Int dr r^3 [U_int]_ii,
    and S_E + lnD_ren/2 is independent of mu at one loop when the couplings
    run with mu.
    GUARD FV-MASS-POSITIVE: every m_i^2 > 0 (the false vacuum is a minimum
    and has no massless field component); m_i and ln(m_i^2/mu^2) need it."""
    m2 = pot_prime.m2.copy()
    if not np.all(m2 > 0.0):               # False also for a NaN
        raise RuntimeError(
            f'[ABORT FV-MASS-POSITIVE] m_i^2 = {m2} at the false vacuum: not '
            f'all positive, so the false vacuum is no minimum or has a '
            f'massless field component (mu = sum_i m_i and ln(m_i^2/mu^2) '
            f'need m_i^2 > 0).')
    return m2, float(np.sum(np.sqrt(m2)))


def interaction_hessian_matrix(pot_prime, phi_b):
    """The interaction Hessian along a profile phi_b (nR, N),
        [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij,
    the field-dependent part of the Hessian (the Hessian of the cubic and
    quartic terms of V'), zero at the false vacuum; the Born series of ln D
    and the Dyson series of the Green's function are series in U_int.  Shape
    (nR, N, N) [radius, i, j]."""
    return pot_prime.H_matrix(phi_b) - np.diag(pot_prime.m2)


# ROUNDOFF_REL: an entry smaller than this fraction of the largest entry of
# the same array is round-off and counts as zero.
ROUNDOFF_REL = 1e-8


def coupled_pairs_matrix(U_int_matrix):
    """(N, N) bool: True for the pairs (i, j) of field components that U_int
    couples, max_r |[U_int(r)]_ij| > ROUNDOFF_REL max_{r,k,l} |[U_int(r)]_kl|
    (a smaller entry is round-off and counts as zero; U_int itself is not
    changed).  The diagonal entry (i, i) says whether U_int acts on the field
    component i at all."""
    U_size_matrix = np.abs(U_int_matrix).max(axis=0)                 # (N, N): largest |U_ij| over r
    return U_size_matrix > ROUNDOFF_REL * U_size_matrix.max()


def trace_U_int_cubed(U_int_matrix):
    """tr[U_int(r)^3] = sum_ijk [U_int]_ij [U_int]_jk [U_int]_ki on the radial
    grid, shape (nR,): the trace in A3, in baacke_c and in the two radial
    integrals of R_n of the high-s2 tail."""
    return np.trace(U_int_matrix @ U_int_matrix @ U_int_matrix, axis1=1, axis2=2)


def wall_radius(R, phi_b):
    """The bubble wall radius r_w: the radius R[k] of the steepest slope of
    the bounce phi_b (nR, N), where |dphi_b/dr| is largest (the length of the
    vector over the N field components, the same in both frames)."""
    R = np.asarray(R, float)
    dphi_b = np.gradient(np.asarray(phi_b, float), R, axis=0)
    slope = np.sqrt(np.sum(dphi_b * dphi_b, axis=1))
    return float(R[np.argmax(slope)])


# --------------------------------------------------------------------------- #
#  Reading and writing the stage files                                        #
# --------------------------------------------------------------------------- #
def load_stage_npz(path, bounce_npz, rerun_hint):
    """The stage file `path`, opened after the check that it was computed
    from this bounce: its key bounce_sha must equal
    bounce_fingerprint(bounce_npz).  A missing file, a missing stamp or
    another bounce abort and name `rerun_hint`, the stage to run."""
    if not os.path.isfile(path):
        raise RuntimeError(f'[ABORT] stage output missing: {path} -- run '
                           f'{rerun_hint} first.')
    stage_npz = np.load(path)
    if 'bounce_sha' not in stage_npz.files:
        raise RuntimeError(
            f'[ABORT] {os.path.basename(path)} carries no bounce fingerprint '
            f'(npz key bounce_sha), so it cannot be shown to belong to this '
            f'bounce -- rerun {rerun_hint}.')
    cur_fingerprint = bounce_fingerprint(bounce_npz)
    if not cur_fingerprint:
        raise RuntimeError(
            f'[ABORT] cannot checksum the bounce npz {bounce_npz!r}, so '
            f'{os.path.basename(path)} cannot be checked against it -- pass '
            f'--bounce-npz (or set $VGENERAL_PHI_BOUNCE_NPZ) to the readable '
            f'bounce file.')
    if str(stage_npz['bounce_sha']) != cur_fingerprint:
        raise RuntimeError(
            f'[ABORT] {os.path.basename(path)} was computed against a '
            f'different bounce (fingerprint {str(stage_npz["bounce_sha"])[:8]} != '
            f'{cur_fingerprint[:8]}) -- rerun {rerun_hint} or point '
            f'--bounce-npz at the right file.')
    return stage_npz


def read_band_tables(data_dir, tag, *, expect_bounce_fingerprint, params,
                     fields, expect_tol=None, manifest_path=None, s2_cap=None):
    """The band of stage 1: every slice file of this tag,
    residual_band_<tag>_s2<v>.npz and the files of waves added later,
    residual_band_<tag>_s2<v>_n<lo>to<hi>.npz, merged into
        tables[s2][n] = G_partial_trace_n_geq3(n, s2).
    Returns (s2_values ascending, tables, the list of the files read).
    Slices above s2_cap are not read (left by an earlier run that went to a
    higher s2).  GUARD BAND-TABLES aborts on a slice that does not belong to
    this run: no stamps; another bounce (bounce_sha); another potential
    (potential_id from the slice's m2 and the run's couplings: with the same
    bounce file only a changed order of the monomials in the potential
    module can differ); another engine version (code_version); other LSODA
    tolerances (rtol, atol, if expect_tol is given); and on a wave stored
    twice at one s2 with values that differ by more than 1e-10 (relative).
    GUARD MANIFEST (if manifest_path is given): the files read are exactly
    the `slices` of band_manifest_<tag>.json."""
    tables, files = {}, []
    for f in sorted(glob.glob(os.path.join(
            data_dir, f'residual_band_{tag}_s2*.npz'))):
        name = os.path.basename(f)
        with np.load(f) as slice_npz:
            s2 = float(slice_npz['s2'])
            if s2_cap is not None and s2 > s2_cap:      # s2_cap is a node value
                continue
            files.append(f)
            missing_stamps = [k for k in ('bounce_sha', 'potential_id', 'm2',
                                          'code_version', 'rtol', 'atol')
                              if k not in slice_npz.files]
            if missing_stamps:
                raise RuntimeError(
                    f'[ABORT BAND-TABLES] {name} carries no {missing_stamps} stamp '
                    f'-- not a slice of the band engine; delete or retag it.')
            fingerprint = str(slice_npz['bounce_sha'])
            if fingerprint != expect_bounce_fingerprint:
                raise RuntimeError(
                    f'[ABORT BAND-TABLES] {name} was computed against a '
                    f'different bounce (fingerprint {fingerprint[:12]}... vs '
                    f'{expect_bounce_fingerprint[:12]}...) -- delete or '
                    f'retag it.')
            slice_potential_id = str(slice_npz['potential_id'])
            run_potential_id = potential_id(np.asarray(slice_npz['m2'], float),
                                            params, fields)
            if slice_potential_id != run_potential_id:
                raise RuntimeError(
                    f'[ABORT BAND-TABLES] {name} was integrated against a '
                    f'different potential:\n'
                    f'    slice stamp : {slice_potential_id}\n'
                    f'    current     : {run_potential_id}\n'
                    f'The bounce fingerprint matched, so the model is the '
                    f'run\'s own: either the potential module\'s monomial basis '
                    f'order changed since the slice was integrated (the '
                    f'coupling vector now means another potential) or the '
                    f'slice\'s m2 disagrees with its own stamp.  Regenerate '
                    f'the band.')
            slice_engine_version = str(slice_npz['code_version'])
            if slice_engine_version != VGENERAL_PHI_ENGINE_VERSION:
                raise RuntimeError(
                    f'[ABORT BAND-TABLES] {name} carries the engine version '
                    f'{slice_engine_version!r}, not the current '
                    f'{VGENERAL_PHI_ENGINE_VERSION!r} -- delete or retag it.')
            if expect_tol is not None:
                slice_tol = (float(slice_npz['rtol']), float(slice_npz['atol']))
                if slice_tol != tuple(expect_tol):
                    raise RuntimeError(
                        f'[ABORT BAND-TABLES] {name} used engine tolerances '
                        f'{slice_tol} != expected {tuple(expect_tol)} -- delete '
                        f'or retag it.')
            partial_traces_at_s2 = tables.setdefault(s2, {})
            for n, v in zip(np.asarray(slice_npz['n_values'], int),
                            np.asarray(slice_npz['G_partial_trace_n_geq3'], float)):
                n = int(n)
                if n in partial_traces_at_s2 and abs(v - partial_traces_at_s2[n]) > 1e-10 * max(abs(v), 1e-30):
                    raise RuntimeError(
                        f'[ABORT BAND-TABLES] wave n={n} at s2={s2:g} is stored '
                        f'twice, in {name} and in another slice file of this '
                        f's2, with different values ({partial_traces_at_s2[n]!r} '
                        f'vs {v!r}) -- delete the slice files of this s2.')
                partial_traces_at_s2[n] = float(v)
    if manifest_path:
        with open(manifest_path) as fh:
            manifest_slices = set(os.path.basename(x) for x in json.load(fh)['slices'])
        slices_read = set(os.path.basename(f) for f in files)
        extra = sorted(slices_read - manifest_slices)
        missing = sorted(manifest_slices - slices_read)
        if extra or missing:
            raise RuntimeError(
                f'[ABORT MANIFEST] band slice set does not match '
                f'{os.path.basename(manifest_path)}: EXTRA (foreign) {extra}; '
                f'MISSING {missing}.  Remove the foreign slice(s) or '
                f'regenerate the band.')
    return np.array(sorted(tables.keys())), tables, files


def require_finite(arr, msg):
    """Abort with the text `msg` when `arr` holds a NaN or an inf: a failed
    solve must stop the run, never count as zero (as it would in np.nansum)."""
    arr = np.asarray(arr)
    not_finite = ~np.isfinite(arr)
    if not_finite.any():
        raise RuntimeError(f'{msg} ({int(not_finite.sum())} of {arr.size} '
                           f'values are not finite).')


def atomic_savez(path, **kwds):
    """np.savez(path, **kwds), written safely: the arrays go into a temporary
    file in the same folder, which is then renamed to `path` in one step.  A
    run that is killed while writing therefore never leaves a half-written
    file; the temporary name starts with a dot, so it is never read as a band
    slice."""
    final_path = path if str(path).endswith('.npz') else f'{path}.npz'
    folder, name = os.path.split(final_path)
    temp_path = os.path.join(folder or '.', f'.{name}.tmp{os.getpid()}.npz')
    np.savez(temp_path, **kwds)
    os.replace(temp_path, final_path)


# --------------------------------------------------------------------------- #
#  File names, the three common options, the stamps of the stage files        #
# --------------------------------------------------------------------------- #
def stage_paths(data_dir, tag):
    """The file of every stage in data_dir, {key: path}: bounce (stage 0,
    bounce_data_<tag>.npz), eig_n0 (0a), eig_n1 (0b), band_cutoffs (1),
    sector_n0 (2a), sector_n1 (2b), band_integrals (3), tail_high_n (4),
    addback_tadpole (5), addback_fish (6), lnD_ren (7, the result); every
    file but the bounce is <key>_<tag>.npz.  The driver writes the same
    names."""
    return {
        'bounce':         os.path.join(data_dir, f'bounce_data_{tag}.npz'),
        'eig_n0':         os.path.join(data_dir, f'eig_n0_{tag}.npz'),
        'eig_n1':         os.path.join(data_dir, f'eig_n1_{tag}.npz'),
        'band_cutoffs':   os.path.join(data_dir, f'band_cutoffs_{tag}.npz'),
        'sector_n0':      os.path.join(data_dir, f'sector_n0_{tag}.npz'),
        'sector_n1':      os.path.join(data_dir, f'sector_n1_{tag}.npz'),
        'band_integrals': os.path.join(data_dir, f'band_integrals_{tag}.npz'),
        'tail_high_n':    os.path.join(data_dir, f'tail_high_n_{tag}.npz'),
        'addback_tadpole': os.path.join(data_dir,
                                        f'addback_tadpole_{tag}.npz'),
        'addback_fish':    os.path.join(data_dir, f'addback_fish_{tag}.npz'),
        'lnD_ren':        os.path.join(data_dir, f'lnD_ren_{tag}.npz'),
    }


def add_standard_cli(parser):
    """The three options of every stage, --data-dir, --bounce-npz and --tag
    (its own options follow); parse_standard_cli fills in a missing --tag."""
    parser.add_argument('--data-dir',
                        default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                        help='data directory (all stage npz live here; '
                             'default $VGENERAL_PHI_DATA, else the current '
                             'folder)')
    parser.add_argument('--bounce-npz',
                        default=os.environ.get('VGENERAL_PHI_BOUNCE_NPZ'),
                        help='the bounce npz of stage 0 (bounce_data_<tag>.npz, '
                             'read by load_background; default '
                             '$VGENERAL_PHI_BOUNCE_NPZ)')
    parser.add_argument('--tag', default=None,
                        help='run tag in every file name (default: the tag '
                             'of the bounce file name bounce_data_<tag>.npz; '
                             'stage 0, which writes that file: '
                             'vgeneral_phi_v2)')
    return parser


def parse_standard_cli(parser):
    """parser.parse_args(), with a missing --tag filled in: the tag of the
    bounce file name bounce_data_<tag>.npz (tag_of_bounce_npz)."""
    args = parser.parse_args()
    if args.tag is None:
        args.tag = tag_of_bounce_npz(args.bounce_npz)
    return args


def bounce_fingerprint(path):
    """The fingerprint of a bounce file: the SHA-256 checksum of its bytes,
    64 hexadecimal characters that change with any byte of the file ('' when
    there is no such file).  Every stage file stores it under the key
    bounce_sha, so that a later stage can check that it reads results of the
    same bounce."""
    if not path or not os.path.isfile(path):
        return ''
    with open(path, 'rb') as bounce_file:
        return hashlib.sha256(bounce_file.read()).hexdigest()


def potential_id(m2, params, fields):
    """The identity of the potential as a text 'm2=<m_i^2>|phys=<checksum>':
    the m_i^2 to 6 decimals, and the first 12 characters of the SHA-256
    checksum of the couplings params (to 12 decimals) together with the order
    of the monomials of `fields` that they multiply.  It is made from these
    numbers, not from the code, so an edit of a comment in the potential
    module leaves it unchanged."""
    content = (
        tuple(round(float(v), 12) for v in np.asarray(params, float)),
        tuple(potential_mod.monomial_order(tuple(fields))),
    )
    couplings_hash = hashlib.sha256(repr(content).encode()).hexdigest()[:12]
    m2_text = ','.join(str(round(float(v), 6))
                       for v in np.asarray(m2, float).ravel())
    return f"m2={m2_text}|phys={couplings_hash}"


def provenance_stamp(bounce_npz, m2, params, fields):
    """The three stamps of every stage file, as a dict: bounce_sha (the
    fingerprint of the bounce file), potential_id (of m2, params, fields)
    and code_version = VGENERAL_PHI_PIPELINE_VERSION."""
    return dict(bounce_sha=bounce_fingerprint(bounce_npz),
                potential_id=potential_id(m2, params, fields),
                code_version=VGENERAL_PHI_PIPELINE_VERSION)


def s2_filetag(s2):
    """s2 as it appears in file names (add-on files, figures): 6 decimals,
    '.' -> 'p' (0.5 -> '0p500000'); two values of s2 that agree to 6
    decimals get one name (every s2 < 5e-7 is '0p000000'), so the second
    file overwrites the first.  The band slices carry band_s2_text
    instead: the s2 grid of the band reaches down to the lowest s2 scale of
    the bounce, which 6 decimals may not resolve."""
    return f'{float(s2):.6f}'.replace('.', 'p')


def band_s2_text(s2):
    """A node s2 of the band as text, 7 significant digits ('.6e').  The s2
    grid of the band is rounded to this text, so the node, the command line
    of the engine workers and the slice file name (with '.' -> 'p') all hold
    the same number."""
    return f'{float(s2):.6e}'


def bounce_name(bounce_data):
    """The bounce name <false>_<true>, the labels of its false and its true
    vacuum (e.g. M1_TV): the key pair_name of an open bounce file
    `bounce_data` (or of its dict), the name every figure file and picture
    folder carries.  GUARD BOUNCE-SCHEMA: the file holds pair_name."""
    if 'pair_name' not in bounce_data:
        raise RuntimeError('[ABORT BOUNCE-SCHEMA] the bounce file holds no '
                           'pair_name: it was not written by stage 0 '
                           '(bounce_vgeneral_phi_v2).')
    return str(bounce_data['pair_name'])


def tag_of_bounce_npz(bounce_npz):
    """The run tag <tag> in the name bounce_data_<tag>.npz of a bounce file.
    No bounce file, or a name of another form, aborts."""
    if not bounce_npz:
        raise SystemExit('[ABORT] --bounce-npz (or VGENERAL_PHI_BOUNCE_NPZ) '
                         'is required.')
    name = os.path.basename(str(bounce_npz))
    if not (name.startswith('bounce_data_') and name.endswith('.npz')
            and len(name) > len('bounce_data_.npz')):
        raise SystemExit(f'[ABORT] the bounce file {name} is not named '
                         f'bounce_data_<tag>.npz, so its name gives no run '
                         f'tag -- rename it (or pass --tag, if the code '
                         f'takes it).')
    return name[len('bounce_data_'):-len('.npz')]


# --------------------------------------------------------------------------- #
#  Array layout: the radius as the first index                                #
# --------------------------------------------------------------------------- #
def radius_first(y):
    """An array [..., radius], as the ODE solver and the Bessel tables give
    it, rearranged to [radius, ...], the layout of phi_b, U_int and the
    branches h^pm ([radius, field component i, basisfunction a]).  Only the
    order of the indices changes."""
    return np.ascontiguousarray(np.moveaxis(y, -1, 0))
