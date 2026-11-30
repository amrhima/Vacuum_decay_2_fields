"""potential_vgeneral_phi_v2.py -- library of stage 0 and of every later stage:
the potential V of N scalar fields, its vacua and the primed field space frame
of a false vacuum.

V is any polynomial of total degree <= 4 in the fields phi_1, ..., phi_N,
    V(phi) = sum_m c_m phi_1^a_1 ... phi_N^a_N,   a_1 + ... + a_N <= 4,
with one coefficient c_m for each of its C(N+4, 4) monomials m (15 for N = 2,
35 for N = 3), given by name: field and power concatenated, power 1 omitted
('x2' = x^2, 'xy2' = x y^2, 'x2z' = x^2 z, 'c' the constant); a monomial not
given has c_m = 0.  The vacua are the local minima of V (find_all_minima),
labeled by their height in the inverted potential -V: TV the true vacuum
(the highest point of -V), M0, M1, ... the vacua below it, FV the false
vacuum (the lowest); vacua of equal height are ordered by their field
values.  The bounce and every object after it are computed in the primed
field space frame of the false vacuum phi_fv of the bounce
(PrimedPotential):
    phi = phi_fv + L phi',      H(phi_fv) = L diag(m_i^2) L^T,
    V'(phi') = V(phi_fv + L phi') - V(phi_fv),
    grad' V' = L^T grad V,      H' = L^T H L,
so the false vacuum is phi' = 0, V'(0) = 0 and H'(0) = diag(m_i^2): the
squared tree-level masses m_i^2 at the false vacuum, m_1^2 >= ... >= m_N^2.

The module opens no file: stage 0 hands in --fields and --couplings and stores
fields, params (the c_m in monomial_order), false_vac, true_vac and L (key
L_matrix) in the bounce file, from which load_background
(pipeline_helpers_vgeneral_phi_v2) rebuilds the primed frame for every stage.
"""
from __future__ import annotations
import itertools
import string
import numpy as np
from typing import Sequence, Tuple, List, Dict

MAX_DEGREE = 4          # total polynomial degree of the potential


# ---------------------------------------------------------------------------
# 1. The monomials of V and its coefficient vector params
# ---------------------------------------------------------------------------
def validate_fields(fields) -> Tuple[str, ...]:
    """The field names as a tuple, checked: distinct single lowercase letters
    other than 'c', the name of the constant monomial (single letters keep
    the monomial names such as 'xy2', 'x2z' unambiguous)."""
    fields = tuple(str(f).strip() for f in fields)
    if len(fields) < 1:
        raise RuntimeError('[ABORT] --fields needs at least one field.')
    for f in fields:
        if len(f) != 1 or f not in string.ascii_lowercase:
            raise RuntimeError(
                f'[ABORT] field name {f!r} invalid -- fields must be single '
                f'lowercase letters (monomial names concatenate them).')
        if f == 'c':
            raise RuntimeError("[ABORT] field name 'c' is reserved for the "
                               "constant monomial.")
    if len(set(fields)) != len(fields):
        raise RuntimeError(f'[ABORT] duplicate field names in {fields}.')
    return fields


def _exponent_tuples(n_fields: int) -> List[Tuple[int, ...]]:
    """All exponent tuples a = (a_1..a_N), a_1+..+a_N <= MAX_DEGREE, in a fixed
    canonical order (total degree, then descending-lex within each degree) --
    for two fields:
    c; x, y; x2, xy, y2; x3, x2y, xy2, y3; x4, x3y, x2y2, xy3, y4."""
    exponents = []
    for deg in range(MAX_DEGREE + 1):
        exponents_of_degree = [a for a in itertools.product(range(deg + 1), repeat=n_fields)
                               if sum(a) == deg]
        exponents_of_degree.sort(reverse=True)
        exponents.extend(exponents_of_degree)
    return exponents


def monomial_name(a: Tuple[int, ...], fields: Tuple[str, ...]) -> str:
    """'c' for the constant, else field+power concatenation (power 1
    omitted): (1,2) -> 'xy2', (2,0,1) -> 'x2z', (1,1,1) -> 'xyz'."""
    if sum(a) == 0:
        return 'c'
    return ''.join(f + ('' if e == 1 else str(e))
                   for f, e in zip(fields, a) if e > 0)


class _MonomialBasis:
    """The monomials of V for one fields tuple (their exponents and their
    names, in monomial_order) and four numpy functions that sympy makes from
    the formula of V: V_func, gradV_func, H_matrix_func and d3V_func give V, grad V,
    the Hessian H and the third derivatives d^3V for given field values and
    coefficients c_m (V_numeric, gradV_numeric, H_matrix_numeric and d3V_numeric
    evaluate them)."""

    def __init__(self, fields: Tuple[str, ...]):
        # sympy is loaded only here: a code that needs only the monomial
        # names (monomial_order) starts without it
        import sympy as sp
        self.fields = fields
        self.N = len(fields)
        self.exponents = _exponent_tuples(self.N)
        self.monomial_order: Tuple[str, ...] = tuple(
            monomial_name(a, fields) for a in self.exponents)
        # the fields phi_1..phi_N as sympy symbols (a tuple, also for N = 1)
        field_symbols = sp.symbols(fields, real=True)
        # one coefficient symbol per monomial, in monomial_order
        coeff_symbols = sp.symbols(tuple(f'c_{m}' for m in self.monomial_order),
                                   real=True)
        # V = sum_m c_m phi_1^a_1 ... phi_N^a_N: every monomial m, with its
        # exponents a = (a_1..a_N), times its coefficient c_m
        V_expr = sum(c * sp.Mul(*[s**e for s, e in zip(field_symbols, a)])
                     for c, a in zip(coeff_symbols, self.exponents))
        # grad V, the Hessian H and d^3V: sympy differentiates the formula of V
        grad_exprs = tuple(sp.diff(V_expr, s) for s in field_symbols)
        H_matrix_expr = sp.hessian(V_expr, field_symbols)              # NxN matrix
        d3V_exprs = [[[sp.diff(H_matrix_expr[i, j], s) for s in field_symbols]
                      for j in range(self.N)] for i in range(self.N)]   # d^3 V, N x N x N
        # sympy.lambdify turns each formula into a numpy function of the N
        # field values followed by the coefficients c_m: the four functions
        # that every numeric evaluation of this module calls
        args = field_symbols + coeff_symbols
        self.V_func = sp.lambdify(args, V_expr, 'numpy')
        self.gradV_func = sp.lambdify(args, grad_exprs, 'numpy')
        self.H_matrix_func = sp.lambdify(args, H_matrix_expr, 'numpy')
        self.d3V_func = sp.lambdify(args, d3V_exprs, 'numpy')


# the monomial basis of every fields tuple used so far, each built once
_MONOMIAL_BASES: Dict[Tuple[str, ...], _MonomialBasis] = {}


def monomial_basis(fields) -> _MonomialBasis:
    """The monomial basis of V for a fields tuple, built at the first call
    and kept for every later one."""
    fields = validate_fields(fields)
    if fields not in _MONOMIAL_BASES:
        _MONOMIAL_BASES[fields] = _MonomialBasis(fields)
    return _MONOMIAL_BASES[fields]


def _checked_params(params: Sequence[float],
                    basis: _MonomialBasis) -> Tuple[float, ...]:
    """params as a tuple, checked to hold one coefficient c_m per monomial of
    the basis."""
    p = tuple(params)
    if len(p) != len(basis.monomial_order):
        raise RuntimeError(
            f'[ABORT] potential params has {len(p)} entries, expected '
            f'{len(basis.monomial_order)} (the degree-<={MAX_DEGREE} monomial '
            f'coefficients of fields {basis.fields} in monomial_order).')
    return p


def monomial_order(fields) -> Tuple[str, ...]:
    """The monomial names of a fields tuple in their fixed order, the order of
    the coefficients in params; formed without sympy."""
    fields = validate_fields(fields)
    return tuple(monomial_name(a, fields)
                 for a in _exponent_tuples(len(fields)))


def is_decoupled(params, fields) -> bool:
    """True when V has no cross terms: every monomial of two or more
    different fields ('xy', 'xy2', 'x2z', ...) has coefficient 0.  Then
    V = sum_i V_i(phi_i), the Hessian is diagonal everywhere, and a bounce
    between two vacua that differ in one field only is a one-field bounce
    (the other fields stay at their vacuum values)."""
    basis = monomial_basis(fields)
    p = np.asarray(_checked_params(params, basis), float)
    cross_term = np.array([sum(e > 0 for e in a) >= 2 for a in basis.exponents])
    return bool(np.all(p[cross_term] == 0.0))


def couplings_to_params(couplings: Dict[str, float], fields) -> np.ndarray:
    """The coefficient vector params, in monomial_order(fields), from the
    couplings {monomial name: c_m}; a monomial not given has c_m = 0.  A name
    that is not a monomial of degree <= 4 of these fields ('x5', or 'z2' with
    the fields x, y) stops the run."""
    order = monomial_order(fields)
    bad = set(couplings) - set(order)
    if bad:
        raise RuntimeError(
            f'[ABORT] unknown potential monomial(s) {sorted(bad)} for fields '
            f'{monomial_basis(fields).fields} -- valid degree-<={MAX_DEGREE} names '
            f'are {list(order)}.')
    return np.array([float(couplings.get(m, 0.0)) for m in order], dtype=float)


def params_no_const(params, fields) -> np.ndarray:
    """params with the coefficient of the constant monomial c set to 0 (a new
    array).  The constant changes no vacuum and no bounce: grad V and H do
    not contain it, and every V that enters the computation is a difference
    V - V(phi_fv).  Without it the order of the vacua cannot depend on c, and
    a large c cannot swamp the differences of V in round-off."""
    basis = monomial_basis(fields)
    p = np.asarray(_checked_params(params, basis), float)
    p[basis.monomial_order.index('c')] = 0.0
    return p


# ---------------------------------------------------------------------------
# 2. V, grad V and the Hessian H at given points, and the third derivatives
#    d^3V at one point, in the original field space frame
# ---------------------------------------------------------------------------


def V_numeric(phi, params: Sequence[float], fields):
    """V(phi) at the point(s) phi of shape (..., N), for the coefficient vector
    params in the monomial order of `fields`.  The lambdified functions take
    the N field components phi_1..phi_N as separate arguments:
    np.moveaxis(phi, -1, 0) puts the field axis first and * unpacks it (one
    number per field for a single point, one array per field otherwise)."""
    basis = monomial_basis(fields)
    p = _checked_params(params, basis)
    phi = np.asarray(phi, dtype=float)
    return basis.V_func(*np.moveaxis(phi, -1, 0), *p)


def gradV_numeric(phi, params: Sequence[float], fields) -> np.ndarray:
    """dV/dphi_i at phi, shape (..., N): the N components stacked on the last
    axis."""
    basis = monomial_basis(fields)
    p = _checked_params(params, basis)
    phi = np.asarray(phi, dtype=float)
    return np.stack(basis.gradV_func(*np.moveaxis(phi, -1, 0), *p), axis=-1)


def H_matrix_numeric(phi, params: Sequence[float], fields) -> np.ndarray:
    """The Hessian d^2V/dphi_i dphi_j at every point of phi (..., N), shape
    (..., N, N); one point (N,) gives (N, N).  H_matrix_func is evaluated once on
    the whole array and returns the N x N entries with the point axes last
    (N, N, ...); they are moved to the front."""
    basis = monomial_basis(fields)
    p = _checked_params(params, basis)
    phi = np.asarray(phi, dtype=float)
    H_matrix = np.asarray(basis.H_matrix_func(*np.moveaxis(phi, -1, 0), *p),
                          dtype=float)                           # (N, N, ...)
    return np.moveaxis(H_matrix, (0, 1), (-2, -1))                      # (..., N, N)


def d3V_numeric(phi, params: Sequence[float], fields) -> np.ndarray:
    """The third derivatives d^3V/dphi_i dphi_j dphi_k at one point phi (N,),
    shape (N, N, N)."""
    basis = monomial_basis(fields)
    p = _checked_params(params, basis)
    return np.asarray(basis.d3V_func(*np.asarray(phi, dtype=float), *p),
                      dtype=float)


# ---------------------------------------------------------------------------
# 3. The vacua: the local minima of V, from root solves of grad V = 0 started
#    on a grid of seeds (original field space frame)
# ---------------------------------------------------------------------------

def gradient_root_bound(params: Sequence[float], fields) -> float:
    """rho, the half-width of the default search box [-rho, rho]^N of the
    vacua (a Cauchy root bound of grad V): every critical point of V
    (grad V = 0) has |phi_i| <= rho for all i.  For each field k, at a point
    where phi_k has the largest modulus t = max_i |phi_i|:
      d     the highest degree in dV/dphi_k (at least 1);
      A     |(d+1) c| of the pure power c phi_k^(d+1) of V: the term
            (d+1) c phi_k^d of dV/dphi_k has the size A t^d;
      B_j   the sum of |a_k c| over the other monomials c phi^a of V with
            a_k > 0 and a_1 + ... + a_N - 1 = j: their terms of degree j in
            dV/dphi_k have together at most the size B_j t^j;
    so |dV/dphi_k| >= q_k(t) = (A - B_d) t^d - B_(d-1) t^(d-1) - ... - B_0,
    which is positive beyond its positive root t_k (t_k = 0 when there is
    none).  rho = max_k t_k: outside the box, dV/dphi_k != 0 for the field k
    of the largest modulus, so no critical point lies there.
    Example, V = x^4 + x^3 - 2x^2 + y^2: q_x = 4t^3 - 3t^2 - 4t, t_x = 1.443;
    q_y = 2t, t_y = 0; rho = 1.443 (the vacuum x = -1.443, y = 0 lies on the
    edge of the box).
    GUARD SEED-BOX: no bound when A <= B_d for a field, as for V = x^2 y^2
    (no pure power, A = 0) or (x^2 + y^2)^2 (dV/dx = 4x^3 + 4x y^2,
    A = B_3 = 4); such a potential needs its box by hand, --seed-range
    LO,HI."""
    basis = monomial_basis(fields)
    p = np.asarray(_checked_params(params, basis), float)
    root_bound_radius = 0.0                  # rho = max_k t_k
    for k in range(basis.N):
        # d = the highest degree in dV/dphi_k, at least 1 (a field entering V
        # only as c phi_k then has A = 0 and meets the abort below)
        d = 1
        for a, c in zip(basis.exponents, p):
            if a[k] > 0 and c != 0.0:
                d = max(d, sum(a) - 1)
        A = 0.0
        B = [0.0] * (d + 1)                  # B[j] = B_j, j = 0..d
        for a, c in zip(basis.exponents, p):
            if a[k] > 0 and c != 0.0:
                # no monomial containing phi_k has total degree above d + 1
                # (the definition of d), so a_k = d + 1 leaves every other
                # exponent 0: this is the pure power phi_k^(d+1)
                if a[k] == d + 1:
                    A = abs(a[k] * c)
                else:
                    B[sum(a) - 1] += abs(a[k] * c)
        if A <= B[d]:
            raise RuntimeError(
                f'[ABORT SEED-BOX] no Cauchy root bound for field '
                f'{basis.fields[k]!r}: in dV/d{basis.fields[k]} the pure '
                f'degree-{d} term ({A:.6g}) does not exceed the other '
                f'degree-{d} terms ({B[d]:.6g}), so this simple bound gives no '
                f'default search box (e.g. for (x^2+y^2)^2-type quartics).  '
                f'Search this model over an explicit box instead '
                f'(--seed-range LO,HI).')
        # the coefficients of q_k, highest power first: A - B_d > 0, then
        # -B_(d-1) .. -B_0 <= 0.  One sign change, so by Descartes' rule of
        # signs q_k has exactly one positive root when some B_j (j < d) is
        # > 0, and none when all vanish (q_k = (A - B_d) t^d, t_k = 0).
        # numpy.roots returns its d complex roots; none lies farther from 0
        # than t_k, so t_k is the largest real part among them
        q_k = [A - B[d]] + [-B[j] for j in reversed(range(d))]
        t_k = float(np.max(np.roots(q_k).real))
        root_bound_radius = max(root_bound_radius, t_k)
    return root_bound_radius


def seed_grid(params: Sequence[float], fields,
              seed_range: Tuple[float, float] | None = None,
              ) -> List[Tuple[float, ...]]:
    """The seeds of the vacuum search, the start points of the root solves of
    grad V = 0: nodes_per_dim points per field over the box [LO, HI]^N, with
    (LO, HI) = seed_range (--seed-range) or, by default, [-rho, rho] of
    gradient_root_bound, a box that holds every critical point of V.
    nodes_per_dim = 7 for N <= 3, else round(2200^(1/N)) (a few thousand
    seeds: 7^4, 5^5, 4^6, 3^7), at least 3 (3^N seeds from N = 7 on)."""
    basis = monomial_basis(fields)
    if seed_range is None:
        root_bound_radius = gradient_root_bound(params, basis.fields)
        box_lo, box_hi = -root_bound_radius, root_bound_radius
    else:
        box_lo, box_hi = seed_range
        # a box that does not cover [-rho, rho]^N can miss vacua: a note says
        # so (a potential without this bound, GUARD SEED-BOX, gets no note)
        try:
            root_bound_radius = gradient_root_bound(params, basis.fields)
            if box_lo > -root_bound_radius or box_hi < root_bound_radius:
                print(f"  [vacua] NOTE: the box [{box_lo:g}, {box_hi:g}]^N of "
                      f"--seed-range does not cover "
                      f"[{-root_bound_radius:.4g}, {root_bound_radius:.4g}]^N, "
                      f"which holds every critical point of V: vacua outside "
                      f"it can be missed.")
        except RuntimeError:
            pass
    N = basis.N
    nodes_per_dim = 7 if N <= 3 else max(3, int(round(2200.0 ** (1.0 / N))))
    axes = [np.linspace(box_lo, box_hi, nodes_per_dim)] * N
    return [tuple(float(v) for v in pt) for pt in itertools.product(*axes)]


def find_critical_points(
    params: Sequence[float],
    fields,
    seed_range: Tuple[float, float] | None = None,
    tol: float = 1e-8,
) -> List[Tuple[float, ...]]:
    """The critical points of V (grad V = 0), each once.  A root solve
    (scipy.optimize.root: Powell's hybrid method, relative tolerance tol)
    starts from every seed of seed_grid, then from a second grid of as many
    seeds that follows the scale of each field (below).  Roots closer than
    merge_tol (max-norm) are one critical point.  Each critical point gets
    one final Newton step phi -> phi - H^-1 grad V, which brings grad V down
    to round-off: the false vacuum, the origin of the primed frame, must be
    a critical point to round-off, or U_int would not vanish outside the
    bubble wall."""
    # scipy's root finder is loaded here, by the one function that uses it
    from scipy.optimize import root
    basis = monomial_basis(fields)
    p = _checked_params(params, basis)
    seeds = seed_grid(p, basis.fields, seed_range)
    # phi_scale: the largest |phi_i| of the seed box, the field scale of the
    # acceptance test of a root (roots_from) and of merge_tol below (both
    # follow a rescaling of the fields)
    phi_scale = float(np.max(np.abs(seeds)))

    def grad_fun(phi):
        return gradV_numeric(phi, p, basis.fields)

    def roots_from(seed_points):
        """The roots of grad V = 0 reached from seed_points, each with grad V
        and H there; duplicates are kept (merge_tol below is measured from
        all roots)."""
        roots = []
        for seed in seed_points:
            sol = root(grad_fun, x0=np.array(seed, dtype=float), tol=tol)
            if not sol.success:
                continue
            # a solve can report success short of a root: it is kept only if
            # |grad V| <= tol phi_scale max|H|, the gradient of a field step
            # of the size the solver resolves
            H_matrix_root = H_matrix_numeric(sol.x, p, basis.fields)
            H_scale = float(np.max(np.abs(H_matrix_root)))
            if not np.isfinite(H_scale):
                continue
            gradV_root = sol.fun                 # grad V at the root sol.x
            if float(np.max(np.abs(gradV_root))) > tol * phi_scale * H_scale:
                continue
            roots.append((sol.x, gradV_root, H_matrix_root))
        return roots

    roots_raw = roots_from(seeds)
    if not roots_raw:
        return []

    # The second grid.  The first box is one interval for all fields, so a
    # field whose critical points lie close together gets few seeds between
    # them.  The second grid has as many nodes per field, field j from
    # lo_j - (hi_j - lo_j) to hi_j + (hi_j - lo_j), with lo_j, hi_j the
    # smallest and largest phi_j of the roots found: it follows the scale of
    # each field and reaches beyond the roots found (also beyond the first
    # box).
    first_roots = np.asarray([pt for pt, _gradV, _H_matrix in roots_raw], dtype=float)
    nodes_per_dim = int(round(len(seeds) ** (1.0 / basis.N)))
    axes = [np.linspace(lo - (hi - lo), hi + (hi - lo), nodes_per_dim)
            for lo, hi in zip(first_roots.min(axis=0), first_roots.max(axis=0))]
    roots_raw += roots_from(itertools.product(*axes))

    # merge_tol, the distance (max-norm) below which two roots count as one
    # critical point:
    #     merge_tol = max(1e-5 span, 10 tol phi_scale),
    # span = the widest spread of the roots in one field; 10 tol phi_scale is
    # the resolution of the root solves (it also merges the roots when
    # span = 0).  The roots of one critical point agree to round-off.
    cloud = np.asarray([pt for pt, _gradV, _H_matrix in roots_raw], dtype=float)
    span = float(np.max(cloud.max(axis=0) - cloud.min(axis=0)))
    merge_tol = max(1e-5 * span, 10.0 * tol * phi_scale)

    # every root: one Newton step, then kept unless it lies within merge_tol
    # of a critical point kept before it
    crit_points: List[Tuple[float, ...]] = []
    worst_merge = 0.0
    for pt, gradV_pt, H_matrix_pt in roots_raw:
        # the Newton step pt -> pt - H^-1 grad V is skipped where H is
        # singular or where the step exceeds merge_tol: it must not move the
        # root to another critical point
        try:
            step = np.linalg.solve(H_matrix_pt, gradV_pt)
            if np.all(np.isfinite(step)) and np.max(np.abs(step)) < merge_tol:
                pt = pt - step
        except np.linalg.LinAlgError:
            pass
        pt_full = tuple(float(v) for v in pt)
        near = [max(abs(a - b) for a, b in zip(pt_full, q)) for q in crit_points]
        if near and min(near) <= merge_tol:
            worst_merge = max(worst_merge, min(near))
            continue
        crit_points.append(pt_full)
    # the roots of one critical point agree to round-off: a merge over more
    # than a tenth of merge_tol may have taken two critical points as one
    if worst_merge > 0.1 * merge_tol:
        print(f"  [vacua] WARNING: two roots {worst_merge:.3g} apart were "
              f"taken as one critical point (merge_tol = {merge_tol:.3g} = "
              f"max(1e-5 span, 10 tol phi_scale), span {span:.3g}, phi_scale "
              f"{phi_scale:.3g}): if they are two, the list of the vacua is "
              f"incomplete.")
    return crit_points


# ---------------------------------------------------------------------------
#   The order of the vacua and their labels
# ---------------------------------------------------------------------------
# The place of a vacuum in the list gives its label, and --pair names a bounce
# by two labels, so the order must follow from the potential alone and never
# from round-off: the vacua are sorted by V ascending, vacua of equal V by
# their field values (original frame), and both comparisons ignore
# differences below a small tolerance.

def vacuum_degeneracy_tol(vacua: Sequence[dict]) -> float:
    """The tolerance below which the values of V at two vacua count as equal,
        100 eps max_vacua V_term_size,   V_term_size = sum_m |c_m m(phi)|,
    with eps = 2.2e-16 (float64) and V_term_size the size of the terms of V
    at a vacuum (find_all_minima).  The round-off of V is of order
    eps V_term_size: it is set by the size of the terms, not by |V|, because
    the terms can cancel.  Vacua whose V differ by at most this tolerance, a
    hundred times that scale, have the same height: they share one level of
    the order of the vacua, and no bounce connects them."""
    return 100.0 * np.finfo(float).eps * max(vacuum['V_term_size']
                                             for vacuum in vacua)


def _tolerance_levels(values: Sequence[float], tol: float) -> List[int]:
    """The rank of each value, with ties within tol: in ascending order the
    level goes up by one wherever a value exceeds the one before it by more
    than tol, so values that agree within tol share a level, and round-off
    alone cannot split them.  One integer per value, in input order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    levels = [0] * len(values)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        levels[cur] = levels[prev] + (1 if values[cur] - values[prev] > tol
                                      else 0)
    return levels


def _canonical_vacuum_order(minima: Sequence[dict]) -> List[dict]:
    """The vacua sorted by V ascending, vacua of equal V by phi_1, then phi_2,
    ...; each key is compared through _tolerance_levels, V with
    vacuum_degeneracy_tol, each field with 1e-9 times the widest spread of
    the vacua in one field (above the round-off eps |phi| of the positions
    while the vacua lie within about 10^6 spreads of the origin; far below
    merge_tol).  Returns a new list."""
    minima = list(minima)
    if len(minima) < 2:
        return minima
    V = [float(m["V"]) for m in minima]
    vacuum_points = [np.asarray(m["point"], float).ravel() for m in minima]
    V_levels = _tolerance_levels(V, vacuum_degeneracy_tol(minima))
    columns = [[float(p[j]) for p in vacuum_points] for j in range(len(vacuum_points[0]))]
    phi_span = max(max(col) - min(col) for col in columns)
    phi_levels = [_tolerance_levels(col, 1e-9 * phi_span) for col in columns]
    keys = [(V_levels[i], tuple(lev[i] for lev in phi_levels))
            for i in range(len(minima))]
    return [m for _key, m in sorted(zip(keys, minima), key=lambda t: t[0])]


def vacuum_label(i: int, n_vacua: int) -> str:
    """The label of the vacuum at place i of the list of the vacua, sorted by
    V ascending, that is by the height in the inverted potential -V
    descending:
      TV          the true vacuum (i = 0): the deepest minimum of V, the
                  highest point of -V
      M0, M1, ..  the vacua below it in -V (M0 the second highest point;
                  vacua of equal height in the order of their field values)
      FV          the false vacuum (i = n_vacua - 1): the highest minimum of
                  V, the lowest of the vacua in -V
    A bounce is named by the labels of its two vacua, <false>_<true>."""
    if i == 0:
        return 'TV'
    if i == n_vacua - 1:
        return 'FV'
    return f'M{i - 1}'


def find_all_minima(
    params: Sequence[float],
    fields,
    seed_range: Tuple[float, float] | None = None,
) -> List[dict]:
    """The vacua of V: the local minima (every eigenvalue of H positive) among
    the critical points of find_critical_points, in the order of
    _canonical_vacuum_order, each {'point': phi (N,), 'V': V(phi) - c,
    'V_term_size': sum_m |c_m m(phi)|, 'label': TV, M0, M1, ..., FV}; V is
    evaluated without its constant term c (params_no_const), and V_term_size,
    the size of its terms, sets the scale of the round-off of V
    (vacuum_degeneracy_tol).  The seeds cover the search box at finitely many
    points, so a vacuum whose basin of attraction holds no seed can be
    missed: the count of the critical points below warns of it."""
    basis = monomial_basis(fields)
    p = params_no_const(params, basis.fields)   # the irrelevant zero of energy removed
    for k, field in enumerate(basis.fields):
        # field k enters V when a monomial that contains it (a_k > 0) has a
        # non-zero coefficient
        if not any(a[k] > 0 and c != 0.0 for a, c in zip(basis.exponents, p)):
            raise RuntimeError(
                f"[ABORT] field {field!r} appears in no coupling: V does not "
                f"depend on it, so it has no mass and no point is a vacuum "
                f"(no search box can change that).  Give it its couplings in "
                f"--couplings (for example a mass term {field}2=...), or "
                f"remove it from --fields.")
    crits = find_critical_points(p, basis.fields, seed_range)
    minima = []
    # index_sum = sum over the critical points of
    # (-1)^(number of negative Hessian eigenvalues): the count below
    index_sum = 0
    for pt in crits:
        H_eigenvalues = np.linalg.eigvalsh(H_matrix_numeric(pt, p, basis.fields))
        index_sum += (-1) ** int(np.sum(H_eigenvalues < 0))
        # a local minimum: every eigenvalue of the N x N Hessian is positive
        if np.all(H_eigenvalues > 0):
            # V at |phi| with the coefficients |c_m| is sum_m |c_m m(phi)|
            minima.append({"point": np.array(pt, dtype=float),
                           "V": float(V_numeric(pt, p, basis.fields)),
                           "V_term_size": float(V_numeric(np.abs(pt), np.abs(p),
                                                          basis.fields))})
    minima = _canonical_vacuum_order(minima)
    for i, vacuum in enumerate(minima):
        vacuum['label'] = vacuum_label(i, len(minima))
    # The count of the critical points: when V rises in every direction of
    # field space and no critical point has a zero Hessian eigenvalue,
    #     sum over the critical points of
    #         (-1)^(number of negative Hessian eigenvalues) = +1
    # (one field: minima - maxima = 1; two fields: minima - saddles + maxima
    # = 1).  Another sum means that the search missed a critical point; the
    # sum +1 does not prove the list complete (a missed minimum and a missed
    # saddle cancel).
    if crits and index_sum != 1:
        print(f"  [vacua] WARNING: the {len(crits)} critical points found give "
              f"sum (-1)^(number of negative Hessian eigenvalues) = "
              f"{index_sum:+d}, not +1: if V rises in every field direction "
              f"and has no zero Hessian eigenvalue at its critical points, "
              f"the search missed a critical point, possibly a vacuum.  "
              f"Search again over another box (--seed-range LO,HI).")
    return minima


# ---------------------------------------------------------------------------
# 4. The primed field space frame of a false vacuum: V', grad' V', H', the
#    squared masses m_i^2, the rotationmatrix L and the third derivatives
#    gbar_ijk
# ---------------------------------------------------------------------------

class PrimedPotential:
    """The potential in the primed field space frame of the false vacuum
    phi_fv of a bounce:
        phi = phi_fv + L phi',             H(phi_fv) = L diag(m2) L^T,
        V'(phi') = V(phi_fv + L phi') - V(phi_fv),
        grad' V'(phi') = L^T grad V,       H'(phi') = L^T H L,
    so phi' = 0 is the false vacuum, V'(0) = 0 and H'(0) = diag(m2).  m2
    holds the squared tree-level masses m_i^2 at the false vacuum, the
    eigenvalues of H(phi_fv), in descending order (field component 1 the
    heaviest), and column i of the rotationmatrix L is the eigenvector of
    m_i^2 (numpy.linalg.eigh).  The sign of a column is arbitrary, and for
    equal masses so is the basis of their eigenspace: the bounce file keeps
    the L of its bounce (L_matrix), and the dangerous mode eigenvalues
    and lnD_ren are the same for every choice.
    gbar_ijk = d^3V'/dphi'_i dphi'_j dphi'_k at phi' = 0, the third
    derivatives, not the coupling constants g'_ijk of the cubic monomials of
    V' (g'_111 phi'_1^3 + g'_112 phi'_1^2 phi'_2 + ...): V' contains
    sum_ijk gbar_ijk phi'_i phi'_j phi'_k / 6, so gbar_111 = 6 g'_111,
    gbar_112 = 2 g'_112 and gbar_123 = g'_123.
    Every method takes one point (N,) or an array of points (..., N)."""

    def __init__(self, params, false_vac, fields):
        self.fields    = monomial_basis(fields).fields
        self.N         = len(self.fields)
        self.false_vac = np.asarray(false_vac, dtype=float)
        if self.false_vac.shape != (self.N,):
            raise RuntimeError(
                f'[ABORT] false_vac has shape {self.false_vac.shape}, '
                f'expected ({self.N},) for fields {self.fields}.')

        # without the constant c: every V of this class is a difference
        # V - V(phi_fv), and grad V and H do not contain c
        self.params_no_const = params_no_const(params, self.fields)

        self.V_false = float(V_numeric(self.false_vac, self.params_no_const,
                                       self.fields))
        H_matrix_fv_orig = H_matrix_numeric(self.false_vac, self.params_no_const, self.fields)

        # numpy.linalg.eigh: H_matrix_fv_orig = L diag(m2) L^T with m2 ascending;
        # m2 and the columns of L are reversed, so m2 descends (field
        # component 1 the heaviest), and H'(0) = L^T H_matrix_fv_orig L = diag(m2)
        m2, L_matrix = np.linalg.eigh(H_matrix_fv_orig)
        m2, L_matrix = m2[::-1], L_matrix[:, ::-1]
        self.m2 = m2               # the squared masses m_i^2 at the false vacuum
        self.L_matrix = L_matrix                 # the rotationmatrix; L^-1 = L^T
        # gbar_ijk = sum_abc [d^3 V(phi_fv)]_abc L_ai L_bj L_ck (L^T on every
        # index); far from the wall U_int is linear in the bounce,
        # [U_int(r)]_ij -> sum_k gbar_ijk phi^b_k(r)
        self.gbar_ijk = np.einsum('abc,ai,bj,ck->ijk',
                                  d3V_numeric(self.false_vac, self.params_no_const,
                                              self.fields), L_matrix, L_matrix, L_matrix)

        print("\n[PrimedPotential]")
        print("  fields                                 =", self.fields)
        print("  false_vac (original field space frame) =", self.false_vac)
        print("  V(false_vac) - c                       =", self.V_false)
        print("  rotationmatrix L (columns = eigenvectors of H(phi_fv)) =")
        print(self.L_matrix)
        print("  m2 (squared masses at the false vacuum, heaviest first) =", self.m2)

    # ---------- the affine map phi <-> phi' ----------
    def to_original(self, phi_prime):
        """phi = phi_fv + L phi'; with the point axis first, L phi' is the
        product phi' @ L^T."""
        return self.false_vac + np.asarray(phi_prime, dtype=float) @ self.L_matrix.T

    def to_prime(self, phi):
        """phi' = L^T (phi - phi_fv); with the point axis first, the product
        (phi - phi_fv) @ L."""
        return (np.asarray(phi, dtype=float) - self.false_vac) @ self.L_matrix

    # ---------- V', grad' V' and H' in the primed field space frame ----------
    def V(self, phi_prime):
        """V'(phi') = V(phi_fv + L phi') - V(phi_fv): the potential measured
        from the false vacuum, V'(0) = 0."""
        return V_numeric(self.to_original(phi_prime), self.params_no_const,
                         self.fields) - self.V_false

    def dV(self, phi_prime):
        """grad' V'(phi') = L^T grad V(phi_fv + L phi'); with the point axis
        first, the product (grad V) @ L."""
        return gradV_numeric(self.to_original(phi_prime), self.params_no_const,
                             self.fields) @ self.L_matrix

    def H_matrix(self, phi_prime):
        """H'(phi') = L^T H(phi_fv + L phi') L at one primed point (N,) or a
        whole array of them (..., N) (numpy's @ acts on the last two axes and
        broadcasts over the point axes).  L is fixed at the false vacuum, so
        H'(0) = diag(m2) but along the bounce H' is in general not diagonal:
        its off-diagonal entries (those of U_int) couple the field
        components."""
        return self.L_matrix.T @ H_matrix_numeric(self.to_original(phi_prime),
                                                  self.params_no_const,
                                                  self.fields) @ self.L_matrix
