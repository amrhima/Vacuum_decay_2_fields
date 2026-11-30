"""plot_common_vgeneral_phi_v2.py -- the library of every plot code of the
pipeline (no stage of its own: a plot code draws the stored files of a run,
e.g. started by run_diagnostic_plots_vgeneral_phi_v2.sh).  It reads stored
arrays and never solves:

    load_band_tables   the partial traces of the band of a run as tables
                       over (n, s2): G_partial_trace_n_geq3 = Gbar^(k>=3)_n(s2)
                       and G_partial_trace_n_minus_fv = Gbar_n(s2) - Gbar^v_n(s2)
                       of the waves n = 2..n_max, and on the same s2 nodes
                       the partial traces Gbar_n - Gbar^v_n of the dangerous
                       waves n = 0, 1
    load_run           every stage npz of a run

and it holds the rules every figure follows: the sizes and the grid (the
rcParams below), the figure name (bounce_label), the command line and the
run lookup (make_cli, resolve_run), the figure folder (figure_folder), the
legend outside the axes (legend_outside), numbers in labels (tex_number)
and the writer (save).  A missing or inconsistent file stops the plot code
with [ABORT].
"""
import hashlib
import os
import sys

import numpy as np
import matplotlib
import matplotlib.patheffects as patheffects

# one grid for every figure (2-D and 3-D axes, major and minor lines alike):
# opaque light gray, 1.3 pt -- thinner or transparent lines wash out unevenly
# when a PDF viewer shrinks the picture, so some lines would vanish
matplotlib.rcParams.update({'grid.color': '0.72', 'grid.linewidth': 1.3,
                            'grid.alpha': 1.0, 'grid.linestyle': '-'})
# one set of sizes for every figure.  Every picture is meant to be printed
# at the same scale, \includegraphics[scale=0.69] (so a picture must stay
# <= 8 in wide), and these sizes then print alike in every figure: tick labels
# 7.6 pt, legends 8.3 pt, axis labels and every title 9 pt (titles thicker:
# thick_titles, called by save), lines 1.0 pt, data points 2.8 pt
matplotlib.rcParams.update({'font.size': 11, 'axes.labelsize': 13,
                            'xtick.labelsize': 11, 'ytick.labelsize': 11,
                            'legend.fontsize': 12, 'legend.title_fontsize': 12,
                            'axes.titlesize': 13, 'figure.titlesize': 13,
                            'lines.linewidth': 1.5})
#: every line of a figure (solid, dashed, dash-dotted) and every data point
#: (marker size, drawn without an edge: mew=0); a dotted line is drawn
#: thicker, its dots would otherwise read lighter than the other lines
LINE_WIDTH, POINT_SIZE, DOTTED_LINE_WIDTH = 1.5, 4.0, 2.2

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.normpath(os.path.join(_HERE, '..', 'computation'))
if _COMP not in sys.path:
    sys.path.insert(0, _COMP)

from pipeline_helpers_vgeneral_phi_v2 import (bounce_fingerprint,
                                           bounce_name, load_stage_npz,
                                           read_band_tables, stage_paths,
                                           tag_of_bounce_npz)
from potential_vgeneral_phi_v2 import monomial_order

#: the pipeline's pictures/ folder: figure_folder puts every figure below it,
#: unless --out-dir names another folder
PICTURES = os.path.join(os.path.dirname(_HERE), 'pictures')


def bounce_label(args):
    """The bounce name <false vacuum>_<true vacuum> of the run (e.g. M1_TV),
    from the key pair_name of its bounce npz args.bounce_npz
    (pipeline_helpers.bounce_name).  A figure file is named after its plot
    code and this bounce name (and the wave n and s2 of the figure, where it
    has them), never after the run tag or a date."""
    if not (args.bounce_npz and os.path.isfile(args.bounce_npz)):
        raise SystemExit(f'[ABORT] bounce npz {args.bounce_npz} not found -- '
                         f'the figure name needs its pair_name.')
    with np.load(args.bounce_npz) as bounce_npz_data:
        return bounce_name(bounce_npz_data)


# --------------------------------------------------------------------------- #
#  The partial traces of the band of a run, as tables over (n, s2)            #
# --------------------------------------------------------------------------- #
def load_band_tables(data_dir, tag, bounce_npz, n_max, s2_max):
    """The stored partial traces of the band, the waves n = 2..n_max at the s2
    nodes up to s2_max, as tables [wave n, s2 node]:
        G_partial_trace_n_geq3      Gbar^(k>=3)_n(s2), the partial trace that
                                    I_n(s2_max) integrates,
        G_partial_trace_n_minus_fv  Gbar_n(s2) - Gbar^v_n(s2), the partial
                                    trace of the bounce minus that of the false
                                    vacuum (all Born orders in U_int),
    and, on the same s2 nodes, G_partial_trace_n0_minus_fv and
    G_partial_trace_n1_minus_fv, the partial traces Gbar_n - Gbar^v_n of the
    dangerous waves n = 0, 1 (stored in the base slice of every s2; NaN at a
    node exactly on a pole, det C = 0).
    Only the slice files that pipeline_helpers.read_band_tables accepts are
    read (this bounce, this potential, this engine build, exactly the slice
    list of band_manifest_<tag>.json); a wave stored in two files must have
    the same partial traces in both (1e-10 relative), as there.
    Returns dict(s2, G_partial_trace_n_geq3, G_partial_trace_n_minus_fv,
    G_partial_trace_n0_minus_fv, G_partial_trace_n1_minus_fv)."""
    manifest = os.path.join(data_dir, f'band_manifest_{tag}.json')
    if not os.path.isfile(manifest):
        raise RuntimeError(f'[ABORT] {os.path.basename(manifest)} not found '
                           f'-- the band stage writes it; only the slices it '
                           f'lists are read.')
    # the couplings and fields of the run: read_band_tables checks the
    # potential stamp of every slice against them
    with np.load(bounce_npz) as bounce_npz_data:
        params = np.asarray(bounce_npz_data['params'], float)
        fields = tuple(str(f) for f in np.asarray(bounce_npz_data['fields']).ravel())
    s2_values, _, files = read_band_tables(
        data_dir, tag, expect_bounce_fingerprint=bounce_fingerprint(bounce_npz),
        manifest_path=manifest, s2_cap=s2_max, params=params, fields=fields)
    # the two partial traces the figures draw
    keys = ('G_partial_trace_n_geq3', 'G_partial_trace_n_minus_fv')
    partial_traces = {key: {} for key in keys}   # partial_traces[key][(n, s2)]
    partial_traces_n0_n1 = {}                    # [s2] = (n = 0, n = 1)
    for f in files:
        with np.load(f) as slice_npz:
            s2 = float(slice_npz['s2'])
            if 'G_partial_trace_n0_minus_fv' in slice_npz.files:          # a base slice
                partial_traces_n0_n1[s2] = (
                    float(slice_npz['G_partial_trace_n0_minus_fv']),
                    float(slice_npz['G_partial_trace_n1_minus_fv']))
            for key in keys:
                for n, value in zip(np.asarray(slice_npz['n_values'], int),
                                    np.asarray(slice_npz[key], float)):
                    n, value = int(n), float(value)
                    known = partial_traces[key].get((n, s2))
                    if (known is not None
                            and abs(value - known) > 1e-10 * max(abs(value), 1e-30)):
                        raise RuntimeError(
                            f'[ABORT] wave n={n} at s2={s2:g} is stored twice, '
                            f'in {os.path.basename(f)} and in another slice '
                            f'file of this s2, with different {key} '
                            f'({known!r}, {value!r}) -- delete the slice files '
                            f'of this s2.')
                    partial_traces[key][(n, s2)] = value
    band_n = range(2, int(n_max) + 1)
    missing = [(n, s2) for n in band_n for s2 in s2_values
               if (n, s2) not in partial_traces['G_partial_trace_n_geq3']]
    if missing:
        raise RuntimeError(f'[ABORT] {len(missing)} (n, s2) points of the band '
                           f'n = 2..{int(n_max)} are not stored (first: '
                           f'n = {missing[0][0]}, s2 = {missing[0][1]:g}) -- a '
                           f'missing wave would bias every n-sum.')
    tables = {key: np.array([[partial_traces[key][(n, s2)] for s2 in s2_values]
                             for n in band_n]) for key in keys}
    G_partial_trace_n0_n1_minus_fv = np.array([partial_traces_n0_n1[s2]
                                               for s2 in s2_values])
    print(f'[plot_common] band tables: {len(files)} slice files, '
          f'{len(s2_values)} s2 nodes [{s2_values[0]:g}, {s2_values[-1]:g}], '
          f'waves n = 2..{int(n_max)}')
    return dict(s2=np.asarray(s2_values, float), **tables,
                G_partial_trace_n0_minus_fv=G_partial_trace_n0_n1_minus_fv[:, 0],
                G_partial_trace_n1_minus_fv=G_partial_trace_n0_n1_minus_fv[:, 1])


# --------------------------------------------------------------------------- #
#  Whole-run loader                                                            #
# --------------------------------------------------------------------------- #
def load_run(data_dir, tag, bounce_npz, need=('lnD_ren',)):
    """Every stage npz of the run that exists in data_dir, by its stage name
    (the keys of pipeline_helpers.stage_paths: eig_n0, eig_n1, sector_n0,
    sector_n1, band_integrals, ..., lnD_ren), each read through
    load_stage_npz, so each must carry the fingerprint of this bounce; and
    'bounce', the arrays of the bounce npz itself.  A stage named in `need`
    whose file is missing aborts.  U_int and the masses are not built here: a
    figure that needs them calls load_background."""
    if not (bounce_npz and os.path.isfile(bounce_npz)):
        raise RuntimeError(f'[ABORT] bounce npz not found: {bounce_npz!r} '
                           f'(--bounce-npz or $VGENERAL_PHI_BOUNCE_NPZ).')
    paths = stage_paths(data_dir, tag)
    for stage in need:
        if not os.path.isfile(paths[stage]):
            raise RuntimeError(f'[ABORT] required stage output missing: '
                               f'{paths[stage]}')
    run = {}
    for stage, path in paths.items():
        if stage != 'bounce' and os.path.isfile(path):
            run[stage] = load_stage_npz(path, bounce_npz, 'the stage that writes '
                                        + os.path.basename(path))
    # the bounce npz given to the plot code (it need not lie in data_dir)
    run['bounce'] = np.load(bounce_npz)
    return run


def tex_number(x):
    """x for a mathtext label, 6 significant digits, with a power of ten
    written out (3.06177 \\times 10^{-12}) instead of the e-notation of %g."""
    text = f'{x:.6g}'
    if 'e' not in text:
        return text
    mantissa, exponent = text.split('e')
    return rf'{mantissa} \times 10^{{{int(exponent)}}}'


# --------------------------------------------------------------------------- #
#  The rules every figure follows: legend, command line, folder, writer        #
# --------------------------------------------------------------------------- #
def legend_outside(ax, where='right', ncol=1, below=-0.17):
    """The legend of ax, placed outside the axes so that it never covers a
    curve:
        where='right'  right of the axes, aligned with their top edge (one
                       panel, or panels stacked in one column);
        where='below'  centered below the axes, its top edge `below` (in axes
                       fractions) under them (panels side by side; a short
                       panel needs more to clear its x label).
    save() writes the figure with bbox_inches='tight', which enlarges the
    picture until the legend fits.  Returns the legend."""
    if where == 'right':
        loc, anchor = 'upper left', (1.02, 1.0)
    else:
        loc, anchor = 'upper center', (0.5, below)
    return ax.legend(loc=loc, bbox_to_anchor=anchor, borderaxespad=0.0,
                     ncol=ncol)


def make_cli(description, group='computation'):
    """The command line of a plot code without flags of its own: --data-dir,
    --tag and --bounce-npz select the run, --out-dir the folder of the
    figure; what is left empty, resolve_run fills in (the newest run in
    --data-dir, its bounce npz, its figure_folder; group names the figure
    folder).  Returns the args."""
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--data-dir',
                    default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                    help='data directory holding the stage npz '
                         '(default $VGENERAL_PHI_DATA, else .)')
    ap.add_argument('--tag', default=None,
                    help='run tag in the name of every stage file (default: '
                         'from the name bounce_data_<tag>.npz of --bounce-npz, '
                         'else the tag of the newest lnD_ren_*.npz, else '
                         'bounce_data_*.npz, in --data-dir or one folder '
                         'below it)')
    ap.add_argument('--bounce-npz',
                    default=os.environ.get('VGENERAL_PHI_BOUNCE_NPZ'),
                    help='bounce npz of the run (default '
                         '$VGENERAL_PHI_BOUNCE_NPZ, else auto-discovered as '
                         'bounce_data_<tag>.npz in --data-dir)')
    ap.add_argument('--out-dir', default=None,
                    help='figure folder (default: pictures/pictures_<potential>'
                         '_<bounce>/<group>/ inside the pipeline)')
    args = ap.parse_args()
    resolve_run(args, group)      # bare invocation: auto-discover tag + bounce npz
    return args


def resolve_run(args, group='computation'):
    """Complete the run selection of a plot code in args, so that a plot code
    started without flags draws the newest run:
        --tag         from --bounce-npz when only that is given (its name is
                      bounce_data_<tag>.npz), else the tag of the newest
                      lnD_ren_*.npz, else bounce_data_*.npz, in --data-dir or
                      one folder below it (which then becomes the data dir);
        --bounce-npz  bounce_data_<tag>.npz in the data dir, else its only
                      bounce_data_*.npz;
        --out-dir     figure_folder(group, the bounce npz); group is
                      'computation' for the plot codes of this folder and
                      'bounce_gallery' for the bounce gallery.
    A tag or bounce npz filled in here is printed."""
    import glob
    data_dir = args.data_dir
    if args.tag is None and args.bounce_npz:
        # an explicit bounce names its run: the tag of bounce_data_<tag>.npz
        # (the most recent run of the folder could be another one)
        args.tag = tag_of_bounce_npz(args.bounce_npz)
        print(f'[plots] tag:   {args.tag}  (from --bounce-npz)')
    if args.tag is None:
        # only files of this pipeline: the driver accepts only tags that
        # contain 'vgeneral_phi_v2'; the data dir, then one folder below it
        for kind in ('lnD_ren', 'bounce_data'):
            cands = [c for pat in (os.path.join(data_dir, f'{kind}_*.npz'),
                                   os.path.join(data_dir, '*', f'{kind}_*.npz'))
                     for c in glob.glob(pat)
                     if 'vgeneral_phi_v2' in os.path.basename(c)]
            if cands:
                break
        if not cands:
            raise SystemExit(
                f'[ABORT] no vgeneral_phi_v2 run found in {data_dir} or its '
                f'subdirectories -- run the pipeline first, or pass '
                f'--data-dir <run dir>.')
        # the newest of them (file time)
        newest = max(cands, key=os.path.getmtime)
        args.data_dir = data_dir = os.path.dirname(newest)
        args.tag = os.path.basename(newest)[len(kind) + 1:-4]
        note = '' if len(cands) == 1 else f'  (most recent of {len(cands)})'
        print(f'[plots] using: {newest}{note}')
        print(f'[plots] tag:   {args.tag}')
    if not args.bounce_npz:
        path = os.path.join(data_dir, f'bounce_data_{args.tag}.npz')
        if not os.path.isfile(path):
            cands = sorted(c for c in
                           glob.glob(os.path.join(data_dir,
                                                  'bounce_data_*.npz'))
                           if 'vgeneral_phi_v2' in os.path.basename(c))
            if len(cands) == 1:
                path = cands[0]
            elif cands:
                listing = '\n'.join('    ' + os.path.basename(c)
                                    for c in cands)
                raise SystemExit(
                    f'[ABORT] ambiguous bounce npz (bounce_data_{args.tag}'
                    f'.npz not found, {len(cands)} candidates in {data_dir}) '
                    f'-- pass --bounce-npz.  Candidates:\n{listing}')
            else:
                raise SystemExit(
                    f'[ABORT] no bounce_data_*.npz in {data_dir} (looked for '
                    f'bounce_data_{args.tag}.npz) -- pass --bounce-npz.')
        args.bounce_npz = path
        print(f'[plots] using: {args.bounce_npz}')
    args.out_dir = args.out_dir or figure_folder(group, args.bounce_npz)
    return args


def figure_folder(group, bounce_npz):
    """The folder of the figures of one run,
        pictures/pictures_<potential>_<bounce>/<group>/    (pictures/ = PICTURES);
    pictures/pictures_<potential>_<bounce>/ is created if missing, and the
    note potential_and_bounce.txt in it (the fields, the bounce, every
    non-zero coupling) is rewritten.  <group> is the plot code's folder
    without 'plot_' (computation, add_on_greensfct, computation_aside,
    test_greensequation), or bounce_gallery.  <bounce> is the bounce name
    (e.g. M1_TV).  <potential> is the fields and every non-zero coupling in
    front of its monomial, c the constant term, to 6 significant digits
    (x-y_1.2c_-2x2_... for V = 1.2 - 2 x^2 + ...); a label longer than 60
    characters becomes <N>fields_<n>couplings_<the first 8 hex digits of the
    sha256 of the couplings>.  Two potentials with the same label, and two
    runs of one potential and bounce, share the folder: a re-plot overwrites
    the figures of the same name (--out-dir keeps them apart)."""
    with np.load(bounce_npz) as bounce_npz_data:
        fields = tuple(str(f) for f in np.asarray(bounce_npz_data['fields']).ravel())
        params = np.asarray(bounce_npz_data['params'], float)
        bounce_pair_name = bounce_name(bounce_npz_data)
    # the non-zero couplings (name, value) in the pipeline's monomial order
    couplings = [(name, value) for name, value in zip(monomial_order(fields), params)
                 if value != 0.0]
    potential = '-'.join(fields) + '_' + '_'.join(f'{value:g}{name}'
                                                  for name, value in couplings)
    if len(potential) > 60:
        digest = hashlib.sha256(params.tobytes()).hexdigest()[:8]
        potential = f'{len(fields)}fields_{len(couplings)}couplings_{digest}'
    run_folder = os.path.join(PICTURES, f'pictures_{potential}_{bounce_pair_name}')
    os.makedirs(run_folder, exist_ok=True)
    with open(os.path.join(run_folder, 'potential_and_bounce.txt'), 'w') as note:
        note.write('\n'.join(['fields:  ' + ', '.join(fields),
                              'bounce:  ' + bounce_pair_name,
                              'potential (non-zero couplings):']
                             + [f'    {name} = {value:g}' for name, value in couplings])
                   + '\n')
    return os.path.join(run_folder, group)


def thick_titles(fig):
    """Write every title of the figure (the figure title and each panel's
    title) thicker: a thin outline in the title's own color, which thickens
    the words and the formulas alike (a bold font would leave every formula
    of a title thin)."""
    for title in [ax.title for ax in fig.axes] + [getattr(fig, '_suptitle', None)]:
        if title is not None and title.get_text():
            title.set_path_effects([patheffects.withStroke(
                linewidth=0.6, foreground=title.get_color())])


def save(fig, out_dir, name, dpi=150):
    """Write the figure as out_dir/name (the folder is created if missing),
    every title first written thicker (thick_titles), with
    bbox_inches='tight', which enlarges the picture to hold a legend that
    legend_outside placed outside the axes.  Prints and returns the path."""
    thick_titles(fig)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    print(f'[OK] wrote {path}')
    return path
