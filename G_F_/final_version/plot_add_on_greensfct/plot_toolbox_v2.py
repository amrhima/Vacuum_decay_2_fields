"""plot_toolbox_v2.py -- the shared toolbox of the add-on figures.

It holds the command line of the plot codes (add_plot_cli, resolve_tag), the
reader of the npz that the matching add_on_greensfct code wrote (load_npz),
the writer of a figure into the run's folder
pictures/pictures_<potential>_<bounce>/add_on_greensfct/ inside the pipeline
(savefig), the N x N grid of 3-D surfaces of the radial Green's function
(surface_grid) and the cut of the small-r edge of the radial grid
(trim_edge)."""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator

# make the modules of computation/ and plot_computation/ importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.join(os.path.dirname(_HERE), 'computation')
_PLOTS = os.path.join(os.path.dirname(_HERE), 'plot_computation')
for _p in (_COMP, _PLOTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# the plot codes take all their helpers from this toolbox, also s2_filetag
# (the s^2 tag of a file name) and bounce_label (the bounce name of a figure)
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag, tag_of_bounce_npz
from plot_common_vgeneral_phi_v2 import bounce_label, figure_folder, save


def add_plot_cli(parser, need_n=False):
    parser.add_argument('--s2', type=float, required=True,
                        help='the s^2 of the npz to plot (same as the '
                             'compute code)')
    if need_n:
        parser.add_argument('--n', type=int, required=True,
                            help='the wave n of the npz to plot')
    parser.add_argument('--data-dir',
                        default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                        help='where the compute code wrote its npz (default '
                             '$VGENERAL_PHI_DATA, else the current folder)')
    parser.add_argument('--tag', default=None,
                        help='run tag in the npz filenames (default: derived '
                             'from the unique bounce_data_<tag>.npz in '
                             '--data-dir)')
    parser.add_argument('--out-dir', default=None,
                        help='figure folder (default: pictures/pictures_'
                             '<potential>_<bounce>/add_on_greensfct/ inside '
                             'the pipeline)')
    return parser


def resolve_tag(args):
    """Fill a missing --tag from the one bounce_data_<tag>.npz in --data-dir
    (none or several: abort with the candidates), then set args.bounce_npz
    to bounce_data_<tag>.npz in --data-dir, the bounce file that names every
    figure (bounce_label) and its folder (savefig)."""
    if args.tag is None:
        hits = sorted(glob.glob(os.path.join(args.data_dir, 'bounce_data_*.npz')))
        tags = [tag_of_bounce_npz(h) for h in hits]
        if len(tags) != 1:
            raise SystemExit('[ABORT] --tag not given and it cannot be derived '
                             f'uniquely from {args.data_dir!r} (candidates: {tags}) '
                             '-- pass --tag.')
        args.tag = tags[0]
        print(f'[TAG] auto-discovered run tag: {args.tag}')
    args.bounce_npz = os.path.join(args.data_dir, f'bounce_data_{args.tag}.npz')
    return args


def load_npz(data_dir, npz_name):
    """Open the npz file npz_name that the matching add_on_greensfct code wrote
    into data_dir.  A missing file aborts with the s^2 tags of the files of this
    code that are there (s2_filetag: s^2 = 0.5 -> 0p500000)."""
    path = os.path.join(data_dir, npz_name)
    if not os.path.isfile(path):
        prefix = npz_name.rsplit('_s2', 1)[0]       # the name without its s^2 tag
        stored = sorted(os.path.basename(p)[len(prefix) + 3:-4] for p in
                        glob.glob(os.path.join(data_dir, f'{prefix}_s2*.npz')))
        raise SystemExit(f'[ABORT] {path} not found.  Run the matching '
                         f'add_on_greensfct code with this --s2 (and --n) '
                         f'first; s^2 tags stored: {", ".join(stored) or "none"}.')
    print(f'[READ] {path}')
    return np.load(path)


def savefig(fig, args, name):
    """Write the figure as `name` at 160 dpi into --out-dir, by default the
    run's folder pictures/pictures_<potential>_<bounce>/add_on_greensfct/
    (figure_folder of the bounce file), and close it."""
    out_dir = args.out_dir or figure_folder('add_on_greensfct', args.bounce_npz)
    save(fig, out_dir, name, dpi=160)
    plt.close(fig)


def surface_grid(r, rp, G_n_matrix, suptitle, limit, title_fmt):
    """The N x N grid of 3-D surfaces of the radial Green's function G_n with
    the axes [r, r', i, j]: panel (i, j) draws [G_n(r, r')]_ij over the plane
    (r, r'), every grid point.  All panels share one scale: height and color
    run up to `limit`, from 0 when no entry of G_n is negative, else from
    -limit; an entry beyond the scale is cut flat.  One color bar right of the
    grid reads off the heights (RdBu_r, white = 0).  title_fmt is the panel
    title; {ij} in it becomes the indices of the panel, counted from 1.
    Returns the figure."""
    N = G_n_matrix.shape[-1]
    lower = -limit if np.nanmin(G_n_matrix) < 0 else 0.0
    cmap = plt.get_cmap('RdBu_r')
    norm = mcolors.Normalize(-limit, limit)
    X, Y = np.meshgrid(r, rp, indexing='ij')                  # X=r, Y=r'
    # the layout in fractions of the figure, the same for every N (one
    # rectangle per panel, the color bar right of the grid); <= 8 in wide
    # at N = 2
    fig = plt.figure(figsize=(3.725 * N, 3.525 * N))
    for i in range(N):
        for j in range(N):
            ax = fig.add_axes([j * 0.92 / N, (N - 1 - i) / N,
                               0.94 / N, 0.88 / N], projection='3d')
            # height and color: the entry [G_n]_ij, clipped to the shared scale
            z = np.clip(G_n_matrix[:, :, i, j], lower, limit)
            ax.plot_surface(X, Y, z, facecolors=cmap(norm(z)), rstride=1,
                            cstride=1, linewidth=0, antialiased=False,
                            shade=False)
            ax.set_zlim(lower, limit)
            ax.set_zticks([])
            ax.set_xlabel(r'$r$')
            ax.set_ylabel(r"$r'$")
            ax.set_title(title_fmt.replace('{ij}', f'{i + 1}{j + 1}'),
                         y=0.97)
            ax.set_box_aspect(None, zoom=1.1)
            # no background: a neighbor never hides this panel's labels
            ax.patch.set_visible(False)
    top = 1.0 - 1.0 / N + 0.88 / N             # top edge of the panel grid
    cax = fig.add_axes([0.945, top / 2 - 0.36 / N, 0.022, 0.72 / N])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
    bar.ax.set_ylim(lower, limit)              # the range the panels use
    bar.locator = MaxNLocator(nbins=4)
    bar.update_ticks()
    # the figure title 0.19 in above the panel grid (any N); anchored at its
    # bottom, so a title of several lines grows upwards
    fig.suptitle(suptitle, y=top + 0.054 / N, va='bottom')
    # the saved picture is cut to its tight bounding box, which ignores the
    # labels of 3-D axes: an invisible mark below the figure's bottom edge
    # keeps the bottom row's r labels inside the picture
    fig.text(0.5, -0.02 / N, '.', alpha=0.0)
    return fig


def trim_edge(r):
    """Index of the first plotted radius: the first 4% of the radial grid
    (at least 3 points), next to r_start ~ 0, are left out of every figure
    here.  There the free modefunction B^+_i = K_nu(kappa_i r)/r grows like
    r^-(nu+1) and the diagonal [G_n(r, r, s2)]_ii like 1/(2 nu r^2), and with
    it the diagonal of the unrenormalized G(x, x, s2): drawn, they would
    stretch the y-scale.  h^pm and the renormalized G(x, x, s2) stay finite
    there (h^- -> 0, h^+ -> C^T - 1); they are cut alike, so that every
    figure has the same r axis.  The npz keep the full grid."""
    return max(3, int(0.04 * len(r)))
