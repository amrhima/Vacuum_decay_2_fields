"""plot_aside_common_vgeneral_phi_v2.py -- the shared part of the three figures
of the Hessian along the bounce: their command line (parse_cli) and the reader
of the npz files of computation_aside/ (read_aside_npz).  It draws nothing.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ('plot_computation', 'computation'):
    _d = os.path.normpath(os.path.join(_HERE, '..', _p))
    if _d not in sys.path:
        sys.path.insert(0, _d)
from plot_common_vgeneral_phi_v2 import figure_folder
from pipeline_helpers_vgeneral_phi_v2 import tag_of_bounce_npz


def parse_cli(description):
    """The uniform command line of the three aside figures: which run to read
    (--data-dir, --tag), which bounce names the picture and its folder
    (--bounce-npz), and where the picture goes (--out-dir; default the run's
    folder pictures/pictures_<potential>_<bounce>/computation_aside/).
    Without --tag the tag is that of the bounce file name, and without
    --bounce-npz the bounce file is that of the tag, or without --tag the one
    bounce file of --data-dir."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--data-dir',
                    default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                    help='data directory holding the computation_aside npz '
                         '(default $VGENERAL_PHI_DATA, else .)')
    ap.add_argument('--tag', default=None,
                    help='run tag in the names of the npz files (default: '
                         'from the name bounce_data_<tag>.npz of the bounce '
                         'file)')
    ap.add_argument('--bounce-npz',
                    default=os.environ.get('VGENERAL_PHI_BOUNCE_NPZ'),
                    help='bounce npz of the run; it names the picture and '
                         'its folder (default $VGENERAL_PHI_BOUNCE_NPZ, else '
                         'bounce_data_<tag>.npz in --data-dir, without --tag '
                         'the one bounce_data_*.npz there)')
    ap.add_argument('--out-dir', default=None,
                    help='figure folder (default: pictures/pictures_'
                         '<potential>_<bounce>/computation_aside/ inside the '
                         'pipeline)')
    args = ap.parse_args()
    if args.bounce_npz is None and args.tag is not None:
        args.bounce_npz = os.path.join(args.data_dir,
                                       f'bounce_data_{args.tag}.npz')
    elif args.bounce_npz is None:
        bounce_files = glob.glob(os.path.join(args.data_dir, 'bounce_data_*.npz'))
        if len(bounce_files) != 1:
            raise SystemExit(f'[ABORT] no --tag and no --bounce-npz given, and '
                             f'{args.data_dir} holds {len(bounce_files)} bounce '
                             f'files bounce_data_*.npz -- pass --tag <run tag> '
                             f'or --bounce-npz <file>')
        args.bounce_npz = bounce_files[0]
    if not os.path.isfile(args.bounce_npz):
        raise SystemExit(f'[ABORT] bounce npz {args.bounce_npz} not found '
                         f'-- pass --tag <run tag> or --bounce-npz <file>')
    if args.tag is None:
        args.tag = tag_of_bounce_npz(args.bounce_npz)
    args.out_dir = args.out_dir or figure_folder('computation_aside', args.bounce_npz)
    return args


def read_aside_npz(args, stem):
    """<stem>_<tag>.npz of computation_aside/ as a dict.  A missing file aborts
    and names the code that writes it; the provenance stamp is printed, so a
    picture can be traced back to its bounce."""
    path = os.path.join(args.data_dir, f'{stem}_{args.tag}.npz')
    if not os.path.isfile(path):
        raise SystemExit(
            f'[ABORT] {os.path.basename(path)} not found in {args.data_dir} '
            f'-- run computation_aside/{stem}_vgeneral_phi_v2.py first.')
    with np.load(path) as npz:
        data = {key: npz[key] for key in npz.files}
    print(f'[plot] read {path}')
    print(f'[plot] bounce fingerprint {str(data["bounce_sha"])[:12]}...,  '
          f'potential {data["potential_id"]},  code {data["code_version"]}')
    return data
