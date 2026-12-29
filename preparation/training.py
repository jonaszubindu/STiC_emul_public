# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Retraining: labels from finished inversions.

    python -m preparation.training campaign.yaml labels --network full \\
        --run RUN_DIR [RUN_DIR ...] --out labels_full
    python -m preparation.training campaign.yaml augment labels_full labels_aug
    python -m emulator.train_net labels_aug --out <checkpoints>/full \\
        --steps 4000 --members 3

labels: RUN_DIR holds a finished coupled run (input.cfg, obs_*, inst_*, the
output atmosphere, and out_<tag>/ or out_obs_* with the fitted spectra). Only
the windows of the network are kept, so runs with 6302 can also train the
network without it.
augment: copies with both field polarities and rotated by 45, 90, 135 degrees
in azimuth, so that the network does not learn the polarity of one region.
"""

import os

import numpy as np

from . import config


def labels(camp, network, run_dirs, out, nodes_cfg=None):
    from emulator import labels as L

    from . import results
    keep = {f'obs_{w}' for w in camp.cfg['networks'][network]['windows']}
    os.makedirs(out, exist_ok=True)
    done = []
    for d in run_dirs:
        r = results.Run(d)
        name = os.path.join(out, r.name + '.npz')
        L.harvest_rundir(d, 0, out_file=name, atmos_name=r.atmos_name,
                         out_dir=r.out_dir, fov=r.name,
                         node_cfgs=nodes_cfg)
        done.append(select_windows(name, keep))
    return done


def select_windows(path, keep):
    """Drop the spectra of all other windows from a label file. Keys look like
    obs_6302_dat; windows are matched by the obs file name."""
    with np.load(path) as z:
        rec = {k: z[k] for k in z.files}
    tags = {k[:-4] for k in rec if k.endswith('_dat')}
    if not keep <= tags:
        raise ValueError(f'{path} has {sorted(tags)}, needed {sorted(keep)}')
    drop = tags - keep
    rec = {k: v for k, v in rec.items()
           if not any(k.startswith(t + '_') for t in drop)}
    np.savez_compressed(path, **rec)
    return path


def turned(rec, polarity, quarter):
    """Copy of a label record with the line-of-sight polarity (+1/-1) and the
    azimuth turned by quarter * 45 degrees; Q, U, V change accordingly."""
    out = dict(rec)
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter]
    for t in [n for n in rec if n.endswith('_dat')]:
        d = rec[t].copy()
        d[..., 1] = c * rec[t][..., 1] - s * rec[t][..., 2]
        d[..., 2] = c * rec[t][..., 2] + s * rec[t][..., 1]
        d[..., 3] = polarity * rec[t][..., 3]
        out[t] = d
    out['blong'] = polarity * rec['blong']
    out['azi'] = np.mod(rec['azi'] + quarter * np.pi / 4,
                        np.pi).astype(rec['azi'].dtype)
    return out


def augment(src, out):
    os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith('.npz'):
            continue
        with np.load(os.path.join(src, f)) as z:
            rec = {k: z[k] for k in z.files}
        for p in (1, -1):
            for q in range(4):
                np.savez(os.path.join(
                    out, f'{f[:-4]}_v{p:+d}_rot{45 * q:03d}.npz'),
                    **turned(rec, p, q))
    print(f'{out}: {len(os.listdir(out))} label files')


if __name__ == '__main__':
    ap = config.parser(__doc__, frames=False)
    sub = ap.add_subparsers(dest='what', required=True)
    p = sub.add_parser('labels')
    p.add_argument('--network', required=True)
    p.add_argument('--run', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--nodes-cfg', nargs='+', help='input.cfg of every cycle '
                   'in order, if the last one did not invert all quantities')
    p = sub.add_parser('augment')
    p.add_argument('src')
    p.add_argument('out')
    a = ap.parse_args()
    if a.what == 'augment':
        augment(a.src, a.out)
    else:
        labels(config.Campaign(a.campaign, a.site), a.network, a.run, a.out,
               a.nodes_cfg)
