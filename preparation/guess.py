# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 4: guess models from a trained emulator.

    python -m preparation.guess campaign.yaml --box box1 --obs 0800 --frames 10
    python -m preparation.guess campaign.yaml --network no6302

Needs PyTorch (GPU recommended). The network is chosen by the lines a frame
has (campaign file, networks). Per frame guess/<box>_<obs>_tNNN/ gets
predicted_atmos.nc (input model for STiC), the ensemble spread
(prediction.npz), quicklook.png and input_check.json. The check stops when
lines, wavelengths or fitted Stokes parameters differ from the training and
warns when the intensities do. Existing guesses are not recomputed.
"""

import os

from . import config, runcfg


def network_for(camp, obs):
    """Name of the network trained on exactly the fitted windows of obs."""
    have = set(camp.windows_of(obs, fitted_only=True))
    for n, k in camp.cfg['networks'].items():
        if set(k['windows']) == have:
            return n
    raise SystemExit(f'no network for observation {obs} with the windows '
                     f'{sorted(have)}: train one (preparation.training) and '
                     'add it to "networks" of the campaign file')


def input_dir(camp, box, obs, frame):
    """Folder with links to the data and an input.cfg, as the emulator (and
    STiC) expect it."""
    src = camp.data_dir(box, obs, frame)
    if not os.path.isdir(src):
        raise SystemExit(f'{src} is missing: run preparation.prepare first')
    d = camp.product('guess_input', config.tag(box, obs, frame))
    os.makedirs(d, exist_ok=True)
    for f in runcfg.data_files(camp, obs):
        p = os.path.join(d, f)
        if not os.path.lexists(p):
            os.symlink(os.path.abspath(os.path.join(src, f)), p)
    with open(os.path.join(d, 'input.cfg'), 'w') as f:
        f.write(runcfg.render(camp, box, obs, frame, src))
    return d


def ckpt_dir(camp, network):
    own = (camp.site.get('checkpoints') or {}).get(network)
    return own or camp.product('checkpoints', network)


def run(camp, jobs, network=None):
    todo = {}
    for box, obs, t in jobs:
        n = network_for(camp, obs)
        out = os.path.join(camp.guess_dir(box, obs, t), 'predicted_atmos.nc')
        if (network is None or n == network) and not os.path.exists(out):
            todo.setdefault(n, []).append(input_dir(camp, box, obs, t))
    if not todo:
        print('nothing to do: all guess models exist')
    from emulator import apply
    for n, dirs in todo.items():
        print(f'network {n}: {len(dirs)} frames')
        apply.apply(dirs, ckpt_dir(camp, n), camp.product('guess'),
                    pgas_top=float(camp.cfg['run']['pgas_top']))


def frames_of(camp, box, obs):
    """Frames whose data have been prepared."""
    d = camp.product('data', box)
    k = f'{obs}_t='
    return sorted(int(n[len(k):]) for n in os.listdir(d)
                  if n.startswith(k) and n[len(k):].isdigit())


if __name__ == '__main__':
    ap = config.parser(__doc__)
    ap.add_argument('--box', nargs='+', help='default: all boxes')
    ap.add_argument('--network', help='only frames that use this network')
    a = ap.parse_args()
    camp = config.Campaign(a.campaign, a.site)
    run(camp, [(b, o, t) for b in a.box or camp.cfg['boxes']
               for o in config.selected(camp, a.obs)
               for t in (a.frames if a.frames is not None
                         else frames_of(camp, b, o))], a.network)
