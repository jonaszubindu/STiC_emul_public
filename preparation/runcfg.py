# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""input.cfg of a frame, from the template of the campaign."""

import os
import re

from . import config


def fitted(camp, obs):
    return camp.windows_of(obs, fitted_only=True)


def data_files(camp, obs):
    """obs/inst files of the fitted windows."""
    out = []
    for w in fitted(camp, obs):
        out.append(f'obs_{w}.nc')
        if camp.points(obs, w)[1] is None or \
                camp.points(obs, w)[1] - camp.points(obs, w)[0] > 1:
            out.append(f'inst_{w}.nc')
    return out


def regions(camp, obs, data_dir):
    """Region lines with the wavelengths of the obs files."""
    from netCDF4 import Dataset

    from .prepare import region_line
    out = []
    for w in fitted(camp, obs):
        with Dataset(os.path.join(data_dir, f'obs_{w}.nc')) as f:
            out.append(region_line(w, f['wav'][:].filled()))
    return '\n'.join(out)


def set_key(text, key, value):
    """Replace the (only) active line 'key = ...'."""
    pat = re.compile(rf'^[ \t]*{re.escape(key)}[ \t]*=.*$', re.M)
    if len(pat.findall(text)) != 1:
        raise ValueError(f'{key} must occur exactly once in the template')
    return pat.sub(lambda _: f'{key} = {value}', text)


def render(camp, box, obs, frame, data_dir):
    r = camp.cfg['run']
    with open(os.path.join(os.path.dirname(camp.path), r['template'])) as f:
        t = f.read()
    t = t.replace('@REGIONS@', regions(camp, obs, data_dir))
    t = t.replace('@TAG@', config.tag(box, obs, frame))
    t = t.replace('@MU@', str(camp.cfg['mu']))
    for k, v in (r.get('changes') or {}).get(obs, {}).items():
        t = set_key(t, k, v)
    left = re.findall(r'@[A-Z_]+@', t)
    if left:
        raise ValueError(f'template: nothing known about {left}')
    return t
