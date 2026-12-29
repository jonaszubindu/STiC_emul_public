# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Campaign file (science settings) + site.yaml (paths on this machine)."""

import argparse
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _yaml(path):
    import yaml
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def default_site():
    return os.environ.get('STIC_EMUL_SITE') or os.path.join(REPO, 'site.yaml')


class Campaign:
    """Settings of one observing campaign plus the paths of this machine."""

    def __init__(self, path, site=None):
        self.path = os.path.abspath(path)
        self.cfg = _yaml(self.path)
        site = site or default_site()
        if not os.path.exists(site):
            raise FileNotFoundError(
                f'{site} not found: copy site.yaml.example to site.yaml, fill '
                'in its "preparation" part, or give --site')
        self.site = _yaml(site).get('preparation') or {}
        self.name = self.cfg['name']
        self.windows = self.cfg['windows']
        self.observations = self.cfg['observations']
        self.clock = self.cfg['clock']
        self.reference_file = self.cfg['reference_file']
        self._check()

    def _check(self):
        for o, c in self.observations.items():
            if not isinstance(o, str):
                raise ValueError(f'observation {o!r}: put the name in quotes, '
                                 'otherwise YAML reads it as a number')
            for need in (self.clock, self.reference_file):
                if need not in c['files']:
                    raise ValueError(f'observation {o} has no file {need!r}')
        for n, w in self.windows.items():
            if not isinstance(n, str):
                raise ValueError(f'window {n!r}: put the name in quotes')
            if w['instrument'] not in ('chromis', 'crisp'):
                raise ValueError(f'window {n}: unknown instrument '
                                 f'{w["instrument"]!r}')
            if ('noise' in w) == ('noise_fraction' in w):
                raise ValueError(f'window {n}: give either noise or '
                                 'noise_fraction')

    # ---- paths ------------------------------------------------------------ #
    def site_path(self, key):
        if not self.site.get(key):
            raise KeyError(f'site.yaml: preparation.{key} is missing')
        return os.path.expanduser(str(self.site[key]))

    def product(self, kind, *names):
        """Path of a product of a step: <work_root>/<campaign>/<kind>/...,
        or below products.<kind> of site.yaml if that is given."""
        base = (self.site.get('products') or {}).get(kind) or os.path.join(
            self.site_path('work_root'), self.name, kind)
        return os.path.join(os.path.expanduser(base), *names)

    def data_file(self, obs, name):
        """Data file 'name' of an observation (relative: to data_root)."""
        return os.path.join(self.site_path('data_root'),
                            self.observations[obs]['files'][name])

    def alignment_file(self, obs, name):
        """products.alignment_files.<obs>_<line> of site.yaml names an
        alignment file that exists already."""
        own = (self.site.get('products') or {}).get('alignment_files') or {}
        return own.get(f'{obs}_{name}') or self.product(
            'alignment', f'{obs}_{name}.pickle')

    def factors_file(self):
        own = (self.site.get('products') or {}).get('factors_file')
        return own or self.product('calibration', 'factors.csv')

    def data_dir(self, box, obs, frame):
        return self.product('data', box, dir_name(obs, frame))

    def guess_dir(self, box, obs, frame):
        return self.product('guess', tag(box, obs, frame))

    # ---- settings --------------------------------------------------------- #
    def box(self, name, obs):
        """(y0, y1, x0, x1) of a box in the pixels of an observation. Boxes
        are given for the reference observation; others use their own entry or
        the offset between the two pointings."""
        b = self.cfg['boxes'][name]
        o = self.observations[obs]
        grid = o.get('same_pixels_as', obs)
        if grid in b:
            return tuple(b[grid])
        ref = self.cfg['calibration']['reference']['observation']
        dy, dx = self.observations[grid]['offset']
        y0, y1, x0, x1 = b[ref]
        return (y0 + dy, y1 + dy, x0 + dx, x1 + dx)

    def offset(self, obs):
        o = self.observations[obs]
        return tuple(self.observations[o.get('same_pixels_as', obs)]
                     .get('offset', (0, 0)))

    def points(self, obs, window):
        """First and last+1 wavelength index of a window in its data file."""
        w = self.windows[window]
        own = (self.observations[obs].get('points') or {}).get(window)
        p = own or w.get('points') or [0, None]
        return p[0], p[1]

    def windows_of(self, obs, fitted_only=False):
        """Windows whose data file exists for this observation."""
        have = self.observations[obs]['files']
        return [n for n, w in self.windows.items() if w['file'] in have and
                not (fitted_only and w.get('fit', True) is False)]


def tag(box, obs, frame):
    return f'{box}_{obs}_t{int(frame):03d}'


def dir_name(obs, frame):
    return f'{obs}_t={int(frame):03d}'


def parse_run(line):
    """'box1/0800_t=010' -> ('box1', '0800', 10)"""
    m = re.match(r'^\s*([^/\s]+)/([^/\s]+)_t=(\d+)\s*$', line)
    if not m:
        raise ValueError(f'{line!r} is not of the form box/observation_t=NNN')
    return m.group(1), m.group(2), int(m.group(3))


def parser(doc, frames=True):
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('campaign', help='campaign file (.yaml)')
    ap.add_argument('--site', help='default: $STIC_EMUL_SITE or site.yaml in '
                                   'the repository')
    if frames:
        ap.add_argument('--obs', nargs='+', help='default: all observations')
        ap.add_argument('--frames', nargs='+', type=int,
                        help='default: all frames')
    return ap


def selected(camp, obs):
    names = obs or list(camp.observations)
    for o in names:
        if o not in camp.observations:
            raise SystemExit(f'unknown observation {o}; the campaign has '
                             + ', '.join(camp.observations))
    return names
