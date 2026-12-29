# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Reading and plotting guess models and finished inversions (used by
notebooks/analyze_results.ipynb)."""

import glob
import os

import numpy as np

UNITS = {'temp': (1., 'T [K]', 'inferno'),
         'vlos': (1e-5, 'v [km/s]', 'RdBu_r'),
         'vturb': (1e-5, 'v turb [km/s]', 'viridis'),
         'blong': (1., 'B along the line of sight [G]', 'RdGy_r'),
         'bhor': (1., 'B transverse [G]', 'viridis'),
         'azi': (180 / np.pi, 'azimuth [deg]', 'twilight')}
GUESS_COLOR, FINAL_COLOR = '#f47230', '#257de0'


class Atmos:
    """Atmosphere file: at('vlos', -1) is the map at log tau -1."""

    def __init__(self, path):
        from emulator import stic_io
        self.path = path
        m = stic_io.Model.read(path)
        if m.nt < 1 or not np.any(m.temp):
            raise ValueError(f'{path} is empty: STiC writes the atmosphere '
                             'only at the end of a run')
        self.ltau = m.ltau[0, 0, 0].astype('f8')
        self.v = {k: getattr(m, stic_io._ATTR.get(k, k))[0] for k in UNITS}
        self.shape = self.v['temp'].shape[:2]

    def at(self, var, ltau):
        """Map in plot units (K, km/s, G, degrees), linear in log tau."""
        c = self.v[var]
        i = int(np.clip(np.searchsorted(self.ltau, ltau), 1,
                        self.ltau.size - 1))
        a, b = self.ltau[i - 1], self.ltau[i]
        f = float(np.clip((ltau - a) / (b - a), 0, 1))
        if var == 'azi':                       # 0 and 180 degrees are equal
            f = round(f)
        return ((1 - f) * c[..., i - 1] + f * c[..., i]) * UNITS[var][0]

    def column(self, var, y, x):
        return self.v[var][y, x] * UNITS[var][0]


class Run:
    """One run folder: guess model, and the results as far as they exist."""

    def __init__(self, path, guess=None):
        from emulator import tiles
        self.path = os.path.abspath(path)
        with open(os.path.join(path, 'input.cfg')) as f:
            cfg = f.read()
        self.regions = tiles.parse_regions(cfg)
        self.atmos_name = tiles.read_cfg_last(cfg, 'output_atmos')
        self.name = run_name(self.path)
        self.guess_file = guess or os.path.join(
            path, tiles.read_cfg_last(cfg, 'input_model'))
        self.final_file = os.path.join(path, self.atmos_name)
        t = self.atmos_name[len('atm_'):-len('.nc')] \
            if self.atmos_name.startswith('atm_') else ''
        o = os.path.join(path, f'out_{t}')
        self.out_dir = o if t and os.path.isdir(o) else path
        self._a = {}

    def _atmos(self, path):
        if path not in self._a:
            self._a[path] = Atmos(path)
        return self._a[path]

    @property
    def guess(self):
        return self._atmos(self.guess_file)

    @property
    def final(self):
        return self._atmos(self.final_file)

    @property
    def finished(self):
        if not os.path.exists(self.final_file):
            return False
        try:
            return self.final is not None
        except (ValueError, OSError):
            return False

    def fit(self, region):
        """(obs, fitted) profiles of one region on the instrument pixels."""
        from emulator import labels, stic_io
        f = region['obs_file']
        p = labels.out_obs_path(self.out_dir, f)
        if p is None:
            raise FileNotFoundError(f'no fitted spectra for {f} in '
                                    f'{self.out_dir}')
        return (stic_io.Profile.read(os.path.join(self.path, f)),
                stic_io.Profile.read(p))

    def chi2(self):
        """window -> chi2 map (NaN where the pixel does not count)."""
        from emulator import labels
        out = {}
        for r in self.regions:
            c, act = labels._region_chi2_map(self.path, r['obs_file'],
                                             self.out_dir)
            out[window_name(r['obs_file'])] = np.where(act, c, np.nan)
        return out


def run_name(path):
    """.../box1/0800_t=010 -> box1_0800_t010; other folders: their name."""
    from . import config
    d, n = os.path.split(os.path.abspath(path))
    try:
        return config.tag(*config.parse_run(f'{os.path.basename(d)}/{n}'))
    except ValueError:
        return n


def window_name(obs_file):
    n = os.path.basename(obs_file)
    return n[4:-3] if n.startswith('obs_') else n[:-3]


def find_runs(root, guess_dir=None):
    """All run folders (with input.cfg) below root, sorted. guess_dir: folder
    with the emulator results, used where a run folder has no guess model."""
    p = sorted(glob.glob(os.path.join(root, '*', '*', 'input.cfg'))
               or glob.glob(os.path.join(root, '*', 'input.cfg')))
    out = []
    for q in p:
        r = Run(os.path.dirname(q))
        if guess_dir and not os.path.exists(r.guess_file):
            r = Run(r.path, os.path.join(guess_dir, r.name,
                                         'predicted_atmos.nc'))
        out.append(r)
    return out


def prediction_dir(run, guess_dir=None):
    """Folder with prediction.npz and input_check.json of the guess model, or
    None if the guess did not come from the emulator."""
    c = [os.path.dirname(os.path.realpath(run.guess_file))]
    c += [os.path.join(guess_dir, run.name)] if guess_dir else []
    return next((d for d in c
                 if os.path.exists(os.path.join(d, 'prediction.npz'))), None)


def status(runs):
    for r in runs:
        print(f'{r.name:28s} guess: '
              f'{"yes" if os.path.exists(r.guess_file) else "no ":4s}'
              f'inversion: {"finished" if r.finished else "not finished"}')


def overview(runs, var, ltau, which='guess', ncol=6):
    """The same quantity in many runs, one common scale."""
    import matplotlib.pyplot as plt
    m = [(r.name, getattr(r, which).at(var, ltau)) for r in runs]
    lo, hi = _limits(var, [k for _, k in m])
    ncol = min(ncol, len(m))
    n = -(-len(m) // ncol)
    fig, ax = plt.subplots(n, ncol, figsize=(2.7 * ncol + .8, 2.9 * n),
                           squeeze=False, constrained_layout=True)
    for p in ax.flat:
        p.axis('off')
    for p, (s, k) in zip(ax.flat, m):
        i = p.imshow(k, origin='lower', cmap=UNITS[var][2], vmin=lo, vmax=hi)
        p.set_title(s, fontsize=9)
    fig.colorbar(i, ax=ax, shrink=.8, label=f'{UNITS[var][1]}, '
                                            f'log τ = {ltau:g}')
    return fig


def medians(runs, what=(('temp', -4), ('vlos', -1), ('vlos', -4),
                        ('bhor', -1))):
    """Median of the maps, run by run: jumps between observations point to a
    calibration problem, not to the Sun."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(what), 1, sharex=True, squeeze=False,
                           figsize=(max(6, .45 * len(runs) + 2),
                                    1.9 * len(what)), constrained_layout=True)
    x = np.arange(len(runs))
    done = np.array([r.finished for r in runs])
    for p, (v, t) in zip(ax[:, 0], what):
        p.plot(x, [np.nanmedian(r.guess.at(v, t)) for r in runs], 'o',
               c=GUESS_COLOR, label='guess')
        if done.any():
            p.plot(x[done], [np.nanmedian(r.final.at(v, t))
                             for r in runs if r.finished], 's',
                   c=FINAL_COLOR, label='inversion')
        p.set_title(f'{UNITS[v][1]}, log τ = {t:g} (median)', fontsize=10,
                    loc='left')
        p.spines[['top', 'right']].set_visible(False)
        p.grid(axis='y', color='#e6e6e6')
    ax[-1, 0].set_xticks(x, [r.name for r in runs], rotation=90, fontsize=8)
    ax[0, 0].legend(frameon=False, ncol=2)
    return fig


def _limits(var, arrays):
    a = np.concatenate([np.ravel(q)[np.isfinite(np.ravel(q))] for q in arrays])
    if var == 'azi':
        return 0, 180
    if var == 'blong':
        h = np.percentile(abs(a), 99.5)
        return -h, h
    if var == 'vlos':
        m, h = np.median(a), np.percentile(abs(a - np.median(a)), 99)
        return m - h, m + h
    return tuple(np.percentile(a, [.5, 99.5]))


def difference(var, a, b):
    d = b - a
    return (d + 90) % 180 - 90 if var == 'azi' else d


def maps(a, b=None, what=(('temp', -1), ('temp', -4), ('vlos', -1),
                          ('vlos', -4), ('blong', -1), ('bhor', -1)),
         names=('guess', 'inversion'), title=''):
    """Rows: quantities; columns: a, b (same scale), b - a."""
    import matplotlib.pyplot as plt
    n = 1 if b is None else 3
    fig, ax = plt.subplots(len(what), n, squeeze=False,
                           figsize=(4.1 * n + 1, 3.6 * len(what)),
                           constrained_layout=True)
    for q, (v, t) in zip(ax, what):
        m = [k.at(v, t) for k in (a, b) if k is not None]
        lo, hi = _limits(v, m)
        lab = f'{UNITS[v][1]}, log τ = {t:g}'
        for p, k, s in zip(q, m, names):
            i = p.imshow(k, origin='lower', cmap=UNITS[v][2], vmin=lo, vmax=hi)
            p.set_title(s, fontsize=10)
        fig.colorbar(i, ax=list(q[:len(m)]), shrink=.9, label=lab, pad=.01)
        if b is not None:
            d = difference(v, *m)
            h = np.nanpercentile(abs(d), 99) or 1
            i = q[2].imshow(d, origin='lower', cmap='RdBu_r', vmin=-h, vmax=h)
            q[2].set_title(f'{names[1]} − {names[0]}', fontsize=10)
            fig.colorbar(i, ax=q[2], shrink=.9, pad=.01)
    for p in ax.flat:
        p.set_xticks([])
        p.set_yticks([])
    fig.suptitle(title)
    return fig


def uncertainty(guess_dir, what=(('temp', -1), ('temp', -4), ('vlos', -1),
                                 ('blong', -1)), title=''):
    """Spread between the networks (prediction.npz of the emulator)."""
    import matplotlib.pyplot as plt
    with np.load(os.path.join(guess_dir, 'prediction.npz')) as z:
        lt = z['depth_grid']
        m = [z[f'std_{v}'][..., int(np.argmin(abs(lt - t)))] * UNITS[v][0]
             for v, t in what]
    fig, ax = plt.subplots(1, len(m), figsize=(4 * len(m), 3.6),
                           squeeze=False, constrained_layout=True)
    for p, k, (v, t) in zip(ax[0], m, what):
        i = p.imshow(k, origin='lower', cmap='magma', vmin=0,
                     vmax=np.percentile(k, 99))
        fig.colorbar(i, ax=p, shrink=.85)
        p.set_title(f'± {UNITS[v][1]}, log τ = {t:g}', fontsize=10)
        p.set_xticks([])
        p.set_yticks([])
    fig.suptitle(title)
    return fig


def compare(a, b, ltaus=(-1, -3, -5), variables=('temp', 'vlos', 'blong',
                                                 'bhor')):
    """Table rows: quantity, log tau, median of a and b, median difference,
    typical difference (half of the central 68 %), correlation."""
    rows = []
    for v in variables:
        for t in ltaus:
            x, y = a.at(v, t).ravel(), b.at(v, t).ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            lo, hi = np.percentile(y - x, [16, 84])
            r = np.corrcoef(x, y)[0, 1] if x.std() and y.std() else np.nan
            rows.append((v, t, np.median(x), np.median(y), np.median(y - x),
                         (hi - lo) / 2, r))
    return rows


def print_table(rows, names=('guess', 'inversion')):
    print(f'{"quantity":32s}{"log tau":>8s}{names[0]:>11s}{names[1]:>11s}'
          f'{"median diff":>13s}{"typical diff":>14s}{"correlation":>13s}')
    for v, t, x, y, d, s, r in rows:
        f = '.0f' if v in ('temp', 'blong', 'bhor') else '.2f'
        print(f'{UNITS[v][1]:32s}{t:8g}{x:11{f}}{y:11{f}}{d:13{f}}{s:14{f}}'
              f'{r:13.2f}')


def columns(run, pixels, variables=('temp', 'vlos', 'vturb', 'blong')):
    """Depth stratification of single pixels (y, x): guess and inversion."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(pixels), len(variables), squeeze=False,
                           figsize=(3.8 * len(variables), 2.8 * len(pixels)),
                           sharex=True, constrained_layout=True)
    for q, (y, x) in zip(ax, pixels):
        for p, v in zip(q, variables):
            p.plot(run.guess.ltau, run.guess.column(v, y, x), lw=2,
                   c=GUESS_COLOR, label='guess')
            if run.finished:
                p.plot(run.final.ltau, run.final.column(v, y, x), lw=2,
                       c=FINAL_COLOR, label='inversion')
            p.set_title(f'{UNITS[v][1]}, pixel ({y}, {x})', fontsize=10)
            p.spines[['top', 'right']].set_visible(False)
            if v == 'temp':
                p.set_ylim(3000, 12000)
    for p in ax[-1]:
        p.set_xlabel('log τ')
    ax[0, 0].legend(frameon=False)
    return fig


def fits(run, pixels):
    """Observed (points) and fitted (line) spectra near model pixels (y, x)."""
    import matplotlib.pyplot as plt
    from emulator import labels, tiles
    ny, nx = run.guess.shape
    reg = [r for r in run.regions if r['nw'] > 1]
    cols = []
    for r in reg:
        o, s = run.fit(r)
        k = tiles.CoupledObs(os.path.join(run.path, r['obs_file']))
        # instrument pixel (row, column) seen by every model pixel
        rc = (np.mgrid[0:ny, 0:nx] if int(k.lts[0]) < 0
              else labels.coarse_index(k, ny, nx))
        cols += [(r, o, s, rc, st) for st in (0, 3)
                 if (o.weights[:, st] < 1e10).any()
                 and np.any(o.dat[..., st])]
    fig, ax = plt.subplots(len(pixels), len(cols), squeeze=False,
                           figsize=(3.9 * len(cols), 2.8 * len(pixels)),
                           constrained_layout=True)
    for q, (y, x) in zip(ax, pixels):
        for p, (r, o, s, rc, st) in zip(q, cols):
            j, i = rc[0][y, x], rc[1][y, x]
            c = np.nanmax(o.dat[0, j, i, o.weights[:, 0] < 1e10, 0])
            use = o.weights[:, st] < 1e10
            p.plot(s.wav, s.dat[0, j, i, :, st] / c, c=FINAL_COLOR, lw=2,
                   label='fit')
            p.plot(o.wav[use], o.dat[0, j, i, use, st] / c, 'o', ms=4,
                   c='#191919', label='observed')
            p.set_title(f'{window_name(r["obs_file"])} Stokes {"IQUV"[st]}, '
                        f'({y}, {x})', fontsize=10)
            p.spines[['top', 'right']].set_visible(False)
    ax[0, 0].legend(frameon=False)
    return fig


def chi2_figure(run):
    import matplotlib.pyplot as plt
    c = run.chi2()
    fig, ax = plt.subplots(1, len(c), figsize=(4 * len(c), 3.7),
                           squeeze=False, constrained_layout=True)
    for p, (w, m) in zip(ax[0], c.items()):
        i = p.imshow(m, origin='lower', cmap='viridis', vmin=0,
                     vmax=np.nanpercentile(m, 98))
        fig.colorbar(i, ax=p, shrink=.85)
        p.set_title(f'{w[:16]}: median chi² {np.nanmedian(m):.2f}', fontsize=10)
        p.set_xticks([])
        p.set_yticks([])
    fig.suptitle(run.name)
    return fig


class Regridded(Atmos):
    """Atmosphere on the pixels of another one, e.g. an inversion of the same
    frame by somebody else: pixel y of the new grid is y_scale * y + y0 of the
    old one."""

    def __init__(self, a, shape, y_map, x_map):
        from scipy.ndimage import map_coordinates
        y = y_map[0] * np.arange(shape[0]) + y_map[1]
        x = x_map[0] * np.arange(shape[1]) + x_map[1]
        g = np.meshgrid(y, x, indexing='ij')

        def one(m):
            return map_coordinates(m.astype('f8'), g, order=1,
                                   mode='constant', cval=np.nan)
        self.path, self.ltau, self.shape = a.path, a.ltau, tuple(shape)
        self.v = {k: np.stack([one(v[..., i]) for i in range(a.ltau.size)], -1)
                  for k, v in a.v.items() if k != 'azi'}
        # the azimuth as a direction, weighted with the transverse field
        c, s = [np.stack([one((a.v['bhor'] * f(2 * a.v['azi']))[..., i])
                          for i in range(a.ltau.size)], -1)
                for f in (np.cos, np.sin)]
        self.v['azi'] = np.mod(.5 * np.arctan2(s, c), np.pi)
