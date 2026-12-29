# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 2: calibration factor of every frame.

    python -m preparation.calibrate campaign.yaml measure   # reads the cubes
    python -m preparation.calibrate campaign.yaml atlas     # compare to atlas
    python -m preparation.calibrate campaign.yaml factors   # writes the table
    python -m preparation.calibrate campaign.yaml seeing    # frame quality

factor = anchor * (quiet intensity at the reference frame / quiet intensity)

* The anchor is the absolute factor of a line at the reference frame
  (campaign file). It is either a number, e.g. from an earlier inversion of the
  same data, or the word atlas: the ratio of the solar atlas (with limb
  darkening and the filter profile) to the observed quiet Sun. 'atlas' prints
  this ratio for every line in both cases.
* The drift is measured on one patch of the Sun that all observations see. Dark
  structures are masked, line-wing points are averaged and a smooth curve is
  fitted per observation, so that the factor follows the slow change of the
  transmission and not the seeing.

Output in calibration/: patch.npz, factors.csv (observation, line,
frame_in_file, factor), factors.png, seeing.csv. CRISP data already carry an
absolute calibration, hence anchors of 1.
"""

import csv
import os

import numpy as np

from . import align, config, data, external


def lines_of(camp, obs):
    """Calibrated lines whose data file exists: name -> (file, points)."""
    have = camp.observations[obs]['files']
    out = {}
    for n, l in camp.cfg['calibration']['lines'].items():
        if l['file'] in have:
            p = (l.get('points_by_observation') or {}).get(obs, l['points'])
            out[n] = (l['file'], list(p))
    return out


def owner(camp, obs, file):
    """Observations can share a cube (0810 uses the Ca II K file of 0800): the
    factors are stored under the first observation that has the file."""
    path = camp.data_file(obs, file)
    for o in camp.observations:
        f = camp.observations[o]['files']
        if file in f and os.path.basename(f[file]) == os.path.basename(path):
            return o
    return obs


def n_frames(camp, obs, file):
    n = data.cube(camp.data_file(obs, file)).nt
    lim = (camp.observations[obs].get('use_frames') or {}).get(file)
    return min(n, lim) if lim else n


def position(camp, obs, file, y, x):
    """Pixel in a cube of the reference-observation pixels (y, x)."""
    dy, dx = camp.offset(obs)
    y, x = y + dy, x + dx
    if file == camp.reference_file:
        return y, x
    w = [w for w in camp.windows.values() if w['file'] == file][0]
    if w['instrument'] == 'chromis':
        s = np.asarray(w.get('pixel_shift') or [[0, 0, 0]], dtype='f8')
        k = len(s) // 2
        return y + round(s[k, 1]), x + round(s[k, 2])
    own = (camp.observations[obs].get('patch_position') or {}).get(file)
    if own:
        sy, sx, scl, y0, x0 = own
    else:
        cor = align.load(camp, obs, file)
        sy, sx = np.mean([c.shift for c in cor], 0)
        scl, y0, x0 = cor[0].scl_slv, cor[0].y0, cor[0].x0
    return (y - y0 - sy) / scl, (x - x0 - sx) / scl


def patch_grid(camp):
    p = camp.cfg['calibration']['patch']
    return np.meshgrid(np.arange(*p['y'], p['step']),
                       np.arange(*p['x'], p['step']), indexing='ij')


def _sample(job):
    from scipy.ndimage import map_coordinates
    path, t, w, y, x = job
    d = data.cube(path).dat
    r0, r1 = int(y.min()), int(np.ceil(y.max())) + 2
    im = np.asarray(d[t, 0, w, max(r0, 0):r1], 'f4')
    y = y - max(r0, 0)
    if np.array_equal(y, np.rint(y)) and np.array_equal(x, np.rint(x)):
        return im[y.astype(int), x.astype(int)]
    return map_coordinates(np.nan_to_num(im), [y, x], order=1)


def _measure_points(camp, obs):
    """(file, point) pairs to read: calibration, mask and seeing points."""
    q = camp.cfg['calibration']['quiet']
    out = {(f, p) for f, ps in lines_of(camp, obs).values() for p in ps}
    out |= {(camp.reference_file, q['point']),
            (camp.reference_file, q['core_point'])}
    return sorted(out)


def measure(camp, nproc=24):
    from multiprocessing import Pool
    jobs, keys = [], []
    y, x = patch_grid(camp)
    for o in camp.observations:
        for f, p in _measure_points(camp, o):
            if owner(camp, o, f) != o:
                continue
            yy, xx = position(camp, o, f, y, x)
            for t in range(n_frames(camp, o, f)):
                jobs.append((camp.data_file(o, f), t, p, yy, xx))
                keys.append((o, f, p, t))
    with Pool(nproc) as pool:
        res = pool.map(_sample, jobs, 4)
    out = {}
    for (o, f, p, t), r in zip(keys, res):
        out.setdefault(f'{o}|{f}|{p}', []).append(r)
    path = camp.product('calibration', 'patch.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{k: np.array(v, 'f4') for k, v in out.items()})
    print(f'wrote {path}: {len(jobs)} images')
    return path


class Patch:
    def __init__(self, camp, path=None):
        self.camp = camp
        self.z = np.load(path or camp.product('calibration', 'patch.npz'))
        self._c = {}

    def __call__(self, obs, file, point):
        k = f'{owner(self.camp, obs, file)}|{file}|{point}'
        if k not in self._c:
            self._c[k] = self.z[k]
        return self._c[k]

    def owners(self):
        f = self.camp.reference_file
        return [o for o in self.camp.observations
                if owner(self.camp, o, f) == o]

    def quiet(self):
        """Pixels without dark structures in all frames looked at."""
        from scipy.ndimage import minimum_filter, uniform_filter
        q = self.camp.cfg['calibration']['quiet']
        m = None
        for o in self.owners():
            for im in self(o, self.camp.reference_file,
                           q['point'])[::q['every']]:
                s = uniform_filter(np.nan_to_num(im), q['smooth'])
                k = minimum_filter(s > q['threshold'] * np.median(s),
                                   q['smooth'])
                m = k if m is None else m & k
        return m

    def calm(self, percent=30):
        """The quiet pixels with the darkest Ca II K core (least activity)."""
        from scipy.ndimage import uniform_filter
        m = self.quiet()
        p = self.camp.cfg['calibration']['quiet']['core_point']
        c = None
        for o in self.owners():
            for im in self(o, self.camp.reference_file, p):
                v = uniform_filter(np.nan_to_num(im, nan=9.)
                                   / np.nanmedian(im), 5)
                c = v if c is None else np.maximum(c, v)
        return m & (c < np.percentile(c[m], percent))

    def series(self, obs, line, mask):
        f, ps = lines_of(self.camp, obs)[line]
        return np.array([np.mean([self(obs, f, p)[t][mask].mean()
                                  for p in ps])
                         for t in range(len(self(obs, f, ps[0])))])


def smooth(y, degree):
    x = np.linspace(-1, 1, len(y))
    return np.polyval(np.polyfit(x, y, degree), x)


def atlas_ratio(camp, patch, percent=30):
    """Atlas / observed (uncalibrated) quiet Sun per line at the reference
    frame. The atlas is disc centre; limb darkening brings it to mu."""
    satlas, i0 = external.load(camp, 'satlas', 'i0Allen')
    from . import prepare
    c = camp.cfg['calibration']
    ref, mu = c['reference'], camp.cfg['mu']
    m = patch.calm(percent)
    at, out = satlas.satlas(), {}
    for n, (f, ps) in lines_of(camp, ref['observation']).items():
        wav = data.cube(camp.data_file(ref['observation'], f)).wav
        inst = [w['instrument'] for w in camp.windows.values()
                if w['file'] == f][0]
        want = []
        for p in ps:
            x, y, _ = at.getatlas(wav[p] - 3, wav[p] + 3, cgs=True)
            g = np.arange(-2.5, 2.5, 0.005)
            t = prepare.filter_profile(camp, inst, float(np.median(wav)), g)
            v = np.interp(wav[p] + g, x, y)
            want.append((v * t).sum() / t.sum() * i0.i0Allen(wav[p], mu)
                        / i0.i0Allen(wav[p], 1.0))
        t0 = ref['frames'][f]
        have = [patch(ref['observation'], f, p)[t0][m].mean() * 1000.
                for p in ps]
        out[n] = float(np.mean(want) / np.mean(have))
    return out


def factors(camp, patch):
    c = camp.cfg['calibration']
    ref, deg = c['reference'], c['polynomial']
    m, rows, curves = patch.quiet(), [], {}
    ratio = None
    for n, l in c['lines'].items():
        anchor = l['anchor']
        if anchor == 'atlas':
            ratio = ratio or atlas_ratio(camp, patch)
            anchor = ratio[n]
        r = smooth(patch.series(ref['observation'], n, m),
                   deg)[ref['frames'][l['file']]]
        for o in camp.observations:
            if n not in lines_of(camp, o) or owner(camp, o, l['file']) != o:
                continue
            y = patch.series(o, n, m)
            f = anchor * r / smooth(y, deg)
            curves[n, o] = (f / anchor, r / y)
            rows += [(o, n, t, round(float(v), 5)) for t, v in enumerate(f)]
    return rows, curves


def write_factors(camp, rows, curves, plot=True):
    path = camp.product('calibration', 'factors.csv')
    if os.path.exists(path):
        raise SystemExit(f'{path} exists, nothing done')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['observation', 'line', 'frame_in_file', 'factor'])
        w.writerows(rows)
    print('wrote', path)
    if not plot:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(n for n, _ in curves))
    fig, ax = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.8),
                           squeeze=False, sharey=True, constrained_layout=True)
    col = ['#257de0', '#f47230', '#00b894', '#ff5ad2', '#8a6de9']
    order = list(camp.observations)
    for a, n in zip(ax[0], names):
        for (k, o), (f, y) in curves.items():
            if k == n:
                cc = col[order.index(o) % len(col)]
                t = np.linspace(0, 1, len(f)) + order.index(o)
                a.plot(t, y, '.', c=cc, alpha=.35)
                a.plot(t, f, c=cc, lw=2, label=o)
        a.axhline(1, c='.6', lw=1)
        a.set_title(n)
        a.set_xticks([])
        a.set_xlabel('time within each observation')
    ax[0, 0].set_ylabel('factor / factor at the reference frame')
    ax[0, 0].legend(frameon=False)
    fig.savefig(path.replace('.csv', '.png'), dpi=110)


def read_factors(path):
    with open(path) as f:
        return {(r['observation'], r['line'], int(r['frame_in_file'])):
                float(r['factor']) for r in csv.DictReader(f)}


def contrast(im, mask):
    """Granulation contrast without the large scales: follows the seeing."""
    from scipy.ndimage import uniform_filter
    im = np.nan_to_num(im).astype('f8')
    return (im / uniform_filter(im, 41))[mask].std()


def seeing(camp, patch):
    """Granulation contrast per scan of the clock line, in percent of the
    reference frame: choose the frames to invert from this table."""
    m = patch.quiet()
    c = camp.cfg['calibration']
    ref, p = c['reference']['observation'], c['quiet']['point']
    f = camp.reference_file

    def at(o, k, s):
        fl, ps = lines_of(camp, o)[k]
        return np.mean([contrast(patch(o, fl, q)[s], m) for q in ps])
    clock = [n for n, l in c['lines'].items() if l['file'] == camp.clock][0]
    r0 = contrast(patch(ref, f, p)[c['reference']['frames'][f]], m)
    r1 = at(ref, clock, c['reference']['frames'][camp.clock])
    rows = []
    for o in camp.observations:
        for cor in align.load(camp, o, camp.clock):
            if cor.ridx < len(patch(o, f, p)):
                rows.append((o, cor.idx, data.hms(cor.time), cor.ridx,
                             round(100 * contrast(patch(o, f, p)[cor.ridx],
                                                  m) / r0),
                             round(100 * at(o, clock, cor.idx) / r1)))
    path = camp.product('calibration', 'seeing.csv')
    with open(path, 'w', newline='') as g:
        w = csv.writer(g)
        w.writerow(['observation', 'frame', 'UT', 'reference_frame',
                    'contrast_continuum_percent',
                    f'contrast_{clock}_percent'])
        w.writerows(rows)
    print('wrote', path)
    return rows


if __name__ == '__main__':
    ap = config.parser(__doc__, frames=False)
    ap.add_argument('what', choices=['measure', 'atlas', 'factors', 'seeing'])
    ap.add_argument('--nproc', type=int, default=24)
    a = ap.parse_args()
    camp = config.Campaign(a.campaign, a.site)
    if a.what == 'measure':
        measure(camp, a.nproc)
    elif a.what == 'atlas':
        for n, v in atlas_ratio(camp, Patch(camp)).items():
            print(f'{n:8s} atlas / observed = {v:7.3f}   anchor in the '
                  f'campaign file: {camp.cfg["calibration"]["lines"][n]["anchor"]}')
    elif a.what == 'factors':
        write_factors(camp, *factors(camp, Patch(camp)))
    else:
        seeing(camp, Patch(camp))
