# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""One observation of a campaign: images of every line on the pixels of the
reference file, and the network input for any box (same code as
preparation.prepare, without files)."""

import csv
import functools
import os

import numpy as np

from emulator import filter_shift
from preparation import align, calibrate, data, external, guess, prepare

MARGIN = 6           # pixels kept free towards the edge of a CRISP image


class Observation:
    def __init__(self, camp, obs):
        self.camp, self.obs = camp, obs
        self.entries = align.load(camp, obs, camp.clock)
        self.windows = camp.windows_of(obs)
        self.fitted = camp.windows_of(obs, fitted_only=True)
        self.network = guess.ckpt_dir(camp, guess.network_for(camp, obs))
        ref = self.cube(camp.reference_file)
        self.shape = ref.dat.shape[-2:]
        # frames: scans of the clock line, then later frames of the reference
        # file (images only), unless another observation covers them
        self.frames = [(int(e.idx), int(e.ridx), float(e.time))
                       for e in self.entries]
        shared = [o for o in camp.observations if o != obs and
                  camp.data_file(o, camp.reference_file) == ref.path]
        if not shared:
            t = data.times(ref.path)
            last = self.entries[-1]
            self.frames += [(None, k, float(t[k]))
                            for k in range(last.ridx + 1, len(t))]
        self.area = self._area()

    def cube(self, file):
        return data.cube(self.camp.data_file(self.obs, file))

    def _area(self):
        """(y0, y1, x0, x1) in which every CRISP scan has data."""
        a = [0, self.shape[0], 0, self.shape[1]]
        files = {self.camp.windows[w]['file'] for w in self.fitted
                 if self.camp.windows[w]['instrument'] == 'crisp'}
        for f in files:
            ny, nx = self.cube(f).dat.shape[-2:]
            for c in align.load(self.camp, self.obs, f):
                s = c.scl_slv / c.scl
                dy, dx = c.shift
                a = [max(a[0], c.y0, c.y0 + dy + MARGIN),
                     min(a[1], c.y1, c.y0 + s * ny + dy - MARGIN),
                     max(a[2], c.x0, c.x0 + dx + MARGIN),
                     min(a[3], c.x1, c.x0 + s * nx + dx - MARGIN)]
        return [int(np.ceil(a[0])), int(a[1]), int(np.ceil(a[2])), int(a[3])]

    def seeing(self):
        """{scan: contrast in percent} if preparation.calibrate seeing ran."""
        p = self.camp.product('calibration', 'seeing.csv')
        if not os.path.exists(p):
            return {}
        with open(p, newline='') as f:
            return {int(r['frame']): float(r['contrast_continuum_percent'])
                    for r in csv.DictReader(f) if r['observation'] == self.obs}

    # ---- images ----------------------------------------------------------- #
    def wavelengths(self, window):
        c = self.cube(self.camp.windows[window]['file'])
        a, b = self.camp.points(self.obs, window)
        return c.wav[a:b]

    def entry(self, window, i):
        """Alignment entry of a CRISP line for frame i, None if there is no
        scan."""
        n = self.frames[i][0]
        if n is None:
            return None
        e = self.entries[n]
        f = self.camp.windows[window]['file']
        return e if f == self.camp.clock else prepare.companion(
            self.camp, self.obs, f, e)

    def _scaling(self, window, t):
        """Calibration of a frame; frames beyond the table use the closest."""
        w = self.camp.windows[window]
        o = calibrate.owner(self.camp, self.obs, w['file'])
        q = {k[2]: v for k, v in prepare._factors(self.camp).items()
             if k[:2] == (o, w['factor'])}
        f = q[min(q, key=lambda k: abs(k - t))]
        return 1000. * f * prepare.intensity_fix(self.camp, self.obs,
                                                 window, t)

    def image(self, window, point, stokes, i, region, step=1):
        """Calibrated image of a region (y0, y1, x0, x1) of reference pixels,
        averaged / sampled over step pixels; None if there is no scan."""
        w = self.camp.windows[window]
        c = self.cube(w['file'])
        k = self.camp.points(self.obs, window)[0] + point
        y0, y1, x0, x1 = region
        ny, nx = (y1 - y0) // step, (x1 - x0) // step
        if w['instrument'] == 'chromis':
            t = self.frames[i][1]
            dy, dx = prepare.pixel_shift(w, t)
            src = c.dat[t, stokes, k]
            out = np.full((ny * step, nx * step), np.nan, 'f4')
            ya, yb = max(y0 + dy, 0), min(y0 + dy + ny * step, src.shape[0])
            xa, xb = max(x0 + dx, 0), min(x0 + dx + nx * step, src.shape[1])
            if yb > ya and xb > xa:
                out[ya - y0 - dy:yb - y0 - dy,
                    xa - x0 - dx:xb - x0 - dx] = src[ya:yb, xa:xb]
            if step > 1:
                out = out.reshape(ny, step, nx, step).mean((1, 3))
        else:
            e = self.entry(window, i)
            if e is None:
                return None
            t = e.idx
            from scipy.ndimage import map_coordinates
            src = np.asarray(prepare._turn(c.dat[t, stokes, k], e), 'f4')
            y, x = np.meshgrid(y0 + (np.arange(ny) + .5) * step - .5,
                               x0 + (np.arange(nx) + .5) * step - .5,
                               indexing='ij')
            out = map_coordinates(np.nan_to_num(src), crisp_position(e, y, x),
                                  order=1, cval=np.nan)
        return out * np.float32(self._scaling(window, t))

    @functools.lru_cache(maxsize=None)
    def limits(self, window, point, stokes):
        """Grey scale for all frames with a scan, so that frames compare."""
        n = len(self.entries)
        v = np.concatenate([self.image(
            window, point, stokes, i, (0, *self.shape[:1], 0, self.shape[1]),
            12).ravel() for i in np.unique(np.linspace(0, n - 1, 6, dtype=int))])
        return grey(v, stokes)

    # ---- network input ---------------------------------------------------- #
    def clip(self, box):
        """Box inside the usable area; ValueError if too little is left."""
        y0, y1, x0, x1 = [int(round(v)) for v in box]
        a = self.area
        y0, y1, x0, x1 = (max(y0, a[0]), min(y1, a[1]),
                          max(x0, a[2]), min(x1, a[3]))
        if y1 - y0 < 8 or x1 - x0 < 8:
            raise ValueError('the box is outside the area covered by all '
                             'lines, or smaller than 8 x 8 pixels')
        return y0, y1, x0, x1

    def record(self, box, i):
        """Arrays in the layout of a label record (emulator.nn_dataset) and
        the largest fraction of pixels without data in one line."""
        e = self.entries[self.frames[i][0]]
        rec = dict(mx0=0, my0=0)
        lost = 0.0
        for w in self.fitted:
            d, _ = prepare.window_profile(self.camp, self.obs, w, box, e,
                                          profiles=False)
            t = f'obs_{w}'
            rec.update({
                f'{t}_dat': d.dat[0], f'{t}_wav': d.wav,
                f'{t}_weights': d.weights.astype('f4'),
                f'{t}_pweights': d.pweights[0].astype('f4'),
                f'{t}_lts': d.lts if d.lts.size else np.array([-1], 'i4'),
                f'{t}_ltargs': d.ltargs, f'{t}_ds': d.ds,
                f'{t}_centre': self.filter_centre(w, d)})
            im = self.image(w, 0, 0, i, box, 2)
            lost = max(lost, float(np.mean(~np.isfinite(im) | (im == 0))))
        return rec, lost

    def filter_centre(self, window, d):
        """Filter centre at the observed pixels, as emulator.filter_shift
        measures it from the inst files."""
        c = self.camp.windows[window]
        if d.wav.size < 2:
            return np.zeros(d.dat.shape[1:3], 'f4')
        w0 = float(np.median(self.cube(c['file']).wav))
        s = d.filter_shift
        g = np.linspace(s.min() - 1e-6, s.max() + 1e-6, 65)
        p = prepare.filter_profiles(self.camp, c['instrument'], w0, c['step'],
                                    g[None])[0]
        m = np.interp(s, g, filter_shift.profile_centre(p, c['step']))
        if not d.lts.size:
            return m.astype('f4')
        lt = external.load(self.camp, 'pycSTiC.ltpy')

        def seen(a):
            return lt.apply_rebin(lt.apply_destretch_dxy(
                np.ascontiguousarray(a, 'f8'), d.ds[0], d.ds[1], nthreads=1),
                d.ltargs, nthreads=1)
        return np.where(seen(np.ones(m.shape)) > 0.5, seen(m),
                        m.mean()).astype('f4')


def crisp_position(e, y, x):
    """(row, column) in the CRISP image of reference pixels (inverse of the
    mapping of align.crisp_window, first order in the distortion)."""
    s = e.scl_slv / e.scl
    iy = np.clip(np.rint(y - e.y0).astype(int), 0, e.mat[0].shape[0] - 1)
    ix = np.clip(np.rint(x - e.x0).astype(int), 0, e.mat[0].shape[1] - 1)
    return ((y - e.y0 - e.mat[0][iy, ix] - e.shift[0] + .5) / s - .5,
            (x - e.x0 - e.mat[1][iy, ix] - e.shift[1] + .5) / s - .5)


def grey(v, stokes):
    v = v[np.isfinite(v) & (v != 0)]
    if not v.size:
        return 0., 1.
    if stokes:
        h = float(np.percentile(np.abs(v), 99.5))
        return -h, h
    return tuple(float(q) for q in np.percentile(v, [0.3, 99.8]))
