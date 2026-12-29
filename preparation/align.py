# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 1: align the CRISP lines to the reference file (CHROMIS Ca II K).

    python -m preparation.align campaign.yaml --obs 0900 --line 8542
    python -m preparation.align campaign.yaml --obs 0900 --line 8542 \\
        --frames 0 14 --check check.png        # try some frames, write no file

Every CRISP scan is paired with the reference frame closest in time; scale and
rotation are fixed (campaign file), the shift and a distortion grid are
measured. The CRISP data stay on their own pixels: the result says how the
reference pixels map onto them, which is what coupled STiC needs.

Output: alignment/<obs>_<line>.pickle, a list with one entry per scan
(idx, ridx, time, time_ref, shift, scl_slv, grid, mat, x0..y1), the format of
coupled_stic/tools/map_cubes_adur.py. The correlation printed for every frame
is that of the reference image, brought to the CRISP pixels, with the CRISP
image.
"""

import functools
import os
import pickle
import sys

import numpy as np

from . import config, data, external


def settings(camp, obs, line):
    """General settings of the line, overridden by those of the observation."""
    s = dict(camp.cfg['alignment'][line])
    s.update((camp.observations[obs].get('alignment') or {}).get(line) or {})
    return s


def _image(camp, obs, spec):
    """spec: {file: name, point: wavelength index}"""
    c = data.cube(camp.data_file(obs, spec['file']))
    return lambda t: data.fill(c.dat[t, 0, spec['point']])


def pair_times(camp, obs, line):
    """Times of the reference frames and of the scans, and the closest
    reference frame of every scan."""
    f = camp.observations[obs]
    ref = data.times(camp.data_file(obs, camp.reference_file))
    tf = f['times'][line]
    paths = [os.path.join(camp.site_path(k), tf)
             for k in ('data_root', 'raw_root')]
    slv = data.times(([p for p in paths if os.path.exists(p)] or paths)[0])
    return ref, slv, np.array([np.argmin(np.abs(ref - t)) for t in slv])


def compute(camp, obs, line, frames=None, nthreads=8):
    mc = external.load(camp, 'map_cubes_adur')
    s = settings(camp, obs, line)
    tref, tslv, near = pair_times(camp, obs, line)
    frames = np.arange(tslv.size) if frames is None else np.asarray(frames)
    ref, slv = _image(camp, obs, s['reference']), _image(camp, obs, s['image'])
    n = np.arange(frames.size, dtype='f8')       # pairs are made here already
    pix = camp.cfg['resampling']['reference_pixel']
    cor, _ = mc.compute_corrections_cubes(
        np.array([ref(near[t]) for t in frames]),
        np.array([slv(t) for t in frames]), None, n, n,
        clips=s['clips'], tiles=s['tiles'], order=1, nthreads=nthreads,
        idang=np.zeros(n.size) + s['rotation'],
        dscal=s['wavelength'] * 1.e-10 / 0.97 * 206265. * 0.5 / pix
        * s['scale'],
        slave_time_ref=True, align_clip=list(s['area']), set_clock=None,
        transpose=False, t0=0, t1=-1, init_shifts=list(s['start_shift']))
    for c, t in zip(cor, frames):
        c.idx, c.ridx = int(t), int(near[t])
        c.time, c.time_ref = tslv[t], tref[near[t]]
    return cor


@functools.lru_cache(maxsize=None)
def load(camp, obs, line):
    """Alignment of a line: list with one entry per scan."""
    external.load(camp, 'map_cubes_adur')            # class of the entries
    path = camp.alignment_file(obs, line)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path}: run preparation.align for {obs} '
                                f'{line} first')
    with open(path, 'rb') as f:
        return pickle.load(f)


def crisp_window(cor, box):
    """CRISP pixels inside a box of reference pixels.

    Returns (iy0, iy1, ix0, ix1) in the CRISP image and the rebinning
    arguments of coupled STiC (13 numbers without the distortion matrices)."""
    y0, y1, x0, x1 = box
    s = cor.scl_slv / cor.scl
    dy, dx = cor.shift
    xx0, xx1 = max(cor.x0, x0), min(cor.x1, x1)
    yy0, yy1 = max(cor.y0, y0), min(cor.y1, y1)
    ax, ay = xx0 - cor.x0, yy0 - cor.y0
    xl, xh = (-dx + ax) / s, (-dx - 1 + xx1 - xx0 + ax) / s
    yl, yh = (-dy + ay) / s, (-dy - 1 + ay + yy1 - yy0) / s
    ixl, ixh = round(np.ceil(xl)), round(np.floor(xh))
    iyl, iyh = round(np.ceil(yl)), round(np.floor(yh))
    ds = 0.5
    lt = [round(ixh - ixl), round(iyh - iyl), s, s,
          (ixl - xl) * s + ds * s, (iyl - yl) * s + ds * s,
          xx1 - xx0, yy1 - yy0, 1.0, 1.0, ds, ds]
    cut = np.s_[ay:ay + yy1 - yy0, ax:ax + xx1 - xx0]
    maty = np.ascontiguousarray(cor.mat[0][cut])
    matx = np.ascontiguousarray(cor.mat[1][cut])
    return (iyl, iyh, ixl, ixh), lt, matx, maty


def check(camp, obs, line, cor, nthreads=8):
    """Reference image on the CRISP pixels, CRISP image, correlation."""
    from scipy.ndimage import gaussian_filter
    lt = external.load(camp, 'pycSTiC.ltpy')
    s = settings(camp, obs, line)
    a = _image(camp, obs, s['reference'])(cor.ridx)
    b = _image(camp, obs, s['image'])(cor.idx)
    box = (cor.y0, cor.y1, cor.x0, cor.x1)
    (i0, i1, j0, j1), arg, mx, my = crisp_window(cor, box)
    a = np.ascontiguousarray(a[box[0]:box[1], box[2]:box[3]])
    a = lt.apply_rebin(lt.apply_destretch_dxy(a, mx, my, nthreads=nthreads),
                       arg, nthreads=nthreads)
    b = b[max(i0, 0):i1, max(j0, 0):j1]
    a = a[max(-i0, 0):, max(-j0, 0):][:b.shape[0], :b.shape[1]]
    b = b[:a.shape[0], :a.shape[1]]
    m = max(a.shape) // 12
    cut = np.s_[m:-m, m:-m]
    u, v = [(q - gaussian_filter(q, 15))[cut] for q in (a, b)]
    return a, b, float(np.corrcoef(u.ravel(), v.ravel())[0, 1])


def _worker(job):
    camp, obs, line, frames, nthreads = job
    with external.quiet():
        cor = compute(camp, obs, line, frames, nthreads)
        r = [check(camp, obs, line, c, nthreads)[2] for c in cor]
    return list(zip(cor, r))


def figure(camp, obs, line, cor, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(cor), 2, figsize=(13, 6.6 * len(cor)),
                           squeeze=False, constrained_layout=True)
    for q, c in zip(ax, cor):
        with external.quiet():
            a, b, r = check(camp, obs, line, c)
        n = min(300, *b.shape)
        y, x = (b.shape[0] - n) // 2, (b.shape[1] - n) // 2
        for p, im, t in ((q[0], a, f'reference frame {c.ridx} on CRISP pixels'),
                         (q[1], b, f'{line} scan {c.idx}, correlation {r:.3f}')):
            im = im[y:y + n, x:x + n]
            p.imshow(im, origin='lower', cmap='gray',
                     vmin=np.percentile(im, .5), vmax=np.percentile(im, 99.5))
            p.set_title(t)
    fig.savefig(path, dpi=80)
    print('wrote', path)


if __name__ == '__main__':
    ap = config.parser(__doc__, frames=False)
    ap.add_argument('--obs', required=True)
    ap.add_argument('--line', required=True)
    ap.add_argument('--frames', nargs='+', type=int,
                    help='only these scans; no alignment file is written')
    ap.add_argument('--check', help='write a comparison figure to this file')
    ap.add_argument('--nproc', type=int, default=4)
    ap.add_argument('--nthreads', type=int, default=7)
    a = ap.parse_args()
    camp = config.Campaign(a.campaign, a.site)
    out = camp.alignment_file(a.obs, a.line)
    if a.frames is None and os.path.exists(out):
        sys.exit(f'{out} exists, nothing done')
    from multiprocessing import Pool
    external.load(camp, 'map_cubes_adur')   # needed to receive the results
    todo = a.frames
    if todo is None:
        todo = list(range(pair_times(camp, a.obs, a.line)[1].size))
    parts = [(camp, a.obs, a.line, todo[k::a.nproc], a.nthreads)
             for k in range(a.nproc) if todo[k::a.nproc]]
    with Pool(len(parts)) as p:
        res = sorted(sum(p.map(_worker, parts), []), key=lambda r: r[0].idx)
    for c, r in res:
        print(f'{a.obs} {a.line} scan {c.idx:3d}  reference frame {c.ridx:3d}'
              f' ({c.time_ref - c.time:+5.1f} s)  shift y {c.shift[0]:7.2f} '
              f'x {c.shift[1]:7.2f}  distortion rms {c.grid.std():.2f}  '
              f'correlation {r:.3f}')
    if a.frames is None:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + '.part', 'wb') as f:
            pickle.dump([c for c, _ in res], f)
        os.rename(out + '.part', out)
        print('wrote', out)
    if a.check:
        k = res if len(res) < 4 else [res[0], res[len(res) // 2], res[-1]]
        figure(camp, a.obs, a.line, [c for c, _ in k], a.check)
