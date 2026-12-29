# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 0: CRISP cubes on their critical sampling (lambda / 2D).

    python -m preparation.resample campaign.yaml --obs 0900 --line 8542

Reads the original cube (observations.<obs>.raw.<line>, relative to raw_root)
and writes the file named in observations.<obs>.files.<line>. Uses the Fourier
resampling of coupled_stic/tools/fftresize.py. Existing files are not
overwritten.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config, external


def target_shape(ny, nx, wavelength, pixel, aperture=0.97):
    f = wavelength * 1.e-10 / aperture * 206265. * 0.5 / pixel
    return round(ny / f), round(nx / f)


def resample_frame(fr, img, stokes, shape):
    a = fr.fillNaNs(np.asarray(img).astype(np.float32), stokes)
    return fr.f_downscale(a, a.shape[0], a.shape[1], *shape).astype('f4')


def run(camp, obs, line, frames=None, nthreads=8, write=True):
    from astropy.io import fits
    fr = external.load(camp, 'fftresize')
    s = camp.cfg['resampling']
    raw = os.path.join(camp.site_path('raw_root'),
                       camp.observations[obs]['raw'][line])
    out = camp.data_file(obs, line)
    if write and os.path.exists(out):
        raise SystemExit(f'{out} exists, nothing done')
    with fits.open(raw, memmap=True) as h:
        d, c = h[0].data, h['WCSDVARR'].data
        wav = np.float64(h['WCS-TAB'].data[0][0][0, :, 0, 0, 2]) * 10
        nt, ns, nw, ny, nx = d.shape
        shape = target_shape(ny, nx, s['wavelength'][line], s['pixel'])
        frames = range(nt) if frames is None else frames
        dat = np.zeros((len(frames), ns, nw) + shape, 'f4')
        cmap = np.zeros((len(frames), 1, 1) + shape, 'f4')

        def one(job):
            i, t, ss, ww = job
            if ss < 0:
                cmap[i, 0, 0] = resample_frame(fr, c[t].squeeze(), 0, shape)
            else:
                dat[i, ss, ww] = resample_frame(fr, d[t, ss, ww], ss, shape)
        jobs = [(i, t, ss, ww) for i, t in enumerate(frames)
                for ss in range(ns) for ww in range(nw)]
        jobs += [(i, t, -1, 0) for i, t in enumerate(frames)]
        with ThreadPoolExecutor(nthreads) as p:
            list(p.map(one, jobs))
    if write:
        fits.HDUList([fits.PrimaryHDU(dat), fits.ImageHDU(cmap),
                      fits.ImageHDU(wav)]).writeto(out + '.part')
        os.rename(out + '.part', out)
        print('wrote', out, dat.shape)
    return dat, cmap, wav


if __name__ == '__main__':
    ap = config.parser(__doc__, frames=False)
    ap.add_argument('--obs', required=True)
    ap.add_argument('--line', required=True)
    ap.add_argument('--nthreads', type=int, default=8)
    a = ap.parse_args()
    run(config.Campaign(a.campaign, a.site), a.obs, a.line,
        nthreads=a.nthreads)
