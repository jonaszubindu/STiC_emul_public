# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 3 (prepInv): the data to invert, one folder per box and frame.

    python -m preparation.prepare campaign.yaml --box box1 --obs 0800 --frames 10

Frames are scans of the clock line (8542). Every folder data/<box>/<obs>_t=NNN/
gets, per window, obs_<window>.nc (calibrated profiles, noise, and for CRISP
the mapping from the model pixels) and inst_<window>.nc (filter profile of
every pixel, including the cavity map), a simple starting model and info.txt
with scan numbers, factors and the region lines for input.cfg.
Existing folders are never overwritten.
"""

import functools
import os
import shutil
import sys
import traceback

import numpy as np

from . import align, calibrate, config, data, external

NOT_USED = 1.e32          # noise value of wavelengths that are not fitted


# --------------------------------------------------------------------------- #
# pieces
# --------------------------------------------------------------------------- #

def fine_grid(wav, dw, extra=4):
    """Regular wavelength grid of the synthesis and the index on it of every
    observed wavelength."""
    wav = np.asarray(wav, dtype='f8')
    if wav.size == 1:
        return np.array([wav[0]]), np.array([0])
    n = round((wav[-1] - wav[0]) / dw) + 1 + 2 * extra
    g = np.arange(n, dtype='f8') * dw + wav[0] - extra * dw
    return g, np.array([np.argmin(np.abs(g - w)) for w in wav])


@functools.lru_cache(maxsize=None)
def _crisp(camp, w0):
    return external.load(camp, 'pyFPI').CRISP(w0, version=1, nrays_lr=11,
                                              nrays_hr=11)


def filter_profile(camp, instrument, w0, dw):
    """Transmission at the distances dw [A] from the filter centre."""
    dw = np.asarray(dw, dtype='f8')
    if instrument == 'chromis':
        return external.load(camp, 'chromis').dual_fpi(dw + w0, w0=w0)
    return _crisp(camp, w0).dual_fpi_full_complex(dw.ravel(),
                                                  erh=-0.008).reshape(dw.shape)


def profile_width(camp, instrument, w0):
    """Width of the tabulated filter profile [A]."""
    if instrument == 'chromis':
        return 6.5 * 0.130
    return 8.0 * _crisp(camp, w0).getFWHM(2)


def filter_profiles(camp, instrument, w0, dw, shift):
    """(ny, nx, n) profiles for a map of filter shifts [A]."""
    n = int(profile_width(camp, instrument, w0) / dw)
    n -= n // 2 * 2 == n
    tw = (np.arange(n, dtype='f8') - n // 2) * dw
    out = np.zeros(shift.shape + (n,),
                   dtype='f8' if instrument == 'chromis' else 'f4')
    for k in range(n):
        if instrument == 'chromis':
            out[..., k] = external.load(camp, 'chromis').dual_fpi(
                tw[k] + w0 + shift, w0=w0)
        else:
            out[..., k] = filter_profile(camp, instrument, w0, tw[k] + shift)
    return out


def intensity_fix(camp, obs, window, frame):
    """Known jumps of the raw intensity (campaign file, intensity_fixes)."""
    f = 1.0
    for x in camp.observations[obs].get('intensity_fixes') or []:
        if x['window'] == window and frame >= x['from_frame']:
            f *= x['factor']
    return f


def noise(camp, window):
    """Noise of Stokes I. noise_fraction: relative to the mean calibrated
    intensity of the middle frame of the reference observation, so that all
    observations get the same weights."""
    w = camp.windows[window]
    if 'noise' in w:
        return float(w['noise'])
    c = camp.cfg['calibration']
    ref = c['reference']['observation']
    d = data.cube(camp.data_file(ref, w['file'])).dat
    a, b = camp.points(ref, window)
    m = np.mean([np.nanmean(d[d.shape[0] // 2, 0, k].astype('f8'))
                 for k in range(a, b or d.shape[2])]) * 1000.
    return (w['noise_fraction'] * m
            * factor(camp, ref, window, c['reference']['frames'][w['file']]))


@functools.lru_cache(maxsize=None)
def _factors(camp):
    return calibrate.read_factors(camp.factors_file())


def factor(camp, obs, window, frame):
    w = camp.windows[window]
    k = (calibrate.owner(camp, obs, w['file']), w['factor'], int(frame))
    try:
        return _factors(camp)[k]
    except KeyError:
        raise KeyError(f'no calibration factor for observation {k[0]}, line '
                       f'{k[1]}, frame {k[2]} in {camp.factors_file()}')


def companion(camp, obs, file, entry):
    """Scan of another CRISP line that belongs to a scan of the clock line: the
    closest in time; of two equally close ones the later."""
    c = align.load(camp, obs, file)
    return min(c, key=lambda k: (round(abs(k.time - entry.time) / 2.),
                                 -k.time, abs(k.ridx - entry.ridx)))


# --------------------------------------------------------------------------- #
# one window
# --------------------------------------------------------------------------- #

def _box_pixels(raw, cut):
    """Pixels of a box; missing ones -> median of the whole image."""
    a = np.asarray(raw[cut], dtype='f8')
    if np.isfinite(a).all():
        return a
    return np.nan_to_num(a, nan=np.nanmedian(np.asarray(raw, dtype='f8')))


def window_profile(camp, obs, window, box, entry, profiles=True):
    """Profile object of coupled STiC for one window, plus facts for info.txt.
    entry: alignment entry of the clock line that defines the frame.
    profiles=False: without the filter profile of every pixel (d.tr), only the
    filter shifts [A] on the model pixels (d.filter_shift)."""
    sp = external.load(camp, 'pycSTiC.coupled_stic')
    w = camp.windows[window]
    c = data.cube(camp.data_file(obs, w['file']))
    a, b = camp.points(obs, window)
    b = c.dat.shape[2] if b is None else b
    wav, idx = fine_grid(c.wav[a:b], w['step'])
    w0 = float(np.median(c.wav))
    ns = c.dat.shape[1]
    y0, y1, x0, x1 = box

    if w['instrument'] == 'chromis':
        t = entry.ridx
        fac = factor(camp, obs, window, t)
        dy, dx = pixel_shift(w, t)
        cut = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        d = sp.profile(nt=1, ny=y1 - y0, nx=x1 - x0, ns=4, nw=len(wav))
        fix = intensity_fix(camp, obs, window, t)
        for k, i in enumerate(idx):
            for s in range(ns):
                d.dat[0, :, :, i, s] = (_box_pixels(c.dat[t, s, a + k], cut)
                                        * 1000. * fac * fix)
        m = c.cmap[t]
        shift = np.nan_to_num(m.squeeze()[cut], nan=np.nanmean(m)) * 10.
        info = f'frame {t}, factor {fac}'
        if fix != 1.0:
            info += f' x {fix}'
        if dy or dx:
            info += f', pixel shift y {dy} x {dx}'
    else:
        cor = entry if w['file'] == camp.clock else companion(
            camp, obs, w['file'], entry)
        t = cor.idx
        fac = factor(camp, obs, window, t)
        (iy0, iy1, ix0, ix1), lt, matx, maty = align.crisp_window(cor, box)
        cut = np.s_[iy0:iy1, ix0:ix1]
        d = sp.profile(nt=1, ny=iy1 - iy0, nx=ix1 - ix0, ns=ns, nw=len(wav))
        fix = intensity_fix(camp, obs, window, t)
        for k, i in enumerate(idx):
            for s in range(ns):
                raw = _turn(c.dat[t, s, a + k], cor)
                d.dat[0, :, :, i, s] = (_box_pixels(raw, cut)
                                        * 1000. * fac * fix)
        d.add_linear_transformation(10, list(lt) + [matx] + [maty])
        m = c.cmap[t].squeeze()
        me = np.nanmean(m)
        m = _turn(np.nan_to_num(m, nan=me) - me, cor)
        m = np.ascontiguousarray(m[cut].astype('f8'))
        # the filter profiles are applied on the model pixels
        shift = external.load(camp, 'pyImtools').congrid2(
            m, y1 - y0, x1 - x0) * 10.
        info = f'scan {t} at {data.hms(cor.time)} UT, factor {fac}'
        _pixel_weights(camp, d, (y1 - y0, x1 - x0))

    d.wav[:] = wav
    d.weights[:] = NOT_USED
    sig = noise(camp, window)
    for s in range(ns):
        d.weights[idx, s] = sig / w['stokes_weights'][s]
    for ws in w.get('skip') or []:
        k = np.argmin(np.abs(d.wav - ws))
        if abs(d.wav[k] - ws) < 0.01:
            d.weights[k, :] = NOT_USED
    d.tr, d.filter_shift = None, shift
    if len(wav) > 1 and profiles:
        d.tr = filter_profiles(camp, w['instrument'], w0, w['step'], shift)
    return d, info


def pixel_shift(w, frame):
    """Offset of a second CHROMIS camera to the reference pixels, tabulated as
    [frame, dy, dx]."""
    s = w.get('pixel_shift')
    if not s:
        return 0, 0
    s = np.asarray(s, dtype='f8')
    return tuple(int(np.rint(np.interp(frame, s[:, 0], s[:, k])))
                 for k in (1, 2))


def _turn(a, cor):
    if cor.transpose:
        a = a.T
    if cor.flip[0]:
        a = a[::-1, :]
    if cor.flip[1]:
        a = a[:, ::-1]
    return a


def _pixel_weights(camp, d, shape):
    """CRISP pixels that the box does not cover completely get weight 0."""
    lt = external.load(camp, 'pycSTiC.ltpy')
    c = lt.apply_rebin(lt.apply_destretch_dxy(np.ones(shape), d.ds[0], d.ds[1],
                                              nthreads=1), d.ltargs, nthreads=1)
    c[c < 0.9999] = 0.
    d.pweights = d.pweights * 0. + c[None, :, :]


def region_line(window, wav):
    """Line for input.cfg."""
    n = len(wav)
    if n == 1:
        return (f'region = {wav[0]:12.7f}, 0.0000000,   1, 1.0,     none,'
                f'         none, obs_{window}.nc')
    return (f'region = {wav[0]:12.7f}, {wav[1] - wav[0]:.7f}, {n:3d}, 1.0, '
            f'spectral, inst_{window}.nc, obs_{window}.nc')


def write_inst(path, tr):
    from netCDF4 import Dataset
    with Dataset(path, 'w', format='NETCDF4') as f:
        for n, k in zip(('y', 'x', 'wav'), tr.shape):
            f.createDimension(n, k)
        f.createVariable('iprof', 'f8', ('y', 'x', 'wav'))[:] = tr


def starting_model(camp, ny, nx, path):
    """Simple smooth atmosphere (campaign file, starting_model). Only a start
    when there is no better guess (step 4)."""
    from emulator import stic_io
    s = camp.cfg['starting_model']
    a, b, d = s['log_tau']
    n = round((b - a) / d) + 1
    tau = np.arange(n, dtype='f8') / (n - 1.) * (b - a) + a
    m = stic_io.Model(nt=1, ny=ny, nx=nx, ndep=n)
    m.ltau[:] = tau
    m.temp[:] = np.interp(tau, s['temperature']['log_tau'],
                          s['temperature']['K'])
    for v, k in (('pgas', 'pgas'), ('vturb', 'vturb'), ('vlos', 'vlos'),
                 ('Bln', 'blong'), ('Bho', 'bhor')):
        getattr(m, v)[:] = float(s[k])
    m.azi[:] = s['azimuth_deg'] * np.pi / 180.
    m.write(path)


# --------------------------------------------------------------------------- #
# one folder
# --------------------------------------------------------------------------- #

def one(job):
    camp, box, obs, n = job
    final = camp.data_dir(box, obs, n)
    if os.path.exists(final):
        return final, 'exists, skipped'
    part = final + '.part'
    try:
        entry = align.load(camp, obs, camp.clock)[n]
        b = camp.box(box, obs)
        shutil.rmtree(part, ignore_errors=True)
        os.makedirs(part)
        info = [f'observation {obs}, {box}: y {b[0]}-{b[1]}, x {b[2]}-{b[3]} '
                f'({camp.reference_file} pixels)']
        reg = []
        with external.quiet():
            for w in camp.windows_of(obs):
                d, txt = window_profile(camp, obs, w, b, entry)
                d.write(os.path.join(part, f'obs_{w}.nc'))
                if d.tr is not None:
                    write_inst(os.path.join(part, f'inst_{w}.nc'), d.tr)
                info.append(f'{w}: {txt}')
                fit = camp.windows[w].get('fit', True)
                reg.append(('' if fit else '# not fitted: ')
                           + region_line(w, d.wav))
        os.symlink(os.path.join('..', '..', model_name(b)),
                   os.path.join(part, 'modelin_01s1.nc'))
        with open(os.path.join(part, 'info.txt'), 'w') as f:
            f.write('\n'.join(info + [''] + reg) + '\n')
        os.rename(part, final)
        return final, 'ok'
    except Exception:
        return final, 'FAILED\n' + traceback.format_exc()


def model_name(b):
    return f'modelin_01s1_{b[1] - b[0]}x{b[3] - b[2]}.nc'


def run(camp, boxes, observations, frames=None, nproc=8):
    from multiprocessing import get_context
    jobs = []
    for o in observations:
        n = len(align.load(camp, o, camp.clock))      # shared by the workers
        for w in camp.windows_of(o):
            f = camp.windows[w]
            if f['instrument'] == 'crisp':
                align.load(camp, o, f['file'])
        if frames is not None and max(frames) >= n:
            print(f'{o}: only frames 0 to {n - 1} exist, others are left out')
        for b in boxes:
            bb = camp.box(b, o)
            p = camp.product('data', model_name(bb))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not os.path.exists(p):
                starting_model(camp, bb[1] - bb[0], bb[3] - bb[2], p + '.part')
                os.replace(p + '.part', p)
            jobs += [(camp, b, o, t) for t in (range(n) if frames is None
                                               else frames) if t < n]
    with get_context('fork').Pool(min(nproc, max(len(jobs), 1))) as p:
        res = p.map(one, jobs, 1)
    for f, s in res:
        if s != 'ok':
            print(f, s)
    print(f'{sum(s == "ok" for _, s in res)} of {len(res)} datasets written')
    return res


if __name__ == '__main__':
    ap = config.parser(__doc__)
    ap.add_argument('--box', nargs='+', help='default: all boxes')
    ap.add_argument('--nproc', type=int, default=8)
    a = ap.parse_args()
    camp = config.Campaign(a.campaign, a.site)
    r = run(camp, a.box or list(camp.cfg['boxes']),
            config.selected(camp, a.obs), a.frames, a.nproc)
    sys.exit(any(s.startswith('FAILED') for _, s in r))
