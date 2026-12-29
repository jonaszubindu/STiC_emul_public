# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""
Remove the wavelength shift of the instrument's filter from observed spectra.

The central wavelength of a Fabry-Perot filter varies across the detector
(cavity map). In a run dir this is part of the per-pixel instrumental
profiles, inst_*.nc: their centre is displaced from the middle sample. STiC
convolves with these profiles and so accounts for it, but a network that
sees only the spectra takes the shift for a Doppler shift. It then gives
wrong velocities as soon as the same scene falls on another part of the
detector than in its training data (0.02 A at 6302 A is 1 km/s).

Here every spectrum is put on the wavelength scale of a filter without
displacement, I_new(w) = I(w + centre), for the training data and for all
data the network is applied to. The obs files on disk are never changed.
"""

import os
import numpy as np

from . import degradation as dg


def profile_centre(iprof, dw):
    """Centre (first moment) of instrumental profiles (..., n) relative to
    the sample that STiC takes as zero (spectral.cc: n // 2; an even n loses
    its last sample), in the units of dw. Positive: lines appear redder."""
    p = np.asarray(iprof, 'float64')
    if p.shape[-1] % 2 == 0:
        p = p[..., :-1]
    n = p.shape[-1]
    return (p * (np.arange(n) - n // 2)).sum(-1) / p.sum(-1) * dw


def centre_map(run_dir, reg, obs):
    """Filter centre [same unit as obs.wav] at every observed pixel
    (obs.ny, obs.nx) of a region of input.cfg (tiles.parse_regions); zero
    for regions without instrumental profile."""
    out = np.zeros((obs.ny, obs.nx), 'float32')
    if reg['inst'] != 'spectral' or obs.nw < 2:
        return out
    from netCDF4 import Dataset
    with Dataset(os.path.join(run_dir, reg['inst_file'])) as f:
        p = np.ma.filled(f.variables['iprof'][:], np.nan)
    c = profile_centre(p, float(obs.wav[1] - obs.wav[0]))
    if c.ndim == 0:                           # one profile for all pixels
        return out + np.float32(c)
    if not np.isfinite(c).all():
        raise ValueError(f"{reg['inst_file']}: profiles that are empty or "
                         'not finite')
    # profiles are on the model grid; bring the centres to the observed one
    # with the region's own spatial operator
    ny, nx = c.shape
    D = dg.build_region_operator(os.path.join(run_dir, reg['obs_file']),
                                 nx, ny)
    seen = np.asarray(D.sum(axis=1)).ravel() > 0.5
    v = np.where(seen, D @ c.ravel(), c.mean())
    return v.reshape(obs.ny, obs.nx).astype('float32')


def remove(dat, wav, centre):
    """(ny, nx, nw, ns) spectra -> the same without the filter shift.

    centre: (ny, nx). Interpolates with a cubic spline through the observed
    wavelengths (points of the STiC grid that hold data); other points stay
    as they are. Beyond the first / last observed point the end value is
    used."""
    from scipy.interpolate import CubicSpline
    dat = np.asarray(dat, 'float64')
    centre = np.asarray(centre, 'float64')
    if centre.shape != dat.shape[:2]:
        raise ValueError(f'filter centres {centre.shape} do not match the '
                         f'spectra {dat.shape[:2]}')
    x = np.nan_to_num(dat)
    u = np.where(np.abs(x[..., 0]).max(axis=(0, 1)) > 0)[0]
    if u.size < 4 or not np.abs(centre).max() > 0:
        return dat
    w = np.asarray(wav, 'float64')[u]
    c = CubicSpline(w, x[:, :, u], axis=2).c       # (4, interval, ny, nx, ns)
    iy, ix = np.indices(centre.shape)
    out = dat.copy()
    for k in range(u.size):
        at = np.clip(w[k] + centre, w[0], w[-1])
        j = np.clip(np.searchsorted(w, at, side='right') - 1, 0, w.size - 2)
        h = (at - w[j])[..., None]
        q = c[:, j, iy, ix]
        out[:, :, u[k]] = ((q[0] * h + q[1]) * h + q[2]) * h + q[3]
    out[~np.isfinite(dat).all(axis=(2, 3))] = np.nan
    return out
