# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Reading the observed cubes: (time, stokes, wavelength, y, x)."""

import functools

import numpy as np


class Cube:
    """A SOLARNET cube, or a CRISP cube written by preparation.resample
    (images, filter shift, wavelengths in the first three extensions)."""

    def __init__(self, path):
        from astropy.io import fits
        self.path = path
        self.io = fits.open(path, memmap=True, ignore_missing_end=True)
        self.dat = self.io[0].data
        names = [h.name for h in self.io]
        self.wav = self.cmap = None
        if 'WCS-TAB' in names:
            q = self.io['WCS-TAB'].data[0][0]
            if q.ndim == 5:                  # wideband cubes have no table
                self.wav = np.float64(q[0, :, 0, 0, 2]) * 10.
            if 'WCSDVARR' in names:
                self.cmap = self.io['WCSDVARR'].data
        elif len(self.io) > 2:
            self.wav = np.float64(self.io[2].data)
            self.cmap = self.io[1].data

    @property
    def nt(self):
        return self.dat.shape[0]


@functools.lru_cache(maxsize=None)
def cube(path):
    return Cube(path)


def times(path):
    """Mean time of every frame, seconds since midnight UT."""
    from astropy.io import fits
    with fits.open(path, memmap=True, ignore_missing_end=True) as h:
        q = np.asarray(h['WCS-TAB'].data[0][0])
    return q[..., -1].reshape(q.shape[0], -1).mean(1)


def fill(a):
    """Missing pixels -> median of the image."""
    a = np.asarray(a, dtype='f8')
    return np.nan_to_num(a, nan=np.nanmedian(a))


def hms(s):
    return f'{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:04.1f}'
