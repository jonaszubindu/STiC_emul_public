# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""
Explorer without data: display and spectra use the same mapping of the CRISP
pixels as the inversion input; grey scales; requests from other hosts.

  python -m tests.test_explorer
"""

from types import SimpleNamespace

import numpy as np

from explorer import observation, server
from preparation import align


def entry(distortion=0.0):
    """Alignment entry with an area that does not start at 0."""
    ny, nx = 300, 320
    y, x = np.mgrid[:ny, :nx]
    mat = distortion * np.array([np.sin(x / 90.), np.cos(y / 80.)])
    return SimpleNamespace(idx=0, ridx=0, y0=200, y1=500, x0=300, x1=620,
                           shift=(-40.4, -12.2), scl=1., scl_slv=2.6,
                           mat=mat, flip=(False, False), transpose=False)


def test_position():
    """Centres of the CRISP pixels of a box, seen from the reference pixels
    (align.crisp_window), fall on whole CRISP pixels."""
    e = entry()
    box = (300, 400, 420, 540)
    (iy0, iy1, ix0, ix1), lt, _, _ = align.crisp_window(e, box)
    s, x0, y0 = lt[2], lt[4], lt[5]
    for k in (0, 5, iy1 - iy0 - 1):          # centre of cell k, box pixels
        y = box[0] + y0 + s * k - .5
        x = box[2] + x0 + s * k - .5
        r, c = observation.crisp_position(e, np.array([[y]]), np.array([[x]]))
        assert abs(r[0, 0] - (iy0 + k)) < 1e-6, (r, iy0 + k)
        assert abs(c[0, 0] - (ix0 + k)) < 1e-6, (c, ix0 + k)


def test_observed_pixel():
    """The spectrum shown for a model pixel is that of the CRISP pixel at the
    same place in the image."""
    e = entry(1.5)
    box = (300, 400, 420, 540)
    (iy0, iy1, ix0, ix1), lt, mx, my = align.crisp_window(e, box)
    rec = dict(o_dat=np.zeros((iy1 - iy0, ix1 - ix0, 1, 1)), o_lts=[10],
               o_ltargs=np.array(lt, 'f8'), o_ds=np.array([mx, my]))
    for y, x in ((20, 30), (50, 60), (77, 101)):
        r, c = observation.crisp_position(
            e, np.array([[box[0] + y]]), np.array([[box[2] + x]]))
        i, j = server.observed_pixel(rec, 'o', y, x)
        assert abs(r[0, 0] - iy0 - i) <= .51 and abs(c[0, 0] - ix0 - j) <= .51


def test_grey():
    v = np.r_[np.nan, 0., np.linspace(1, 2, 1000)]
    lo, hi = observation.grey(v, 0)
    assert 1 <= lo < 1.01 and 1.99 < hi <= 2
    lo, hi = observation.grey(v - 1.7, 3)
    assert lo == -hi


if __name__ == '__main__':
    for f in (test_position, test_observed_pixel, test_grey):
        f()
        print(f'{f.__name__}: ok')
    print('test_explorer: all passed')
