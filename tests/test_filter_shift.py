# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.
#
# stic_convolve is a port of the convolution in STiC (spectral.cc) by
# Jaime de la Cruz Rodríguez.
# The MIT license does not extend to STiC itself, see the NOTICE file.

"""
The filter (cavity-map) shift must leave the network input: the same Sun,
seen through two parts of the detector, has to give the same input. The
spectra are made with a port of STiC's convolution (spectral.cc), which also
fixes the sign. No data needed.

  python -m tests.test_filter_shift
"""

import os
import tempfile
import numpy as np
from netCDF4 import Dataset

from emulator import tiles, filter_shift, nn_dataset as nd

rng = np.random.default_rng(3)
NY, NX, NW, DW = 24, 20, 61, 0.02
wav = 6301.9 + np.arange(NW) * DW
NT = 21                                         # samples of the filter profile
OBS = np.arange(10, 51, 2)                      # observed wavelengths (0.04 A)


def stic_convolve(spec, psf):
    """Port of spectral::init / degrade_one for one spectrum."""
    n1, n = psf.size, spec.size
    if n1 % 2 == 0:
        n1 -= 1
    npad = n + n1
    p = np.zeros(npad)
    p[:n1] = psf[:n1] / psf[:n1].sum()
    p = np.roll(p, -(n1 // 2))
    d = np.empty(npad)
    d[:n] = spec
    d[n:n + n1 // 2] = spec[-1]
    d[n + n1 // 2:] = spec[0]
    return np.fft.irfft(np.fft.rfft(d) * np.fft.rfft(p), npad)[:n]


def sun():
    """Smooth random line profiles (I, Q, U, V)."""
    v = 0.03 * rng.standard_normal((NY, NX, 1))
    x = (wav - 6302.49 - v) / 0.07
    i = 1 - 0.6 * np.exp(-x ** 2)
    s = np.zeros((NY, NX, NW, 4))
    s[..., 0] = i
    s[..., 1] = 0.02 * (1 - 2 * x ** 2) * np.exp(-x ** 2)
    s[..., 2] = -0.5 * s[..., 1]
    s[..., 3] = 0.1 * x * np.exp(-x ** 2)
    return s


def write_run(root, truth, centre):
    """Run dir with a fine region seen through filters displaced by centre."""
    os.makedirs(root)
    t = (np.arange(NT) - NT // 2) * DW
    prof = np.exp(-((t - centre[..., None]) / 0.05) ** 2)
    dat = np.zeros_like(truth)
    for y in range(NY):
        for x in range(NX):
            for s in range(4):
                dat[y, x, OBS, s] = stic_convolve(truth[y, x, :, s],
                                                  prof[y, x])[OBS]
    o = tiles.CoupledObs()
    o.nt, o.ny, o.nx, o.nw, o.ns = 1, NY, NX, NW, 4
    o.dat, o.wav = dat[None], wav
    o.weights = np.full((NW, 4), 1e32)
    o.weights[OBS[1:-1]] = 1e-2                  # outer points: data, not used
    o.pweights = np.ones((1, NY, NX))
    o.psf, o.lts = np.zeros((0, 0)), np.array([-1], 'int32')
    o.ltargs, o.ds = np.array([-1.0]), np.zeros((0, 0, 0))
    o.write(os.path.join(root, 'obs_6302.nc'))
    with Dataset(os.path.join(root, 'inst_6302.nc'), 'w') as f:
        for n, k in (('y', NY), ('x', NX), ('wav', NT)):
            f.createDimension(n, k)
        f.createVariable('iprof', 'f8', ('y', 'x', 'wav'))[:] = prof
    with open(os.path.join(root, 'input.cfg'), 'w') as f:
        f.write(f'region = {wav[0]}, {DW}, {NW}, 1.0, spectral, '
                'inst_6302.nc, obs_6302.nc\n')


truth = sun()
grad = np.linspace(-0.02, 0.02, NX)[None] * np.ones((NY, 1))
stats = {'obs_6302': (np.zeros(4 * (OBS.size - 2), 'float32'),
                      np.ones(4 * (OBS.size - 2), 'float32'))}
with tempfile.TemporaryDirectory() as tmp:
    img = {}
    for name, c in (('ref', 0 * grad), ('a', grad), ('b', grad[:, ::-1] + .01)):
        rd = os.path.join(tmp, name)
        write_run(rd, truth, c)
        reg = tiles.parse_regions(open(os.path.join(rd, 'input.cfg')).read())[0]
        m = filter_shift.centre_map(
            rd, reg, tiles.CoupledObs(os.path.join(rd, 'obs_6302.nc')))
        assert np.abs(m - c).max() < 1e-4, 'filter centre'
        for fix in (False, True):
            s, _ = nd.rundir_to_sample(rd, stats, remove_shift=fix)
            img[name, fix] = s['regions']['obs_6302']['img'][:-1]

for name in ('a', 'b'):
    before = np.abs(img[name, False] - img['ref', False]).max()
    after = np.abs(img[name, True] - img['ref', True]).max()
    print(f'detector position {name}: largest input difference '
          f'{before:.4f} -> {after:.4f}')
    assert after < 0.05 * before, 'filter shift not removed'
# without displacement nothing may change at all
assert np.array_equal(img['ref', True], img['ref', False])

# even profile length: STiC drops the last sample
p = np.zeros(20)
p[9] = 1.0
assert filter_shift.profile_centre(p, 1.0) == 0.0

# old checkpoints (no flag) keep their input; new ones say so
class Enc(dict):
    files = property(lambda s: list(s))
assert not nd.filter_shift_removed(Enc())
assert nd.filter_shift_removed(Enc(filter_shift_removed=np.array(True)))

# label records without filter centres must not be used silently
try:
    nd.record_channels(Enc(obs_6302_dat=truth), 'obs_6302', remove_shift=True)
except ValueError as e:
    assert 'add_filter_centres' in str(e)
else:
    raise AssertionError('record without filter centres accepted')
print('filter shift: all checks passed')
