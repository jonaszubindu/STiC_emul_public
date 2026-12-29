# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""
Preparation steps without data and without coupled STiC: campaign file, box and
frame bookkeeping, input.cfg, the mapping of CRISP pixels, label copies.

  python -m tests.test_preparation
"""

import os
import re
import tempfile
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset

from emulator import tiles
from preparation import (align, calibrate, config, make_runs, prepare,
                         resample, runcfg, training)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMPAIGN = os.path.join(HERE, 'preparation', 'campaigns', 'example.yaml')

SITE = '''
preparation:
  coupled_stic: /none
  data_root: /data
  raw_root: /raw
  work_root: {0}
  products: {{factors_file: {0}/f.csv, alignment_files: {{"0800_8542": /old/a.pickle}}}}
  cluster:
    partition: p
    time: 1-00:00:00
    nodes: 2
    ntasks: 8
    stic_binary: /x/STiC.x
    shared_files: /x
    activate: |
      source a
      activate b
'''


def campaign(tmp):
    site = os.path.join(tmp, 'site.yaml')
    with open(site, 'w') as f:
        f.write(SITE.format(tmp))
    return config.Campaign(CAMPAIGN, site)


def test_campaign(c, tmp):
    assert c.box('box1', '0800') == (1000, 1200, 1100, 1300)
    assert c.box('box1', '0810') == c.box('box1', '0800')
    assert c.box('box1', '0900') == (1012, 1212, 1301, 1501)
    c.cfg['boxes']['new'] = {'0800': [100, 300, 200, 400]}
    assert c.box('new', '0900') == (110, 310, 400, 600)      # from the offset
    assert c.windows_of('0810') == ['3934', '3999', '8542', '4846']
    assert c.windows_of('0900', True) == ['3934', '3999', '6302', '8542']
    assert c.points('0810', '8542') == (2, 19)
    assert c.points('0800', '8542') == (0, None)
    assert c.alignment_file('0800', '8542') == '/old/a.pickle'
    assert c.alignment_file('0900', '8542').startswith(tmp)
    assert config.parse_run('box1/0800_t=010') == ('box1', '0800', 10)
    assert calibrate.owner(c, '0810', '3950') == '0800'      # shared cube
    assert calibrate.owner(c, '0810', '8542') == '0810'
    with open(c.factors_file(), 'w') as f:
        f.write('observation,line,frame_in_file,factor\n0800,CaK,12,2.5\n')
    assert prepare.factor(c, '0810', '3934', 12) == 2.5
    try:
        prepare.factor(c, '0800', '3934', 13)
    except KeyError as e:
        assert 'frame 13' in str(e)
    else:
        raise AssertionError('missing factor not reported')
    assert prepare.intensity_fix(c, '0900', '3999', 39) == 1.0
    assert prepare.intensity_fix(c, '0900', '3999', 40) == 0.5
    assert prepare.pixel_shift(c.windows['4846'], 20) == (-5, -21)


def test_grid():
    w = np.array([1.0, 1.04, 1.10, 1.20])
    g, i = prepare.fine_grid(w, 0.02)
    assert np.allclose(g[i], w) and np.allclose(np.diff(g), 0.02)
    assert i[0] == 4 and g.size - 1 - i[-1] == 4
    # critical sampling of the CRISP images
    assert resample.target_shape(2024, 2010, 6302.5, 0.044) == (1329, 1320)
    assert resample.target_shape(2023, 2008, 8542.1, 0.044) == (980, 973)


def test_crisp_window():
    """Centres of the selected CRISP pixels must lie where the rebinning
    arguments put them, for any box."""
    ny, nx = 400, 420
    cor = SimpleNamespace(scl=1, scl_slv=2.5, shift=(-9.3, -4.7), x0=50,
                          x1=50 + nx, y0=20, y1=20 + ny, idx=0, ridx=0,
                          flip=(False, False), transpose=False,
                          mat=(np.zeros((ny, nx)), np.zeros((ny, nx))))
    for box in ((120, 320, 150, 330), (121, 300, 153, 351)):
        (i0, i1, j0, j1), lt, mx, my = align.crisp_window(cor, box)
        assert lt[0] == j1 - j0 and lt[1] == i1 - i0
        assert mx.shape == (box[1] - box[0], box[3] - box[2])
        for first, off, sh, lo, org in ((i0, lt[5], cor.shift[0], box[0],
                                         cor.y0),
                                        (j0, lt[4], cor.shift[1], box[2],
                                         cor.x0)):
            # reference pixel (in the box) at which the first CRISP pixel sits
            want = first * 2.5 + sh - (lo - org)
            assert abs((off - 0.5 * 2.5) - want) < 1e-9
            assert 0 <= want < 2.5


def test_cfg(c, tmp):
    d = os.path.join(tmp, 'obs')
    os.makedirs(d)
    for w, (w0, dw, n) in {'3934': (3931.7175219, .0325, 125),
                           '3999': (3999., 0, 1), '6302': (6302.1, .02, 33),
                           '8542': (8540.7, .05, 73)}.items():
        with Dataset(os.path.join(d, f'obs_{w}.nc'), 'w') as f:
            f.createDimension('wav', n)
            f.createVariable('wav', 'f8', ('wav',))[:] = w0 + dw * np.arange(n)
    a = runcfg.render(c, 'box1', '0800', 10, d)
    b = runcfg.render(c, 'box1', '0810', 7, d)
    ra, rb = tiles.parse_regions(a), tiles.parse_regions(b)
    assert [r['nw'] for r in ra] == [125, 1, 33, 73]
    assert abs(ra[0]['w0'] - 3931.7175219) < 1e-7
    assert abs(ra[0]['dw'] - .0325) < 1e-7
    assert [r['obs_file'] for r in rb] == ['obs_3934.nc', 'obs_3999.nc',
                                           'obs_8542.nc']
    assert tiles.read_cfg_last(a, 'output_atmos') == 'atm_01_box1_0800_t010.nc'
    assert tiles.read_cfg_last(a, 'nodes_bhor') == '2'
    assert tiles.read_cfg_last(b, 'nodes_bhor') == '1'
    assert runcfg.data_files(c, '0810') == [
        'obs_3934.nc', 'inst_3934.nc', 'obs_3999.nc', 'obs_8542.nc',
        'inst_8542.nc']
    out = os.path.join(tmp, 'runs')
    os.makedirs(out)
    make_runs.job_files(c, out)
    for f in ('job_series.sh', 'check_runs.sh'):
        t = open(os.path.join(out, f)).read()
        assert not re.search(r'@[A-Z_]+@', t), f


def test_drift():
    t = np.linspace(-1, 1, 40)
    y = 2 + .1 * t - .05 * t ** 2
    assert np.allclose(calibrate.smooth(y, 2), y)


def test_labels():
    rng = np.random.default_rng(1)
    rec = dict(obs_1_dat=rng.normal(size=(4, 5, 6, 4)).astype('f4'),
               blong=rng.normal(size=(4, 5, 3)),
               azi=rng.uniform(0, np.pi, (4, 5, 3)))
    r = training.turned(rec, -1, 0)
    assert np.array_equal(r['obs_1_dat'][..., 3], -rec['obs_1_dat'][..., 3])
    # Q = cos 2 azi, U = sin 2 azi must stay consistent
    a = rec['azi'][..., 0]
    rec['obs_1_dat'][..., 1] = np.cos(2 * a)[..., None]
    rec['obs_1_dat'][..., 2] = np.sin(2 * a)[..., None]
    for q in range(4):
        r = training.turned(rec, 1, q)
        b = r['azi'][..., 0]
        assert np.allclose(r['obs_1_dat'][..., 0, 1], np.cos(2 * b), atol=1e-6)
        assert np.allclose(r['obs_1_dat'][..., 0, 2], np.sin(2 * b), atol=1e-6)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        c = campaign(tmp)
        test_campaign(c, tmp)
        test_grid()
        test_crisp_window()
        test_cfg(c, tmp)
        test_drift()
        test_labels()
    print('test_preparation: all passed')
