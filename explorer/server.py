# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""HTTP side of the explorer (Flask); the page is page.html."""

import collections
import gzip
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

from preparation import config, data, external
from preparation.results import UNITS

from .observation import Observation, grey

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_PIXELS = 160000          # largest box
KEEP = 12                    # inferred boxes kept in memory
AROUND = 10                  # pixels inferred around a box and cut off again:
#                              without them its edges miss their surroundings

# name, unit, factor from CGS, colour map (as the results notebook), symmetric
VARIABLES = {
    'temp': ('T', 'kK', 1e-3, UNITS['temp'][2], False),
    'vlos': ('v_LOS', 'km/s', 1e-5, UNITS['vlos'][2], True),
    'vturb': ('v_turb', 'km/s', 1e-5, UNITS['vturb'][2], False),
    'blong': ('B_LOS', 'kG', 1e-3, UNITS['blong'][2], True),
    'bhor': ('B_T', 'kG', 1e-3, UNITS['bhor'][2], False),
    'azi': ('χ', 'deg', 180. / np.pi, UNITS['azi'][2], False),
}


class Network:
    """The process of explorer.infer; one request at a time."""

    def __init__(self, python):
        env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH=config.REPO)
        self.p = subprocess.Popen(
            [python, '-W', 'ignore', '-m', 'explorer.infer'], env=env,
            cwd=config.REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True)
        self.lock = threading.Lock()

    def ask(self, **q):
        with self.lock:
            self.p.stdin.write(json.dumps(q) + '\n')
            self.p.stdin.flush()
            a = self.p.stdout.readline()
        if not a:
            raise RuntimeError('the network process has ended, see its '
                               'message in the terminal')
        a = json.loads(a)
        if not a['ok']:
            raise ValueError(a['error'])

    def infer(self, ckpt, rec):
        with tempfile.TemporaryDirectory(
                dir='/dev/shm' if os.path.isdir('/dev/shm') else None) as d:
            a, b = os.path.join(d, 'in.npz'), os.path.join(d, 'out.npz')
            np.savez(a, **rec)
            self.ask(ckpt=ckpt, **{'in': a, 'out': b})
            with np.load(b) as f:
                return {k: f[k] for k in f.files}


def create(campaigns, site=None):
    camps = [config.Campaign(c, site) for c in campaigns]
    names = {f'{c.name}/{o}': (c, o) for c in camps for o in c.observations}
    net = Network(os.path.expanduser(camps[0].site.get('torch_python')
                                     or sys.executable))
    app = Flask(__name__)
    lock, loaded = threading.Lock(), {}
    results = collections.OrderedDict()
    number = itertools.count(1)
    newest = {}
    app.network = net

    def warm_up(o):
        """A first small box, so that the user's first one is fast."""
        y, x = (o.area[0] + o.area[1]) // 2, (o.area[2] + o.area[3]) // 2
        with infer.lock:
            net.infer(o.network, o.record((y, y + 40, x, x + 40), 0)[0])

    def observation(name):
        if name not in names:
            abort(404)
        with lock:
            if name not in loaded:
                loaded[name] = Observation(*names[name])
                threading.Thread(target=warm_up, args=(loaded[name],),
                                 daemon=True).start()
            return loaded[name]
    app.observation = observation

    def result(k):
        if k not in results:
            abort(410)
        return results[k]

    @app.before_request
    def local_only():               # no access through foreign host names
        if request.host.rsplit(':', 1)[0] not in ('localhost', '127.0.0.1'):
            abort(403)

    @app.errorhandler(ValueError)
    def bad(e):
        return jsonify(error=str(e)), 400

    @app.get('/')
    def page():
        return send_file(os.path.join(HERE, 'page.html'))

    @app.get('/api/setup')
    def setup():
        from matplotlib import colormaps
        lut = {v[3]: (colormaps[v[3]](np.arange(256))[:, :3] * 255)
               .round().astype(int).ravel().tolist()
               for v in VARIABLES.values()}
        return jsonify(observations=list(names), luts=lut, variables=[
            dict(id=k, name=v[0], unit=v[1], lut=v[3], signed=v[4])
            for k, v in VARIABLES.items()])

    @app.get('/api/observation')
    def info():
        o = observation(request.args['obs'])
        see = o.seeing()
        return jsonify(
            shape=o.shape, area=o.area, max_pixels=MAX_PIXELS,
            reference=o.camp.reference_file,
            windows=[dict(id=w, label=o.camp.windows[w].get('label', w),
                          wav=[round(float(v), 4) for v in o.wavelengths(w)],
                          stokes=int(o.cube(o.camp.windows[w]['file'])
                                     .dat.shape[1]),
                          crisp=o.camp.windows[w]['instrument'] == 'crisp',
                          fitted=w in o.fitted) for w in o.windows],
            frames=[dict(scan=n, time=data.hms(t), seeing=see.get(n))
                    for n, _, t in o.frames])

    @app.get('/api/image')
    def image():
        q = request.args
        o = observation(q['obs'])
        w, k, s, i = q['window'], int(q['point']), int(q['stokes']), int(q['i'])
        step = max(1, int(q.get('step', 1)))
        r = [int(v) for v in q['region'].split(',')]
        r = [max(r[0], 0), min(r[1], o.shape[0]),
             max(r[2], 0), min(r[3], o.shape[1])]
        if r[1] - r[0] < step or r[3] - r[2] < step:
            raise ValueError('empty region')
        im = o.image(w, k, s, i, r, step)
        if im is None:
            return Response(status=204)
        lo, hi = grey(im, s) if q.get('own') == '1' else o.limits(w, k, s)
        im = np.nan_to_num((im - lo) / (hi - lo) * 255., nan=0.)
        from PIL import Image
        f = io.BytesIO()
        Image.fromarray(im.clip(0, 255).astype('u1')[::-1]).save(
            f, 'JPEG', quality=88)
        ny, nx = im.shape
        return Response(f.getvalue(), mimetype='image/jpeg', headers={
            'X-Region': f'{r[0]},{r[0] + ny * step},{r[2]},{r[2] + nx * step}',
            'Cache-Control': 'private, max-age=600'})

    @app.post('/api/infer')
    def infer():
        q = request.get_json()
        o = observation(q['obs'])
        i, who, seq = int(q['i']), str(q['client']), int(q['seq'])
        newest[who] = max(newest.get(who, 0), seq)
        if o.frames[i][0] is None:
            raise ValueError('no CRISP scan at this time, nothing to infer')
        box = o.clip(q['box'])
        if (box[1] - box[0]) * (box[3] - box[2]) > MAX_PIXELS:
            raise ValueError(f'the box has more than {MAX_PIXELS} pixels')
        t0 = time.time()
        with infer.lock:
            if seq < newest[who]:                # a newer box is waiting
                return jsonify(stale=True)
            wide = o.clip([box[0] - AROUND, box[1] + AROUND,
                           box[2] - AROUND, box[3] + AROUND])
            rec, lost = o.record(wide, i)
            if lost > 0.5:
                raise ValueError('most of the box has no data in at least '
                                 'one line')
            t1 = time.time()
            res = net.infer(o.network, rec)
        off = box[0] - wide[0], box[2] - wide[2]
        cut = np.s_[off[0]:off[0] + box[1] - box[0],
                    off[1]:off[1] + box[3] - box[2]]
        res = {v: a[cut] if a.ndim == 3 else a for v, a in res.items()}
        k = str(next(number))
        results[k] = dict(o=o, box=box, off=off, rec=rec, res=res)
        while len(results) > KEEP:
            results.popitem(last=False)
        lab = {f'obs_{w}': o.camp.windows[w].get('label', w) for w in o.fitted}
        return jsonify(
            id=k, box=box, depth=[round(float(v), 4) for v in res['depth']],
            seconds=[round(t1 - t0, 2), round(time.time() - t1, 2)],
            missing=lost, checks=[dict(c, label=lab[c['tag']])
                                  for c in json.loads(str(res['checks']))])
    infer.lock = threading.Lock()

    @app.get('/api/map')
    def cube():
        """float32 lo, hi, 1 % and 99 % per depth, then uint8 (depth, y, x)."""
        r = result(request.args['id'])
        v = request.args['var']
        if v not in VARIABLES:
            abort(404)
        a = np.moveaxis(r['res'][v], -1, 0) * np.float32(VARIABLES[v][2])
        if v == 'azi':
            a = a % 180.
        n = a.shape[0]
        lo, hi = a.reshape(n, -1).min(1), a.reshape(n, -1).max(1)
        p1, p99 = np.percentile(a.reshape(n, -1), [1, 99], axis=1)
        d = np.where(hi > lo, hi - lo, 1.)
        u = np.rint((a - lo[:, None, None]) / d[:, None, None] * 255)
        b = np.concatenate([lo, hi, p1, p99]).astype('<f4').tobytes() \
            + u.astype('u1').tobytes()
        return Response(gzip.compress(b, 1), headers={
            'Content-Type': 'application/octet-stream',
            'Content-Encoding': 'gzip'})

    @app.get('/api/pixel')
    def pixel():
        r = result(request.args['id'])
        o, rec, res = r['o'], r['rec'], r['res']
        y = int(request.args['y']) - r['box'][0]
        x = int(request.args['x']) - r['box'][2]
        if not (0 <= y < res['temp'].shape[0] and 0 <= x < res['temp'].shape[1]):
            raise ValueError('pixel outside the box')
        out = dict(model={}, std={}, spectra={})
        for v, c in VARIABLES.items():
            a = res[v][y, x] * c[2]
            out['model'][v] = np.round(a % 180. if v == 'azi' else a, 4).tolist()
            out['std'][v] = np.round(res[f'std_{v}'][y, x] * c[2], 4).tolist()
        for w in o.fitted:
            t = f'obs_{w}'
            iy, ix = observed_pixel(rec, t, y + r['off'][0], x + r['off'][1])
            use = np.where(rec[f'{t}_weights'][:, 0] < 1e10)[0]
            lam = rec[f'{t}_wav'][use]
            p = rec[f'{t}_dat'][iy, ix][use] / continuum(o.camp, lam)[:, None]
            ns = o.cube(o.camp.windows[w]['file']).dat.shape[1]
            out['spectra'][w] = dict(wav=np.round(lam, 4).tolist(), stokes=[
                np.round(p[:, s], 6).tolist() for s in range(ns)])
        return jsonify(out)
    return app


def observed_pixel(rec, tag, y, x):
    """Observed pixel (row, column) that contains a model pixel."""
    from emulator.nn_dataset import _region_geometry
    ny, nx = rec[f'{tag}_dat'].shape[:2]
    rdx, rdy, rsx, rsy = _region_geometry(rec[f'{tag}_lts'],
                                          rec[f'{tag}_ltargs'], 0, 0)
    if rdx == 1.0:
        return y, x
    ds = rec[f'{tag}_ds']
    c = (x - ds[0][y, x] + .5 - rsx) / rdx
    r = (y - ds[1][y, x] + .5 - rsy) / rdy
    return (int(np.clip(np.rint(r), 0, ny - 1)),
            int(np.clip(np.rint(c), 0, nx - 1)))


_atlas = {}


def continuum(camp, lam):
    """Continuum of the disc-centre atlas, as InteractivePlots_cstic uses."""
    k = round(float(lam[0]), 2)
    if k not in _atlas:
        a = external.load(camp, 'satlas').satlas()
        w, _, c = a.getatlas(lam[0] - 2., lam[-1] + 2., cgs=True)
        _atlas[k] = (w, c)
    return np.interp(lam, *_atlas[k])
