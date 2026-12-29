# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Step 5: run folders for the cluster.

    python -m preparation.make_runs campaign.yaml --out RUNS \\
        --runs box1/0800_t=010 box1/0810_t=028          (or --runs-file FILE)

Writes into RUNS: one folder per run (links to data and guess model,
input.cfg), runs.txt (line number = SLURM array task), job_series.sh,
check_runs.sh and checksums.txt. Nothing is submitted, and folders that exist
are left alone, so further runs can be added later.

Copy to the cluster (the links are followed), then check there:

    rsync -aL RUNS/ cluster:/path/runs/          # or tar -chf - | ssh ... tar
    cd /path/runs && bash check_runs.sh          # on the cluster
    sbatch --array=1-3%3 job_series.sh
"""

import hashlib
import os
import sys

import numpy as np

from . import config, runcfg

GUESS = 'guess_emul.nc'


def check_guess(path, data_dir, camp, obs):
    """The guess must be finite and have the size of the box."""
    from emulator import stic_io
    ref = [w for w in runcfg.fitted(camp, obs)
           if camp.windows[w]['file'] == camp.reference_file][0]
    _, ny, nx, _, _ = stic_io.read_profile_dims(
        os.path.join(data_dir, f'obs_{ref}.nc'))
    m = stic_io.Model.read(path)
    if (m.ny, m.nx) != (ny, nx):
        raise ValueError(f'{path}: {m.ny}x{m.nx} pixels, data {ny}x{nx}')
    for v in ('temp', 'vlos', 'vturb', 'Bln', 'Bho', 'azi', 'pgas'):
        if not np.isfinite(getattr(m, v)).all():
            raise ValueError(f'{path}: {v} is not finite everywhere')
    if not (m.pgas[..., 0] > 0).all():
        raise ValueError(f'{path}: no gas pressure at the top')


def make(camp, out, run):
    box, obs, t = config.parse_run(run)
    d = os.path.join(out, box, config.dir_name(obs, t))
    if os.path.exists(d):
        return d, 'exists, left alone'
    src = os.path.abspath(camp.data_dir(box, obs, t))
    guess = os.path.join(os.path.abspath(camp.guess_dir(box, obs, t)),
                         'predicted_atmos.nc')
    files = {f: os.path.join(src, f) for f in runcfg.data_files(camp, obs)}
    files['info.txt'] = os.path.join(src, 'info.txt')
    files[GUESS] = guess
    for p in files.values():
        if not os.path.exists(p):
            raise SystemExit(f'{run}: {p} is missing')
    check_guess(guess, src, camp, obs)
    text = runcfg.render(camp, box, obs, t, src)
    os.makedirs(d + '.part')
    for n, p in files.items():
        os.symlink(p, os.path.join(d + '.part', n))
    with open(os.path.join(d + '.part', 'input.cfg'), 'w') as f:
        f.write(text)
    os.rename(d + '.part', d)
    return d, 'ok'


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def job_files(camp, out):
    """job_series.sh and check_runs.sh with the settings of site.yaml."""
    c = camp.site.get('cluster') or {}
    here = os.path.join(config.REPO, 'cluster')
    for name in ('job_series.sh', 'check_runs.sh'):
        p = os.path.join(out, name)
        if os.path.exists(p):
            continue
        with open(os.path.join(here, name + '.template')) as f:
            t = f.read()
        for k in ('partition', 'time', 'nodes', 'ntasks', 'activate',
                  'stic_binary', 'shared_files'):
            if f'@{k.upper()}@' in t:
                if k not in c:
                    raise SystemExit(f'site.yaml: preparation.cluster.{k} is '
                                     'missing')
                t = t.replace(f'@{k.upper()}@', str(c[k]).rstrip('\n'))
        with open(p, 'w') as f:
            f.write(t)


def run(camp, out, runs):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out, exist_ok=True)
    job_files(camp, out)
    lst, sums = os.path.join(out, 'runs.txt'), os.path.join(out,
                                                            'checksums.txt')
    known = open(lst).read().split() if os.path.exists(lst) else []
    for r in runs:
        d, s = make(camp, out, r)
        print(r, s)
        if s != 'ok':
            continue
        names = sorted(os.listdir(d))
        with ThreadPoolExecutor(8) as p:
            h = list(p.map(_sha, [os.path.join(d, n) for n in names]))
        with open(sums, 'a') as f:
            f.writelines(f'{k}  {r}/{n}\n' for k, n in zip(h, names))
        if r not in known:
            with open(lst, 'a') as f:
                f.write(r + '\n')
            known.append(r)
    print(f'{lst}: {len(known)} runs')
    for i, r in enumerate(known, 1):
        if r in runs:
            print(f'  task {i}: {r}')


if __name__ == '__main__':
    ap = config.parser(__doc__, frames=False)
    ap.add_argument('--out', required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--runs', nargs='+', metavar='BOX/OBS_t=NNN')
    g.add_argument('--runs-file', help='one run per line')
    a = ap.parse_args()
    if a.runs_file:
        a.runs = open(a.runs_file).read().split()
    run(config.Campaign(a.campaign, a.site), a.out, a.runs)
