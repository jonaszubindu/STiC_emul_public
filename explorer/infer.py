# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""The network, in a process of its own (it may need another Python than the
SST tools: preparation.torch_python in site.yaml).

Reads one JSON line per request ({"ckpt", "in", "out"}) and answers with one."""

import json
import sys

import numpy as np


def check(rec, enc, tag, z):
    """Same tests as emulator.apply.check_inputs. z: normalised channels."""
    from emulator import apply, nn_dataset as nd
    w, s = nd._used_channels(rec[f'{tag}_weights'])
    if f'chan_wav_{tag}' in enc.files:
        wt = np.asarray(enc[f'chan_wav_{tag}'], 'f8')
        if not np.array_equal(enc[f'chan_stokes_{tag}'], s) or \
                np.abs(rec[f'{tag}_wav'][w] - wt).max() > 2e-3:
            raise ValueError(f'{tag}: wavelengths or Stokes parameters differ '
                             'from those the network was trained on')
    shift, out, warn = apply.intensity_check(
        z, s, rec[f'{tag}_pweights'], np.zeros(len(z)), np.ones(len(z)))
    return dict(tag=tag, shift=shift, outside=out, warn=bool(warn))


def infer(rec, models, enc, device):
    from emulator import nn_dataset as nd, predict_map
    stats = {k[8:]: (enc[f'stat_mu_{k[8:]}'], enc[f'stat_sd_{k[8:]}'])
             for k in enc.files if k.startswith('stat_mu_')}
    pol = bool(enc['pol_over_i']) if 'pol_over_i' in enc.files else False
    sample = nd.record_to_sample(rec, stats, with_targets=False,
                                 pol_over_i=pol,
                                 remove_shift=nd.filter_shift_removed(enc))
    reg = sample['regions']
    checks = [check(rec, enc, t, reg[t]['img'][:-1]) for t in sorted(reg)]
    fine = [t for t in reg if reg[t]['rd'] == (1.0, 1.0)][0]
    shape = reg[fine]['img'].shape[1:]
    r = predict_map.predict_sample(sample, shape, models, enc, device,
                                   verbose=False)
    out = dict(depth=r['depth'], checks=json.dumps(checks))
    r['phys']['vturb'] = np.maximum(r['phys']['vturb'], 0.)
    for v, a in r['phys'].items():
        out[v] = np.asarray(a, 'f4').reshape(*shape, -1)
        out[f'std_{v}'] = np.asarray(r['spread'][v], 'f4').reshape(*shape, -1)
    return out


def main():
    answer, sys.stdout = sys.stdout, sys.stderr
    from emulator.train_net import _device, load_ensemble
    device, nets = _device(), {}
    print(f'network process: {device}')
    for line in sys.stdin:
        q = json.loads(line)
        try:
            if q['ckpt'] not in nets:
                nets[q['ckpt']] = load_ensemble(q['ckpt'], device)
            if 'in' in q:
                np.savez(q['out'], **infer(np.load(q['in']), *nets[q['ckpt']],
                                           device))
            r = dict(ok=True)
        except Exception as e:
            r = dict(ok=False, error=f'{type(e).__name__}: {e}')
        print(json.dumps(r), file=answer, flush=True)


if __name__ == '__main__':
    main()
