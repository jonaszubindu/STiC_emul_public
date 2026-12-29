# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Look through aligned observations and infer atmospheres in any box.

    python -m explorer preparation/campaigns/example.yaml

Then open the printed address. On a remote machine, start it through
    ssh -L 8060:127.0.0.1:8060 <host> '...'
and open http://localhost:8060 on your own computer. Several campaign files
can be given. Needs the alignment and the calibration factors (steps 1 and 2
of docs/PREPARATION.md) and trained networks.
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('campaign', nargs='+', help='campaign file(s) (.yaml)')
    ap.add_argument('--site', help='default: $STIC_EMUL_SITE or site.yaml in '
                                   'the repository')
    ap.add_argument('--port', type=int, default=8060)
    a = ap.parse_args()
    # the compiled SST modules write to stdout: keep it for our own messages
    out = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.stdout = open(os.devnull, 'w')
    from .server import create
    app = create(a.campaign, a.site)
    print(f'explorer: open http://localhost:{a.port}   (stop with Ctrl-C)',
          file=out)
    app.run('127.0.0.1', a.port, threaded=True)


if __name__ == '__main__':
    main()
