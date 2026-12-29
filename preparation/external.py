# © 2026, University of Bern, Astronomical Institute, Jonas Zbinden
# This source code is licensed under the MIT license found in the LICENSE file
# in the root directory of this source tree.

"""Modules that belong to coupled STiC and the SST tools, not to this
repository. They are imported from the coupled_stic directory in site.yaml:

  pycSTiC          profile files with the spatial operators (coupled STiC)
  map_cubes_adur   image alignment                   (coupled_stic/tools)
  pyImtools, pyFPI compiled helpers, CRISP filter profile
  chromis          CHROMIS filter profile
  fftresize        resampling of CRISP images        (coupled_stic/tools)
  satlas, i0Allen  solar atlas, limb darkening
"""

import contextlib
import importlib
import os
import sys


def load(camp, *names):
    """Import modules from the coupled_stic directory; returns them in order."""
    root = camp.site_path('coupled_stic')
    for p in (root, os.path.join(root, 'tools')):     # tools ends up first
        if p not in sys.path:
            sys.path.insert(0, p)
    import matplotlib
    matplotlib.use('Agg')
    out = []
    for n in names:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                out.append(importlib.import_module(n))
        except ImportError as e:
            raise ImportError(
                f'{n} could not be imported ({e}). It is part of coupled STiC '
                f'/ the SST tools; looked in {root} and {root}/tools and in '
                f'the environment of {sys.executable}') from e
    return out[0] if len(out) == 1 else out


@contextlib.contextmanager
def quiet():
    """Silence the compiled modules, which write to stdout directly."""
    sys.stdout.flush()
    keep, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        with contextlib.redirect_stdout(open(os.devnull, 'w')):
            yield
    finally:
        os.dup2(keep, 1)
        os.close(keep)
        os.close(null)
