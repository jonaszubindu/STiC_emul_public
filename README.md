# STiC_emul

A neural network that estimates the solar atmosphere from spectropolarimetric
observations within seconds, trained on inversions with the spatially coupled
version of STiC. Its result is a good **starting model** for such an inversion
and a quick look at where an observation is interesting. It does not replace the
inversion.

It was written for SST data: CHROMIS Ca II K and 4000 A, CRISP Fe I 6302 and
Ca II 8542, each on its own pixel size.

![Labels, training and network](docs/figures/pipeline_figure.png)

## What is in here

| Folder | What it does | Guide |
|---|---|---|
| `emulator/` | labels from inversions, training, prediction, checks. Works with files only | this page, [docs/ROUND1.md](docs/ROUND1.md) |
| `preparation/` | from SST cubes to run folders for coupled STiC: alignment, calibration, data, guess models, job script | [docs/PREPARATION.md](docs/PREPARATION.md) |
| `explorer/` | page in the browser: draw a box in an observation and see the inferred atmosphere | [docs/EXPLORER.md](docs/EXPLORER.md) |
| `notebooks/` | `analyze_results.ipynb`: guess models, finished inversions, fits, chi2 | in the notebook |
| `cluster/` | SLURM scripts for training; templates that `preparation.make_runs` fills in | in the files |
| `tests/` | see [Tests](#tests) | |

## Where to start

| You have | Do this |
|---|---|
| observations and trained networks | alignment and calibration ([PREPARATION](docs/PREPARATION.md), steps 1 and 2), then the [explorer](docs/EXPLORER.md); steps 3 to 5 for inversions |
| finished coupled inversions, no network | [make labels and train](#from-finished-inversions-to-a-network) |
| neither | [start with tiles](docs/ROUND1.md#0-no-inversion-yet) |
| other lines or wavelengths | a new network: the existing ones stop with a message |

## What you need besides this repository

- **Coupled STiC** (compiled `STiC.x`), only to run inversions and syntheses. It
  is not part of this repository, and the public
  [STiC](https://github.com/jaimedelacruz/stic) does not contain the spatial
  coupling. Ask its authors.
- **Python modules of coupled STiC and the SST tools** for `preparation` steps 0
  to 3 and the explorer. They are listed in `preparation/external.py`.
- **A GPU** for training and larger maps. An RTX 3080 is enough.
- **Trained networks and data** are not in the repository.

## Installation

Python 3.9 or newer. Install only what the machine is used for:

```bash
pip install -e .                      # labels from inversions
pip install -e '.[train]'             # + training and prediction (PyTorch)
pip install -e '.[prepare]'           # + preparation
pip install -e '.[explorer]'          # + explorer
cp site.yaml.example site.yaml        # paths on this machine; never in git
```

PyTorch must fit the GPU driver (`nvidia-smi` shows the CUDA version; see
pytorch.org for the matching build). An old PyTorch in `~/.local` hides the one
of the environment: `export PYTHONNOUSERSITE=1`. `train_net` prints which one it
uses and stops if it cannot run on the GPU. If PyTorch and the STiC modules live
in different environments, give the other Python as `preparation.torch_python` in
`site.yaml`.

## From finished inversions to a network

**1. Labels.** A run folder needs `input.cfg`, `obs_*.nc`, `inst_*.nc`, the
inverted atmosphere and the fitted spectra (`out_obs_*.nc`). With a campaign file:

```bash
C=preparation/campaigns/example.yaml
python -m preparation.training $C labels --network full --run RUN_DIR [RUN_DIR ...] --out labels
python -m preparation.training $C augment labels labels_aug
```

`augment` adds copies with the other field polarity and turned azimuths; without
them a network trained on one spot gives that polarity everywhere. For any other
run folder:

```python
from emulator import labels
labels.harvest_rundir('RUN_DIR', apron=0, out_file='labels/run1.npz')
```

If the `out_obs_*.nc` files are missing, `labels.degrade_synthetic('RUN_DIR',
'stk_file.nc')` rebuilds them from the synthetic output file (`stk_...`).

**2. Train** (about 25 minutes for three networks on an RTX 3080):

```bash
python -m emulator.train_net labels_aug --out CHECKPOINTS --steps 4000 --members 3
```

The networks differ only in their random start; their spread is the uncertainty.
On a cluster: `cluster/train_predict_gpu.slurm`. Settings: `emulator/emu_config.py`.

**3. Check** on pixels that were not used for training, or on another frame
(`--unseen`):

```bash
python -m emulator.predict_map RUN_DIR --ckpt CHECKPOINTS --out PRED
python -m emulator.compare_maps --labels labels/run1.npz --pred PRED --ckpt CHECKPOINTS --out COMPARE
```

Only a synthesis with STiC shows whether an estimate fits the observed spectra:
`python -m emulator.chi2_compare -h` explains the steps.

## Applying a network to new data

Prepare the frame like for a coupled inversion (`preparation` steps 1 to 3, or
your own way), then `python -m preparation.guess` or directly

```bash
python -m emulator.apply --ckpt CHECKPOINTS --out OUT RUN_DIR [RUN_DIR ...]
```

For every run folder `OUT` gets

- `predicted_atmos.nc`: STiC model, use it as `input_model`. The gas pressure at
  the top is not inferred: `--pgas-top` or `--boundary-model`.
- `prediction.npz`: spread of the networks
- `input_check.json`: comparison with the training data
- `nyquist.json`: checkerboard patterns, which chi2 does not see
- `quicklook.png`

![Applying the networks](docs/figures/application_figure.png)

## Know the limits

- A network knows only what it was trained on. For scenes unlike the training
  (e.g. a flare) it extrapolates. It warns when the intensities are far off, but
  the spread between the networks can still be too small.
- Lines, wavelengths, fitted Stokes parameters and the intensity calibration must
  be those of the training. The first three are checked, the calibration only
  roughly.
- Errors of the training inversions are learned too. By default the best-fitted
  half of the pixels of each map is used (`PIXEL_CHI2_QUANTILE`), even if all of
  them fit badly; `PIXEL_CHI2_MAX` sets an absolute limit.
- Another training round is not automatically better:
  [what to watch](docs/ROUND1.md#is-the-new-round-better).
- **Filter shift:** the central wavelength of the filters changes across the
  detector (cavity map, in `inst_*.nc`). `emulator/filter_shift.py` removes this
  from the spectra before the network sees them. Networks trained without it give
  wrong velocities elsewhere on the detector, and `apply` warns about them. Old
  label files need `labels.add_filter_centres(record, run_dir)` once.
- v_LOS is positive away from the observer.

## Tests

```bash
python -m tests.test_nodes          # these four need no data
python -m tests.test_filter_shift
python -m tests.test_preparation
python -m tests.test_explorer

export STIC_EMUL_TEST_DATA=/path/to/a/coupled_run_dir   # skipped without it
export STIC_SRC=/path/to/coupled_stic/src               # C++ comparison
python -m tests.test_degradation
python -m tests.test_tiles
python -m tests.test_chi2_compare   # also needs out_obs_*.nc and stk_* there
```

`test_nodes` and `test_filter_shift` need PyTorch. What they establish: the spatial operators
(`emulator/degradation.py`: PSF, destretching, rebinning) agree with those of
coupled STiC to about 1e-14, and a tile cut out of a map has exactly the
operators of the full map.

## References and credits

If you use results of this code, please cite the work it is built on:

- **STiC:** [de la Cruz Rodríguez et al. 2019](https://doi.org/10.1051/0004-6361/201834464),
  [de la Cruz Rodríguez et al. 2016](https://doi.org/10.3847/2041-8205/830/2/L30);
  it uses RH, [Uitenbroek 2001](https://doi.org/10.1086/321659). The
  [STiC page](https://github.com/jaimedelacruz/stic) gives the full statement to
  include in a paper.
- **Spatially coupled inversion:** [van Noort 2012](https://doi.org/10.1051/0004-6361/201220220);
  data of different resolution: [de la Cruz Rodríguez 2019](https://doi.org/10.1051/0004-6361/201936635).
- **Coupled version of STiC:** A. Pastor Yabar et al., in preparation, as cited
  by [Arramy et al. 2026](https://arxiv.org/abs/2609.20125).
- **Instrument and data:** CRISP, [Scharmer et al. 2008](https://doi.org/10.1086/595744);
  CHROMIS and CRISP data pipeline SSTRED, [Löfdahl et al. 2021](https://doi.org/10.1051/0004-6361/202141326).
- **Network:** ensembles of networks, [Lakshminarayanan et al. 2016](https://arxiv.org/abs/1612.01474);
  decoder on continuous coordinates (LIIF), [Chen et al. 2021](https://doi.org/10.1109/CVPR46437.2021.00852).

Where the code follows the work of others:

- `emulator/degradation.py` is a Python version of the spatial operators of
  coupled STiC by Adur Pastor Yabar and Jaime de la Cruz Rodríguez.
- `emulator/stic_io.py` reads and writes the file formats of STiC's Python tools
  by Jaime de la Cruz Rodríguez.
- `tests/test_filter_shift.py` and `tests/test_nodes.py` contain ports of single
  functions of STiC (Jaime de la Cruz Rodríguez).
- `preparation/` follows the preparation scripts used with coupled STiC and calls
  its modules for alignment, filter profiles and the solar atlas; they are
  imported, not included. `pyFPI` is available from
  [J. de la Cruz Rodríguez](https://github.com/jaimedelacruz/pyFPI).

## License

© 2026, University of Bern, Astronomical Institute, Jonas Zbinden.

[MIT](LICENSE). It covers this repository only and does not extend to STiC, coupled
STiC or the other modules it uses; those stay under the terms of their authors, see
[NOTICE](NOTICE).
