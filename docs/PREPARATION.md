# From observations to coupled STiC runs

The `preparation` package turns aligned or unaligned CHROMIS/CRISP cubes into
finished run folders. Every step is one command, reads the same campaign file
and writes files that the next step reads, so any step can be redone alone or
replaced by your own files.

| Step | Command (`python -m preparation.…`) | Reads | Writes (below `<work_root>/<campaign>/`) |
|---|---|---|---|
| 0 resample CRISP | `resample` | original CRISP cube | cube named in the campaign file |
| 1 align | `align` | Ca II K and CRISP cubes | `alignment/<obs>_<line>.pickle` |
| 2 calibrate | `calibrate measure`, `factors`, `atlas`, `seeing` | cubes, alignment | `calibration/factors.csv`, `seeing.csv` |
| 3 data to invert (prepInv) | `prepare` | cubes, alignment, factors | `data/<box>/<obs>_t=NNN/` |
| 4 guess models | `guess` | step 3, trained networks | `guess/<box>_<obs>_tNNN/` |
| 5 run folders | `make_runs` | steps 3 and 4 | any folder: runs, `runs.txt`, job script |
| 6 results | `notebooks/analyze_results.ipynb` | run folders | figures, tables |
| retrain | `training labels`, `training augment`, then `emulator.train_net` | finished runs | label files, networks |

Existing products are never overwritten. To redo one, move the old one away.

## Two settings files

- **Campaign file** (`preparation/campaigns/example.yaml`): everything
  about the observation: files, boxes, alignment settings, calibration anchors,
  noise and skipped wavelengths, networks, nodes. One file per campaign.
- **`site.yaml`** (copy `site.yaml.example`, not in git): paths on this
  machine, and the cluster settings for the job script. `products` can point to
  results that exist already, e.g. alignment files made earlier; the step that
  makes them is then not needed.

Steps 0 to 3 need the Python modules of coupled STiC and the SST tools
(`pycSTiC`, `map_cubes_adur`, `pyFPI`, `pyImtools`, `chromis`, `fftresize`,
`satlas`, `i0Allen`). They are imported from `preparation.coupled_stic` in
`site.yaml` and are not part of this repository. Step 4 needs PyTorch, steps 5
and 6 neither. The `emulator` package itself stays independent of all this.

```bash
pip install -e '.[prepare]'
```

## The steps

```bash
C=preparation/campaigns/example.yaml

# 1  try three scans, look at check.png, then all scans
python -m preparation.align $C --obs 0900 --line 8542 --frames 0 14 27 --check check.png
python -m preparation.align $C --obs 0900 --line 8542

# 2  factor of every frame, comparison with the atlas, frame quality
python -m preparation.calibrate $C measure
python -m preparation.calibrate $C factors
python -m preparation.calibrate $C atlas
python -m preparation.calibrate $C seeing

# 3  one frame, or everything (all boxes, observations and frames)
python -m preparation.prepare $C --box box1 --obs 0800 --frames 10
python -m preparation.prepare $C --nproc 12

# 4  on a machine with a GPU
python -m preparation.guess $C --box box1 --obs 0800 --frames 10

# 5  run folders; add runs later with the same command
python -m preparation.make_runs $C --out RUNS --runs box1/0800_t=010 box1/0810_t=028
```

Copy `RUNS` to the cluster with the links followed (`rsync -aL`, or through a
third machine: `ssh A 'tar -chf - -C RUNS .' | ssh B 'tar -xf - -C DIR'`). There,
`bash check_runs.sh` compares the checksums, links the files all runs share and
lists what is missing. Submit with `sbatch --array=1-3%3 job_series.sh`; the
task number is the line in `runs.txt`. Nothing is ever submitted for you.

### Alignment
Each scan is paired with the closest Ca II K frame. Scale and rotation are
fixed; shift and distortion are measured on images of the same layer (4000 A
with the 6302 continuum, Ca II K wing with the 8542 wing). The CRISP data are
not interpolated: STiC gets the mapping. The correlation should be about 0.8
to 0.9. A much lower value means a wrong start shift or a wrong image pair.

### Calibration
`factor = anchor x drift`. The **drift** is measured on a patch of the Sun that
all observations see, without dark structures, as a smooth curve per
observation. The **anchor** is the absolute factor at one reference frame. It is
a number (e.g. from an earlier inversion of the same data) or `atlas`.
`calibrate atlas` prints atlas / observed for every line. Take it as a check of
10 to 30 %: the patch is not perfectly quiet, and the 4000 A point lies between
spectral lines, where the atlas depends strongly on the exact wavelength.

### Data to invert
`windows` in the campaign file defines each spectral window: file, wavelength
points, step of the synthesis grid, noise, weights of Q, U, V, skipped
wavelengths. The noise is one number for all observations (`noise`, or
`noise_fraction` of the mean intensity), so that all frames have the same
weights. The filter profile of every pixel, with the cavity map, goes to
`inst_*.nc`.

### Guess models
The network is chosen by the set of fitted windows. It can be used on any box
size and place, and on other observations with the same lines, wavelengths and
calibration. It must be retrained for other lines or wavelengths (the input
check stops) and for scenes it has never seen, such as a flare (the check warns
when intensities are far from the training). Look at the spread between the
networks in the notebook.

### Retraining
```bash
python -m preparation.training $C labels --network full --run RUNS/box*/0*_t=* --out labels_full
python -m preparation.training $C augment labels_full labels_full_aug
python -m emulator.train_net labels_full_aug --out CHECKPOINTS/full --steps 4000 --members 3
```
Runs with 6302 can also train the network without it (`--network no6302`).
`augment` adds copies with the other polarity and turned azimuths; without them
a network trained on one spot gives that spot's polarity everywhere.

## A new observation or campaign

1. Copy the campaign file and change `name`, `observations` and `boxes`. A
   further observation of the same campaign is one more entry in
   `observations`, with `offset` (pixels) for the boxes and the patch.
2. Resample CRISP (step 0) if needed; align with `--frames` and `--check` first.
3. Choose `calibration.patch` in a region all observations see, and the anchors.
4. Prepare one frame and check it before preparing the series.

Not covered: joining two CHROMIS files in time. Only CHROMIS as reference with
CRISP lines is supported.

## Verification

Checked against data sets that had been prepared by hand and inverted: `prepare`
gives the same obs and inst files to the last bit, `calibrate` the same factors
for the fitted lines, `align`, `resample`, `guess` and `make_runs` the same
results.

Tests without data: `python -m tests.test_preparation`.
