# Training in rounds

One round: **invert** some data with coupled STiC, make **labels** from the
result, **train**, **predict**. The prediction is the starting model of the next
inversions.

| Section | When |
|---|---|
| [0](#0-no-inversion-yet) | there is no inversion yet |
| [A](#a1-full-map-with-borders-gpu-or-cpu-cluster) | better labels for a field that has been inverted |
| [B](#b-new-frames) | labels from other times or fields, and the honest test on unseen data |
| [C](#c-train-round-1-gpu-cluster) | train on everything |

With finished inversions of whole maps, tiles are not needed: go to B3 and C, or
use the short way in the [README](../README.md#from-finished-inversions-to-a-network).

Placeholders: `<cpu_launch>` = launch dir on the CPU cluster,
`<gpu_round0>`, `<gpu_round1>` = one folder per round on the GPU machine,
`<STiC.x>` = the coupled STiC binary on the CPU cluster. Both can be the
same machine. Use the same version of the repository on both.

## 0. No inversion yet

Prepare the field like for a coupled inversion ([PREPARATION](PREPARATION.md),
steps 1 to 3). Put `obs_*.nc` and `inst_*.nc` of the frame, the simple starting
model (`modelin_01s1_<size>.nc`, written by step 3) and an `input.cfg` that inverts
all quantities into a folder `T`. The tiles are chosen from the observed spectra alone, so that quiet
and active places are both covered:

```python
from emulator import labels
T, OUT = '<cpu_launch>/T', '<cpu_launch>/round0'
AUX = ('<folder with Atoms, Molecules, Atmos and the *.input files>',)
sel = labels.select_tiles([T], tile=56, apron=8, n_tiles=16)
labels.prepare_runs(sel, OUT, tile=56, aux_search=AUX)

labels.write_slurm(OUT, '<STiC.x>', ntasks=384, time='12:00:00')   # then sbatch
labels.run_local(OUT, '<STiC.x>', nproc=64)                        # or without SLURM

labels.harvest(OUT, apron=8)          # -> OUT/labels/tile_*.npz
```

This is the most expensive round, because the start is far from the solution:
allow many iterations. The outer 8 pixels of a tile (`apron`) are inverted but not
used as labels. For scale: a 56 x 56 tile that started close to the solution took 10
minutes with 384 processes.

Train and predict the whole field:

```bash
python -m emulator.train_net <cpu_launch>/round0/labels --out <gpu_round0>/ckpts
python -m emulator.predict_map T --ckpt <gpu_round0>/ckpts --out <gpu_round0>/pred
```

The next tiles start from `pred/predicted_atmos.nc`, where the networks disagree
most: sections A2 (without `labels_file` and `chi2_dir`) and A3.

## Is the new round better?

Nothing in the code checks this. A better start usually helps, but a network also
passes on the errors of its labels: if the first tiles end in a wrong solution,
the next ones start there. Look at

- chi2 per line of the tiles (`labels/harvest_summary.json`), for the same tiles
  and the same settings in every round;
- a few tiles started from the simple model again: if they fit better than those
  started from the prediction, the network leads STiC the wrong way;
- the maps. A lower chi2 alone does not prove that the atmosphere is right.

Keep the old result of a tile when the new one fits worse. `PIXEL_CHI2_MAX` in
`emulator/emu_config.py` keeps poor fits out of the training. Stop when the chi2
hardly changes.

## Notes for A to C

An example with one inverted map (round 0) and new labels for round 1:

- **A. Same field:** the full map again, now including its borders, plus tiles
  where the network is weakest or the map has no usable labels. The tiles start from
  the prediction.
- **B. New frames:** apply the network first (the honest test), then invert with
  coupled STiC starting from its atmosphere; the results become labels.

**Filter shift:** new label records store the filter centres from
`inst_*.nc` (see "Filter shift" in the README), and training stops if a
record has none. So `inst_*.nc` must be in every run dir that is harvested,
and a round-0 record that is reused needs
`labels.add_filter_centres(record, run_dir)` first. The round-0 checkpoint
does not know the shift; `emulator.apply` warns about it in B1.

## A1. Full map with borders (GPU or CPU cluster)

The held-out blocks are derived from a FOV key stored in each record.
Reuse the key of the round-0 record so that the blocks stay the same:

```bash
python -c "from emulator import nn_dataset as nd; import numpy as np; print(nd.fov_key(np.load('<gpu_round0>/labels_map/full_map.npz')))"
```

Move the old record out of the way (the GPU job trains on every
`labels_*` dir of a round, so two full maps would be used twice):

```bash
mv <gpu_round0>/labels_map <gpu_round0>/archive_labels_map_apron8
```

Re-harvest with `apron = 0`, the chi2 from the degraded inversion
synthetics (`chi2_compare degrade` output) and the old FOV key:

```bash
python -c "from emulator import labels; labels.harvest_rundir('<launch>', 0, out_file='<gpu_round0>/labels_map/full_map.npz', atmos_name='<inversion atmosout>.nc', out_dir='<chi2>/inversion', fov='<key printed above>')"
```

## A2. Where tiles help most (where prediction, checkpoint and chi2 maps are)

```bash
python -c "from emulator import labels; labels.priority_map('<pred_dir>', '<ckpt_dir>', labels_file='<gpu_round0>/labels_map/full_map.npz', chi2_dir='<chi2>/compare_v2', out_file='priority.npz')"
```

`priority.npz` / `priority.png`: ensemble disagreement and how much worse
the emulator fits the data than the inversion (percentile ranks,
averaged), weighted by what a label adds: full weight where the full map
has no usable label (chi2-excluded), half on training pixels, zero in
held-out and guard blocks (a tile there would only add validation data).
Use the prediction and checkpoint of the A1 retraining if available,
otherwise round 0's. Copy `priority.npz` and `predicted_atmos.nc` to the
CPU cluster.

## A3. Tile template and tiles (CPU cluster)

A template dir with the cfg of the cycle that inverts **all** quantities
(the tiles start close to the solution, so one cycle is enough):

```bash
mkdir <cpu_launch>/round1_template && cd <cpu_launch>/round1_template
ln -s ../Atoms ../Molecules ../Atmos ../*.input ../<data subdir> .
cp ../<cfg of the cycle with the T/vlos node lists> input.cfg
cp <path>/predicted_atmos.nc <path>/priority.npz .
```

Then, from the STiC_emul repo:

```python
from emulator import labels
T = '<cpu_launch>/round1_template'
sel = labels.select_tiles_priority(T, f'{T}/priority.npz', tile=56, apron=8,
                                   n_tiles=16)
labels.prepare_runs(sel, '<cpu_launch>/round1_tiles', tile=56, cfg_overrides={
    'input_model': 'predicted_atmos.nc',     # sliced to each tile
    'master_threads': '1',
    'max_inv_iter': '<iterations>',
    # the label node setup (needed only if the template cfg differs):
    'nodes_temp': '-8.0, -6.0, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.0, 0.0, 0.8',
    'nodes_vlos': '-8.0, -6.0, -5.0, -3.0, -1.0, 0.0, 0.8',
    'nodes_vturb': '3', 'nodes_blong': '4', 'nodes_bhor': '3', 'nodes_azi': '1',
}, aux_search=(T,))
labels.write_slurm('<cpu_launch>/round1_tiles', '<STiC.x>', ntasks=64,
                   time='04:00:00', partition='<partition>',
                   mpiexec_args='--use-hwthread-cpus',
                   setup='<module loads / conda activate, as for your inversions>')
```

`sbatch <cpu_launch>/round1_tiles/run_tiles.slurm`. Notes:
- Overrides replace **every** assignment of a key (later duplicates are
  commented out; STiC would otherwise take the last one).
- 16 tiles of 56 px with an 8 px apron label 16 x 40 x 40 = 25 600
  pixels, comparable to the full map. Interiors do not overlap.
- Tiles whose cfg inverts T/vlos with explicit node lists can be mixed
  with the full map (whose T/vlos nodes are inferred): training uses the
  union of the node positions and checks every record.

After the job: harvest with the **same FOV key** as A1, so that tile
pixels inside held-out blocks stay held out:

```bash
python -c "from emulator import labels; labels.harvest('<cpu_launch>/round1_tiles', apron=8, fov='<key from A1>')"
```

→ `<cpu_launch>/round1_tiles/labels/tile_*.npz` (+ `harvest_summary.json`).

## B. New frames

For each new frame (prepared like any coupled run: `obs_*.nc`, `inst_*.nc`,
`input.cfg`; one launch-style dir per frame):

**B1. Predict before any inversion (GPU cluster):**
```bash
python -m emulator.apply --ckpt <ckpt_dir> --out <gpu_round1>/apply <frame_dir> [<frame_dir> ...]
```
Keep these outputs untouched: they are the generalization test. Check
`input_check.json` (layout must match; intensity levels flagged).

**B2. Coupled STiC from the emulator atmosphere (CPU cluster):** your
production cfg and cycles with `input_model = predicted_atmos.nc` (top gas
pressure 1.0, as in your starting model). Note chi2 per iteration from the
log to quantify the speed-up against your usual start.

**B3. Labels:** `chi2_compare degrade` of the frame's mode-2 synthetic into
its own dir, then
```bash
python -c "from emulator import labels; labels.harvest_rundir('<frame_dir>', 0, out_file='<gpu_round1>/labels_<frame>/full_map.npz', atmos_name='<atmosout>.nc', out_dir='<frame chi2>/inversion')"
```
(each frame has its own FOV key, the default, so its own held-out blocks).

**B4. Generalization test:** the B1 prediction against the B2 inversion,
with every pixel counted as unseen:
```bash
python -m emulator.compare_maps --labels <gpu_round1>/labels_<frame>/full_map.npz --pred <gpu_round1>/apply/<frame> --ckpt <ckpt_dir> --out <gpu_round1>/generalization_<frame> --unseen
```

## C. Train round 1 (GPU cluster)

Collect the label dirs under one round dir; the job uses every
`labels_*` dir that holds records:

```
<gpu_round1>/labels_map/full_map.npz        (A1, same FOV key as round 0)
<gpu_round1>/labels_tiles/tile_*.npz        (A3)
<gpu_round1>/labels_<frame>/full_map.npz    (B3, one dir per frame)
```

```bash
sbatch --export=ALL,ROUND=<gpu_round1> cluster/train_predict_gpu.slurm
```

Then `compare_maps` (automatic for `labels_map`), the chi2 comparison of
the new prediction, and `compare_maps --unseen` on a frame kept out of
training if you want a clean generalization number for round 1 as well.
