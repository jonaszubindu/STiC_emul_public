# Explorer

A page in the browser to look through aligned observations and see what the
emulator infers in any box.

    python -m explorer preparation/campaigns/example.yaml

It runs where the data and the GPU are. From your own computer, start it through
an SSH tunnel and open http://localhost:8060 (Ctrl-C stops it):

    ssh -t -L 8060:127.0.0.1:8060 <host> 'cd <repository> && python -m explorer preparation/campaigns/example.yaml'

**Needs** a campaign file with alignment and calibration factors (steps 1 and 2
of [PREPARATION.md](PREPARATION.md)), trained networks, `site.yaml`, and Flask
and Pillow. If PyTorch lives in another environment than the coupled STiC
modules, give its Python as `preparation.torch_python`. After
`preparation.calibrate ... seeing` the seeing of every scan is shown below the
time slider. Other observations: add them to a campaign file, or give several
campaign files.

## Use

| | |
|---|---|
| Left map | filter, Stokes parameter, time, wavelength; all lines on the Ca II K pixels |
| Drag | new box; inside the box: move it; Shift: pan; wheel: zoom |
| Right map | intensity, T, v_LOS, v_turb, B_LOS, B_T, azimuth at the chosen log tau |
| Click in the box | select up to eight pixels: stratifications (band: spread of the networks) and the observed spectra of the chosen filter |
| Click in a stratification | go to that height |
| Time slider with a box | the box is inferred again, selected pixels stay |

The grey scale is the same for all times with a CRISP scan, so frames can be
compared; "Contrast of each image on its own" changes that. Positive v_LOS
(red) is away from the observer. Dashed: area covered by the alignment.

## What it does

- A box goes through the code of `preparation.prepare` (same calibration,
  mapping and filter shift) and the network of the observation; nothing is
  written. Ten more pixels are inferred on every side and cut off: without
  them a box of 20-40 pixels differs from the same place in a large one by
  0.1-0.4 km/s and 30-170 K (rms), with 8 pixels by about 0.02 km/s and < 10 K. A guess model from `preparation.guess` has no
  such margin, so it differs near its edges.
- 50 x 50 pixels take about 1 s, 100 x 100 2 s, 200 x 200 5 s (RTX 3080);
  the largest box is 160000 pixels.
- It warns when the intensities are unlike the training data. The result is an
  estimate of the network, not an inversion: there is no synthetic spectrum to
  compare with. Invert a box (`preparation.make_runs`) before drawing
  conclusions.
- Times without a CRISP scan are shown as images only.
- The page is only reachable from the machine itself (127.0.0.1).
