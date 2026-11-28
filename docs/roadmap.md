# Roadmap and test plan

Each spike answers one question and ends with a number.

| # | Question | How | Pass mark | Status |
|---|---|---|---|---|
| 1 | Can we print and reliably detect markers on a stretched, curved panel? | Synthetic panels: stretch, cylinder wrap, perspective, blur | ≥ 85% detected on a 120° wrap | **Done: 95–100%** |
| 2 | Does it work on real fabric? | Iron-on transfer on a compression top; 20 phone photos in normal room light | ≥ 85% detected | Next |
| 3 | Can we get 3D points with metric scale from a phone video? | Wrap the printed fabric around a bucket or pipe with a known circumference; video while walking around it; bundle adjustment on marker corners; scale from a reference card | Circumference error ≤ 0.5 cm | |
| 4 | Is it accurate on people? | 10 people. Each measured twice with a tape by the same person, then scanned twice | Waist and hip error ≤ 1 cm vs tape; repeat-scan spread ≤ 0.7 cm | |
| 3b | Virtual end to end: dots on a known body, 8 rendered views, 3D, measurements | Software renderer + triangulation with known cameras | Within 1 cm | **Done: within 0.35 cm** (`scripts/virtual_prototype.py`) |
| 5 | Can we fill in the rest of the body? | Fit Anny to the 3D markers; read off chest, waist, hip, thigh, inseam, rise, arm length | Same as 4, for every measurement | |
| 6 | Do people actually get through it? | 10 non-team users, no help: put the suit on, film, get measurements | ≥ 8/10 finish in under 5 minutes | |

## Why 1 cm

Jeans waist sizes go up in 1-inch (2.54 cm) steps. To reliably pick between two neighbouring sizes, the error has to be well under half a step.

## The 3D step (spike 3) in more detail

1. Calibrate the phone camera once with a printed ChArUco board (OpenCV, standard).
2. Take a 20–30 s video while walking around the person (or have them turn on the spot). Keep about 2 frames per second, discarding blurry ones.
3. Detect markers in every frame. The same id in different frames is the same physical point, so we get correspondences for free.
4. Initialise camera poses with `solvePnP` on a patch of markers whose rest layout we know (the flat-panel layout is a decent first guess), then jointly refine all camera poses and all 3D marker corners with SciPy `least_squares` (bundle adjustment).
5. Set scale from the user's height or the reference card.
6. Per measurement: find the band height from landmarks, take the marker ring, run `measure.circumference`.

## Sensor-garment path (parked)

Stretch sensors in bands around the body (capacitive, e.g. StretchSense, or DIY conductive yarn) with an ESP32 or nRF52 over Bluetooth. Parked because:
- it can't measure lengths (inseam, rise) well,
- it needs electronics in every garment,
- the marker suit needs no electronics and gives a full 3D shape.

Revisit if we want *continuous* tracking (fitness, pregnancy), where the marker suit is awkward.
