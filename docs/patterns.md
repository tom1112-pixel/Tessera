# Marker patterns: options and trade-offs

The print on the garment does two jobs:
1. **Identity:** every marker must be recognisable, so we know *where on the garment* a point in the photo is.
2. **Geometry:** marker corners give precise image points for 3D reconstruction.

## Options

| Pattern | How identity works | Capacity | Accuracy | Effort | Notes |
|---|---|---|---|---|---|
| **A. ArUco 4x4 grid** (current) | Each square is a unique code | 1,000 ids | Good: 4 sharp corners per marker | Done | 900 markers at 32–40 mm pitch fits a top and leggings |
| B. AprilTag 36h11 grid | Same idea, stronger error correction | 587 ids | Good, more robust to blur | Small: change one constant | Bigger codes, so markers have to be larger |
| C. Colour-coded panels + reused ids | Panel colour + marker id | 1,000 × number of colours | Same as A | Medium | Colour is unreliable under bad lighting; test before relying on it |
| D. ChArUco (checkerboard + codes) | Codes inside a checkerboard | 1,000 ids | Best: corners shared between squares, sub-pixel | Medium | Checker corners distort when fabric stretches unevenly; better for calibration boards than garments |
| E. Dense dots, Zozo style | Each dot identified by its neighbours' layout | Unlimited (Zozosuit 2 used 20,000) | Best density | High: custom decoder | Where a real product probably ends up. Zozo went from 400 to 20,000 markers because 400 wasn't accurate enough |

**Plan:** use A to prove the whole pipeline end to end, measure the error, and only move to E if marker density turns out to be what limits accuracy.

## Sizing the markers

- A phone 2 m away, 4,000 px across a ~1.5 m field of view, sees about 2.7 px per mm.
- A 4x4 ArUco marker is 6 cells wide including its border. The detector needs about 4 px per cell, so 24 px, which means the marker has to be at least ~9 mm on the body.
- Fabric stretches 10–40% across the width and less along the length. Stretch makes markers bigger, but also blurrier at the edges.
- Starting point: **20 mm markers at a 32 mm pitch on the torso and 40 mm on the legs.** In the synthetic test this gets 95–100% of markers detected, even wrapped 160° with blur.

## Fabric and printing (to test physically)

- Polyester/elastane compression fabric with **dye-sublimation** printing. The ink goes into the fibre, so it stretches without cracking and survives washing.
- Matte finish. A shiny fabric washes out markers under phone flash or window light.
- Never let a seam cross a marker. Lay the grid out on the flat pattern pieces, not on the finished garment.
- Cheap first test: print an A4 sheet of markers on iron-on transfer paper and press it onto a store-bought compression top.

## Measurement bands

- On a 1.60 m person and a 1.90 m person, the waist falls on different marker rows. So we can't hard-code "row 12 = waist".
- Approach: detect body landmarks (MediaPipe), find the height of the waist and hip on the body, then take the ring of 3D marker points nearest that height and interpolate between rows.
- Circumference = convex hull of that ring, projected onto its best-fit plane. That is what a tape measure does: it bridges hollows (`tessera/measure.py`).

## Scale

The garment can't tell us absolute size, because it stretches. We need one known length:
- **The user's height** (easiest, ±1 cm error goes straight into every measurement, about 0.6%), or
- **A reference card on the floor**: a bank card (85.6 × 53.98 mm) or a printed ArUco board. More accurate, slightly more hassle.

## What a single photo can and can't tell us

- Marker *shape* in a single view mixes up fabric stretch with surface curvature and camera angle. In the demo, a 33% sideways stretch shows up as a marker aspect ratio of only 1.14 once the panel is wrapped and tilted.
- So single-view numbers are only good for a flat patch with known scale (the `neighbour_stretch` test recovers 1.200 / 1.000 exactly). Real measurements need the multi-view 3D step.
- Side benefit later: once we have 3D, local stretch per marker becomes a **tightness map**, i.e. where a garment pulls. That's useful for fit, not just for size.
