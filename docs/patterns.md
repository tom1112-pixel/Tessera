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


## Head-to-head test (synthetic, November 2026)

`scripts/compare_patterns.py` makes two "video frames" of the same stretched, wrapped torso panel (450 × 600 mm), finds matching points between them, and checks every match against ground truth.

| | ArUco squares | **Colour dots** | Random speckle |
|---|---|---|---|
| What's printed | 266 black-and-white codes, 20 mm | 432 dots, 12 mm, 4 colours, every 3×3 patch unique | Random black speckle, 4 mm, 50% cover |
| Ink on the fabric | 31% | **18%** | 52% |
| Knows where on the garment each point is | Yes | **Yes** | No (needs video tracking + body model) |
| Phone at 2 m, torso wrap | 1,064 pts, 100% correct | 432 pts, 100% | 5,119 pts, 100% |
| 3 m, dim warm room light | 1,064, 100% | 432, 100% | 5,052, 100% |
| 2 m, motion blur | 856, 100% | **432, 100%** | 5,403, 100% |
| 3 m, dim + blur + big camera move | 728, 99% | **393, 100%** | 3,674, 100% |
| Hand-making a whole top + leggings | ~280 big squares, about 10–12 h with a pen | ~1,460 dabs with a round sponge, about 1–1.5 h | Spray or flick paint, about 15 min |

(ArUco points = 4 corners per marker, so 1,064 points come from 266 locations.)

**What it says**
- **Colour dots are the best DIY pattern that still knows where every point is.** They need a third of the effort of ArUco by hand and kept every point under blur, where ArUco lost 20–30%. The dim-light case only works after dividing out the fabric's own colour (`dots.normalise_light`); without that, the dots scored 0.
- **Speckle gives 5–10× more points and is the easiest to make,** but the points have no identity. That's fine for the 3D shape (photogrammetry tools like COLMAP are built for exactly this), but finding the waist then depends entirely on landmarks plus the body model.
- **Not tested yet:** real fabric markers whose colours won't match the palette exactly, shadows in folds, and skin or hair covering part of the pattern. Colour is the riskiest part of the dot pattern on real cloth.

**Plan:** make the colour-dot garment as the main DIY prototype (`scripts/make_dot_sheets.py`). Later, try a hybrid: light grey speckle in the gaps between the coloured dots, so the dots give identity and the speckle gives density.

Speckle sources: DIC good-practice guidance is speckles of 3–5 px in the image, consistent in size, 40–70% coverage, no directional bias. Open DIC codes include µDIC (Python, MIT), Pyvale (MIT), DICe and Ncorr.
