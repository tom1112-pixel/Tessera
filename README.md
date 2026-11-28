# Tessera

**A printed compression top and leggings that turn a 30-second phone video into your body measurements.**

*Tessera* is the Latin word for one tile in a mosaic. Every printed marker on the garment is a tile; together they give the shape of the body. (Working name. Check trademarks before using it publicly.)

## The idea

1. The customer puts on a snug top and leggings printed with hundreds of unique square markers.
2. They film themselves turning around, or someone films them.
3. Every marker the camera sees is a known point on the garment. Seen from several angles, those points become a 3D shape of the body.
4. From the 3D shape we measure what a tailor would: chest, waist, hip, thigh, inseam, rise, arm length.
5. Those measurements go into a size recommendation for any brand that publishes garment measurements.

There's no electronics, no battery and nothing to charge. The print does all the work. (A stretch-sensor version was considered and parked, see `docs/roadmap.md`.)

Zozo shipped something similar in 2018 (the Zozosuit) and dropped it. Accuracy and distribution cost were the problems, so they are what we test first.

## Prototype v1 (virtual) — see `docs/prototype-v1.md`

A top and leg sleeves covered in colour dots, tested on a virtual size-M body photographed from 8 angles: **chest, waist, hip and thigh all measured within 0.2 cm, calf within 0.35 cm**, with 0 dots placed in the wrong spot. Sewing pattern pieces with the dots (S, M, L) come out as print-ready PDF, SVG and DXF.

```
python scripts/virtual_prototype.py           # render 8 views, decode, rebuild in 3D, measure (~3 min)
python scripts/make_pattern_pieces.py --sizes S M L
```

## What works today

```
pip install -r requirements.txt
python scripts/demo.py      # renders print files + runs synthetic tests, output in outputs/
python -m pytest -q         # 19 tests (~1.5 min)
python scripts/make_diy_sheets.py   # A4 sheets, ArUco version (280 x 40 mm markers, 42 pages)
python scripts/make_dot_sheets.py   # A4 colour charts, colour-dot version (1,464 dots, 34 pages)  <- recommended for DIY
python scripts/compare_patterns.py  # ArUco vs colour dots vs speckle on the same simulated photos
```

**Which pattern:** colour-coded dots are now the recommended DIY pattern. Every 3×3 patch of dots is unique on the whole garment, so the software knows where every dot is. Making a full top and leggings takes about 1–1.5 hours of dabbing, against about 10–12 hours for ArUco squares by hand. See the head-to-head table in `docs/patterns.md`.

**Making one by hand:** print the DIY sheets at 100% (check the 50 mm bar with a ruler). Then trace them through a thin white polyester top and leggings with a black fabric pen, or cut stencils for fabric paint, or print them on transfer paper and press each marker on separately. Each page edge falls in the gap between markers; line up neighbouring pages by their corner crosses.

| Piece | File | Status |
|---|---|---|
| Printable marker panels + manifest (which marker is where on the flat fabric) | `tessera/pattern.py` | Working. 900 unique markers across 4 panels |
| Fake photos of a stretched, curved, tilted, blurry panel | `tessera/synthetic.py` | Working |
| Marker detection + local fabric stretch | `tessera/detect.py` | Working: **100%** detected on a 120° torso wrap, **95%** on a 160° wrap with blur and 40% stretch; recovers a known 20% stretch exactly on a flat patch |
| Colour-dot pattern: unique 3x3 colour patches, detection + decoding with lighting correction | `tessera/dots.py` | Working: 100% of decoded dots correct, even at 3 m in dim warm light |
| Random speckle pattern + SIFT matching | `tessera/speckle.py` | Working: 3,000–5,000 correct matches between frames |
| 3D ring of markers to tape-measure circumference | `tessera/measure.py` | Working: within 0.5% on test ellipses; ignores hollows the way a tape does |
| 3D body model, garment layout, renderer, multi-view triangulation | `tessera/body.py`, `garment.py`, `render.py`, `multiview.py` | Working on known cameras; estimating cameras from a real video is next (spike 3) |
| Fitting the body model (Anny) | — | Later (spike 5) |

## Docs

- `docs/open-source.md`: what we can reuse, and the license traps (SMPL is non-commercial; Anny is Apache 2.0)
- `docs/patterns.md`: marker pattern options, sizes, fabric and printing, scale
- `docs/roadmap.md`: spikes with pass marks, and the 3D plan
- `docs/prototype-v1.md`: the v1 garment, virtual test results, materials, sewing steps, and how to stand for a scan

## Layout

```
tessera/      library code
scripts/      runnable demos
tests/        pytest
docs/         design notes
outputs/      generated files (git-ignored)
```

## License

Not chosen yet; all rights reserved for now. Everything we depend on is permissive (Apache, BSD, MIT), so any license stays possible.
