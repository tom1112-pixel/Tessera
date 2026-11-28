# Prototype v1: dot top + leg sleeves

## What it is

- **Top:** long and sleeveless, from the hip up to the armpits, with two straps. 792 colour dots on the front and back pieces.
- **Leg sleeves:** two tubes from the ankle to the top of the thigh, with a silicone gripper band so they stay up. 624 dots.
- The top covers the hip, so the leg sleeves don't need a crotch seam yet. Full leggings are v2 (needs a pattern maker for the crotch curve).
- Every 3×3 patch of dots is unique across all four pieces, so any patch the camera sees tells the software exactly where it is.

## Virtual test (`scripts/virtual_prototype.py`)

A size-M body with known measurements, wearing v1, photographed from 8 angles at 2.6 m (12 MP phone resolution). Dots found, decoded, matched across photos, rebuilt in 3D, measured.

| Measurement | True | Measured | Error |
|---|---|---|---|
| Chest | 94.3 cm | 94.4 cm | +0.16 cm |
| Waist | 82.9 cm | 83.1 cm | +0.18 cm |
| Hip | 94.4 cm | 94.6 cm | +0.19 cm |
| Thigh (left / right) | 50.9 cm | 51.1 cm | +0.18 / +0.19 cm |
| Calf | 36.1 cm | 36.5 cm | +0.35 cm |

- 1,320 of 1,416 dots rebuilt in 3D, **0 assigned to the wrong place**, median position error 0.3 mm.
- Same result for a smaller body (−15% widths: all errors ≤ 0.43 cm) and a bigger one (+15%: all ≤ 0.26 cm).
- With only 6 photos instead of 8: all errors ≤ 0.27 cm.
- Two things the test caught and fixed:
  1. **Stance.** With legs 2 cm apart, the inner thigh is hidden and the thigh read 7 cm short. Standing with feet about hip-width apart fixes it; the instructions must say so.
  2. **Gaps in a ring.** A smooth curve through the dots gives the circumference. Where dots are hidden, an ellipse fitted to the visible ones fills the gap.

### What this test does NOT prove yet (honest list)

| Simplification in the test | Real world | Next step |
|---|---|---|
| Camera positions are known | Must be worked out from the video | Bundle adjustment on the decoded dots (spike 3) |
| Scale is known | Needs the user's height or a card on the floor | Add to the capture flow |
| Body is smooth ellipses, no arms | Arms hide the sides, real bodies have hollows | Hold arms out (A-pose); test on a real person |
| Perfect colours, no folds or wrinkles | Paint colours vary, fabric bunches at the waist and knees | The real-fabric test (spike 2) |
| Person perfectly still | People sway while turning | Take frames close together; check repeatability |

## Making it

### Files (`python scripts/make_pattern_pieces.py --sizes S M L`)

| File | Use |
|---|---|
| `pieces_<size>.pdf` | One page per piece at real size. Send to a print shop / plotter (largest piece ~48 × 72 cm) |
| `a4_tiles_<size>.pdf` | Same pieces on 38 A4 pages for home printing; tape together using the crosses |
| `<piece>_<size>.svg` | 1:1 vector files, for sublimation print shops |
| `pattern_<size>.dxf` | For pattern makers and cutting software (layers: CUT, FINISHED, DOTS, TEXT) |
| `dot_layout_<size>.json` | Where every dot is on the flat fabric, used by the software |

Sizes S, M and L are graded by scaling widths 0.92 / 1.0 / 1.08. That's a rough grading. A pattern maker should check the fit before any batch is cut.

### Materials

- About 1.5 m of **white** polyester-spandex (85–90% polyester / 10–15% spandex), 4-way stretch, matte finish
- 1.2 m of silicone gripper elastic, 25 mm wide (for the leg sleeve tops)
- Polyester thread; a stretch or ballpoint needle; a serger or a sewing machine with zigzag stitch
- **Dots, choose one:**
  - Print shop: send the SVGs for **dye-sublimation** onto the fabric before cutting (best).
  - DIY: fabric paint in 4 colours (black, red, green, blue) with a 10–12 mm round foam dauber. Put the printed pattern under the fabric and dab each dot.

### Steps

1. Print the pattern. Check the 50 mm bar with a ruler.
2. Cut the pieces with the **greatest stretch running left-right** (across the body). The red arrow runs lengthwise.
3. Put the dots on, by printing or painting. Let paint cure fully, following the paint's instructions (usually heat-set with an iron through a cloth).
4. **Top:** sew front to back at both side seams (6 mm allowance, zigzag or serger). Fold the top hem 25 mm and the bottom hem 20 mm and stitch with a stretch stitch. Make the 2 straps (fold lengthwise, sew, turn) and attach them front to back over the shoulders.
5. **Leg sleeves:** fold each piece in half lengthwise and sew the long edges together; this is the inner-leg seam. Hem the ankle 20 mm. At the top, fold a 35 mm casing and sew in the gripper elastic.
6. **Check the fit:** snug everywhere with no squeezing. A tape measure over the garment should read the same as over bare skin (±0.5 cm).

### Wearing it for a scan

- Feet about hip-width apart, arms held slightly out from the body.
- Someone walks around you once with a phone at chest height, about 2–3 m away, filming slowly.
- Good, even light. Avoid strong shadows from a single window.
