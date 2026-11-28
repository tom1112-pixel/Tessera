# Open-source building blocks

What we can reuse at each stage, and whether the license lets a startup ship it.
"Commercial OK" means we can use it in a paid product without buying a license.
Licenses checked November 2026. Check again before shipping anything.

## Recommended stack

| Stage | Pick | License | Commercial OK | Why |
|---|---|---|---|---|
| Markers: print + detect | OpenCV ArUco (`cv2.aruco`) | Apache 2.0 | Yes | Already in use. 1,000 unique 4x4 ids, fast, robust |
| Markers, alternative | AprilTag 3 | BSD-2 | Yes | More robust to blur, but only 587 ids in 36h11 |
| 3D from phone video | Our own: OpenCV `solvePnP` + SciPy `least_squares` bundle adjustment | Apache 2.0 / BSD | Yes | Markers already give exact matches between frames, so we don't need a full photogrammetry engine |
| 3D, if we need dense surface | COLMAP | BSD-3 (core) | Yes, with care | Some optional third-party parts are GPL/AGPL. Build without them |
| 3D, GUI for experiments | Meshroom / AliceVision | MPL 2.0 | Yes (keep changes to their files open) | Good for eyeballing scans, not for the product |
| Body model (avatar + gap filling) | **Anny** (NAVER LABS, 2025) | Apache 2.0 | **Yes** | Built from MakeHuman + WHO stats, no scan data. `pip install anny` |
| Body landmarks in 2D | MediaPipe Pose | Apache 2.0 | Yes | Finds crotch, ankles, shoulders, to know which marker band is the waist |
| Measurement definitions | SMPL-Anthropometry (DavidBoja) | MIT | Code yes, but it runs on SMPL | Copy the *definitions* (which landmarks, which slices), re-implement on Anny or on our marker bands |
| Body shapes and assets | MakeHuman | Code AGPL, assets CC0 | Assets yes; don't ship their code | Anny already packages what we need from it |

## Things to avoid, or pay for

| Thing | Problem |
|---|---|
| **SMPL / SMPL-X / STAR / SUPR** | The model license is for non-commercial research only. Commercial licenses are sold through Meshcapade (micro tier about €1,500 a year for the body model). Most "image to body" research code (HMR 2.0, SMPLer-X, etc.) depends on SMPL, so it inherits this. |
| BEDLAM and other MPI datasets | Non-commercial, and they also forbid training models for commercial use |
| OpenMVS | AGPL (verify). Using it inside a hosted service would force us to open our code |
| StretchSense sensors | Commercial hardware. Fine to buy for the sensor-garment path, but not open |

## Where the open-source gaps are (what we'd actually build)

1. **Marker-to-body fitting.** Nobody ships "markers on a stretchy garment, then 3D, then tape measurements". This is our core code.
2. **Marker-band to measurement mapping.** Which ring of markers is the waist depends on the wearer's height and how the garment sits. Needs landmarks (MediaPipe) plus the body model.
3. **Garment design.** Which fabric, print method, marker size and pitch survive stretching and washing. This is physical testing, not code.

## Links

- OpenCV ArUco: https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html
- AprilTag: https://github.com/AprilRobotics/apriltag
- COLMAP: https://github.com/colmap/colmap
- Meshroom: https://github.com/alicevision/Meshroom
- Anny: https://github.com/naver/anny , paper https://arxiv.org/abs/2511.03589
- SMPL licenses: https://smpl.is.tue.mpg.de/ , Meshcapade pricing https://meshcapade.com/assets/body-models
- SMPL-Anthropometry: https://github.com/DavidBoja/SMPL-Anthropometry
- MakeHuman license: https://static.makehumancommunity.org/about/license.html
