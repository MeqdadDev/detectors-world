# Roadmap

Written 27 December 2026, against v1.0.1. The **Checked** columns say **tested** when something was run
while writing this plan, and **read** when it only comes from documentation, package listings or issue
reports. See [What was checked](#what-was-checked) for the limits of those tests.

## Summary

1. **The package works with today's newest MediaPipe and OpenCV**, on Windows. CI hasn't confirmed that
   on Linux or macOS, because it last ran before they were released.
2. **1.0.2 makes CI trustworthy**: a weekly run, the oldest and newest versions, and no silent skips.
3. **Mac users need a recent system.** MediaPipe's current Mac library is built for macOS 15, which the
   documentation doesn't say.
4. **The best new features are gestures and objects.** Both run with the installed MediaPipe and fit
   the `detect()` style.
5. **uv, Poetry, PDM and Pipenv already work** and only need documentation. conda is blocked, because
   MediaPipe itself isn't on conda-forge.

Sizes are relative: **S** is a small change, **M** is several connected changes, **L** is a project of
its own.

## Releases

### 1.0.2: maintenance

**Status:** released 1 January 2027. No change to how the package behaves. CI now passes on Linux, Windows
and macOS, including Linux ARM64 and Windows ARM64.

| Change | Why | Size | Checked |
|---|---|---|---|
| Run the tests weekly | MediaPipe had five releases in the eight weeks after CI last ran, and new users get the newest one | S | Read |
| Test the oldest allowed versions in CI | Nothing checks that the limits in `pyproject.toml` stay true. Today they are: MediaPipe 1.2.0, OpenCV 4.8.0 and NumPy 1.23.0 pass | S | Tested |
| Add Linux ARM64 and Windows ARM64 to CI | MediaPipe supports both, and GitHub's ARM runners are free for public repositories. Both resolve | S | Resolving tested, running not |
| Test Python 3.10 and 3.14 on Windows and macOS | Only 3.13 is covered. Both pass on Windows | S | Windows tested |
| Fail in CI when a sample image can't be downloaded | In 1.0.1 those tests skip, so CI could pass without testing detection. The 1.0.1 release run did not skip any | S | Read |
| Document the real macOS requirement | MediaPipe 1.3 and later are built for macOS 15, and 1.2 for macOS 14, although the package is labelled macOS 11. OpenCV 5.1 also needs macOS 15 | S | Library files inspected, not run |
| Document that Windows ARM64 needs Python 3.11 | NumPy has no Windows ARM64 build for Python 3.10 | S | Tested (resolving) |
| Document Smart App Control on Windows 11 | It can block MediaPipe's unsigned library with `WinError 4551` ([mediapipe#6390](https://github.com/google-ai-edge/mediapipe/issues/6390)) | S | Read |
| Add uv, Poetry, PDM, Pipenv and pixi install steps | Most already work, but the documentation only shows pip | S | See [Package managers](#package-managers) |
| Update the GitHub Actions versions | The current ones target Node.js 20, which GitHub has deprecated and warns about on every run | S | Read |

GitHub turns off scheduled runs in public repositories after 60 days without activity. The release
steps should include a check that the weekly run is still on.

### 1.1.0: more from the current detectors

These use models the package already downloads, apart from the long-range face model.

| Change | Why | Size | Checked |
|---|---|---|---|
| Draw on flipped frames made with `frame[:, ::-1]` | Detection works, but drawing stops with an unclear OpenCV error. `cv.flip(frame, 1)` works. The same happens with `rgb[..., ::-1]` | S | Tested |
| `Face(range="full")` for faces further away | The current model is for about 2 m. In one test, the full-range model still found a face shrunk to a quarter size, and the current one didn't. 1.1 MB | S | Tested |
| `visibility` for pose landmarks | Tells a hidden elbow from a visible one, which the exercise counter needs | S | Tested |
| Real-world 3D positions, in meters, for hand and pose | Angles and distances that depend less on where the camera is | S | Tested |
| Face expressions, such as smile and blink scores | MediaPipe gives 52 scores from the model already in use. Blink and smile projects become a few lines | M | Tested |

New values go in new fields, so existing code keeps working.

### 1.2.0: new detectors

| Change | Why | Size | Checked |
|---|---|---|---|
| `"gesture"`: hand landmarks plus a gesture name, such as thumb up or victory | The most natural next step for hand projects. 8.4 MB, about 33 ms per frame | M | Tested, see below |
| `"object"`: boxes with a name and score, for 80 everyday object types | Opens up counting and tracking projects beyond people, and it fits `detect()` directly. EfficientDet-Lite0: 7.3 MB, about 38 ms per frame | M | Tested |

- **Gesture has a known crash.** With two or more hands, MediaPipe can occasionally fail after some
  minutes, and the recognizer must then be recreated
  ([mediapipe#6396](https://github.com/google-ai-edge/mediapipe/issues/6396), open). Three 50-second
  runs with two hands didn't trigger it. The new detector should recreate itself when this happens,
  or wait for Google's fix.
- **Google's more accurate object model, RF-DETR Nano, is too slow for live video on a CPU**: 55 MB and
  about 267 ms per frame. It could be an option for photos later.

### 1.3.0: people and backgrounds

| Change | Why | Size | Checked |
|---|---|---|---|
| `"segment"`: separate people from the background | Background blur and replacement. 0.2 MB, about 7 ms per frame. It returns a mask, not a list, so the API needs some design | M | Tested |
| `"holistic"`: body, both hands and face together | One detector instead of three. 13.7 MB, about 33 ms per frame, one person only. On the test photo it found the body and hands, but not the face | M | Tested |

For masks, copy the data out of MediaPipe before returning it. Reading it later could crash Python
before MediaPipe 1.4 ([mediapipe#6411](https://github.com/google-ai-edge/mediapipe/issues/6411)).

### 2.0.0: remove the 0.x names

**When:** at least six months after 1.0.0, so not before May 2027. The warnings already say 2.0.

| Removed | Use instead |
|---|---|
| `DetectorCreator` and `getDetector()` | `create_detector()` |
| `sourceFrame`, `drawOnHand`, `drawOnFace`, `drawOnPose` | `frame`, `draw` |
| `handsMax`, `facesMax`, `detectionConfidence`, `trackingConfidence` | `max_hands`, `max_faces`, `detection_confidence`, `tracking_confidence` |
| `drawingColor`, `drawingSize`, `drawingThickness`, `drawingCircleRadius` | `color`, `radius`, `thickness`, `radius` |
| `handsNumber`, counting from 1 | `hand`, counting from 0 |
| `upperBody`, `faceDistanceLevel` | Nothing. They already have no effect |
| 0.x positional options, such as `Hand(1)` | Named options |

Size **S**: the translation code is one decorator with its own test file, so it comes out cleanly
(read, not tried). Python's usual error for an unknown name is enough afterwards. Dropping
Python 3.10, whose official support ended in October 2026, belongs in a feature release and
doesn't have to wait for 2.0.

### Not planned

- **Image classification and embedding.** They describe a whole picture, rather than finding something in it.
- **Interactive segmentation and mask tracking.** They need the user to point at something first.
- **Text, audio and language models.** MediaPipe has them, but this package is for images.
- **GPU support.** It would need testing on hardware that CI doesn't have.

## Package managers

| Tool | Today | What to do | Size | Checked |
|---|---|---|---|---|
| pip | Works | Nothing | - | Tested |
| uv | Resolves on Windows, Linux and Apple silicon | Document `uv add detectors-world` | S | Tested |
| Poetry | Resolves | Document `poetry add detectors-world` | S | Tested |
| PDM, Pipenv | Resolve | Document `pdm add` and `pipenv install` | S | Tested |
| pixi | Should install from PyPI | Document `pixi add --pypi detectors-world` | S | Read |
| **conda, mamba** | **Not available** | Wait, see below | L | Read |

### conda-forge

A conda-forge package can only depend on other conda-forge packages, and **MediaPipe isn't there**. In
2023 Google said that conda-forge
[wasn't on its roadmap](https://github.com/google-ai-edge/mediapipe/issues/4647). Packaging MediaPipe
means maintaining a large compiled library with frequent releases, so this isn't recommended.

Until that changes, document the route that needs no new package: create a conda environment, then run
`pip install detectors-world` inside it. Once MediaPipe arrives on conda-forge, adding this package is
a small job (**S**), because it is pure Python.

## Reaching more people

- **A Google Colab notebook** for photos, so people can try it with nothing installed. (S, not tried)
- **Two short GIFs** for gestures and objects when 1.2.0 is released. (S)

## Documentation site

Material for MkDocs, which builds the site, stops getting updates on 5 May 2027. Its makers recommend
moving to Zensical, which reads the same `mkdocs.yml`. Try it before then. (S to M, read only)

## Order of work

1. 1.0.2: reliable tests first, so later changes are safer.
2. 1.1.0: small additions to the current detectors.
3. 1.2.0: gestures and objects.
4. 1.3.0: segmentation and holistic, if users ask for them.
5. 2.0.0: from May 2027.

## What was checked

- **Tests.** All 54 passed, with none skipped, on Windows x64 in fresh environments: Python 3.10, 3.13
  and 3.14 with MediaPipe 1.5.0 and OpenCV 5.1.0.95, and Python 3.10 with MediaPipe 1.2.0,
  OpenCV 4.8.0.74 and NumPy 1.23.0. Nothing was run on Linux, macOS or ARM.
- **New detectors.** Each was called directly through MediaPipe, on both 1.2.0 and 1.5.0 except RF-DETR
  Nano (1.5.0 only), using three of Google's sample photos. Speeds are from one Windows computer's CPU
  at 640x480. No live camera was used, accuracy wasn't measured, and the photos show no named gesture.
- **Installing.** uv resolved 1.0.1 for Python 3.10, 3.13 and 3.14 on Linux and Windows (x64 and ARM64)
  and Apple silicon, except Python 3.10 on Windows ARM64. Intel Macs fail on every version, as
  documented. Poetry, PDM and Pipenv were run on Windows only. This checks versions, not running.
- **macOS versions** come from the minimum version stored inside MediaPipe's library files. Whether an
  older macOS fails completely wasn't tested.
- **Everything marked read** comes from Google's MediaPipe pages, release notes and issues, PyPI,
  conda-forge and GitHub's documentation, all on 27 December 2026.
