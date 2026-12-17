# AIMA local research prototype

A local browser application that runs the three representative models on newly traced photographs: capture or upload, outline editing with automatic proposals, scoring and explanation. It runs on one Mac; the interface and fonts are local and no cloud service is used.

**It cannot run from this repository alone.** Startup verifies a private full-cohort model bundle (`prototype/artifacts/aima_prototype_fit_v2/`), the pinned MobileNetV3-Small weights and the research study records before any inference. Those are kept private with the participant data.

## Layout

| File | Role |
| --- | --- |
| [`server.py`](server.py) | HTTP routes for the local interface |
| [`service.py`](service.py) | Screening session: images, confirmed outlines, scoring |
| [`imaging.py`](imaging.py) | Decoding, orientation, rendering and mask geometry in native pixels |
| [`inference.py`](inference.py) | Eyelid colour features, nail canvas embedding and the three model scores |
| [`runtime.py`](runtime.py) | Resolves the exact research modules the models were built with |
| [`registered.py`](registered.py) | Recognizes study photographs and uses their archived research rendering |
| [`segmentation.py`](segmentation.py) | Loads the U-Net checkpoints for automatic outline proposals |
| [`evaluation.py`](evaluation.py) | Shows saved held-out results, separately from the full-cohort fits |
| [`demo.py`](demo.py) | The cleared panel example |
| [`fit.py`](fit.py) | The one-time, authorized full-cohort fit that produced the bundle; it refuses to overwrite an existing bundle |
| [`static/`](static/) | Acquisition screens, outline editor and charts |
| [`test_segmentation.py`](test_segmentation.py) | Tests that run without private data |

## Operating cutoffs

Each card compares a score with its inclusive cutoff: eyelid 0.5, nail 0.5613907305646393, fusion 0.460649976963491. These come from the held-out evaluation; the bundle's models are separate full-cohort fits of the same pipelines.

## Image inputs

Polygon vertices refer to native pixel centres. Numerical inference uses full-resolution rasters and 8-bit binary masks. New eyelid DNGs use their oriented embedded JPEG preview; new HEICs use the macOS ColorSync sRGB render. Single-frame 8-bit RGB JPEG, PNG and TIFF are also accepted. The nail branch requires an embedded ICC profile or explicit sRGB designation. Uploads are limited to 64 MiB and 50 megapixels.
