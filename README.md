# AutoGameAssets

Minimal local tooling for generating and post-processing 2D game assets.

This repository keeps the executable sprite pipeline from Agent Sprite Forge and the new `video_motion` workflow for Dreamina/Seedance-generated action videos. Large generated run outputs stay local under `runs/` and are ignored by Git.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional external tool for online video generation:

```powershell
curl -s https://jimeng.jianying.com/cli | bash
dreamina login
```

## Quick Commands

Inspect the sprite processor:

```powershell
python generate2dsprite.py process-video --help
python video2spritesheet.py extract --help
```

Process an existing Dreamina/Seedance source video:

```powershell
python generate2dsprite.py process-video `
  --input runs\my-action\source-video.mp4 `
  --output-dir runs\my-action\extract-video-motion `
  --frames 8 `
  --cell-size 256 `
  --bg-color "#00FF00" `
  --segmentation-mode edge_safe
```

Run the bundled fixture:

```powershell
python generate2dsprite.py process-video `
  --input tests\fixtures\video-motion\reference-walk-seedance2\source-video.mp4 `
  --output-dir runs\reference-walk-fixture `
  --frames 8 `
  --cell-size 256 `
  --bg-color "#00FF00" `
  --debug-mask-layers
```

## Repository Layout

- `generate2dsprite.py` - root compatibility entrypoint for the sprite processor.
- `video2spritesheet.py` - root compatibility entrypoint for the video-motion extractor.
- `skills/generate2dsprite/` - skill docs, prompt references, and deterministic processors.
- `fixtures/reference-character.png` - local character reference used during development.
- `tests/fixtures/video-motion/` - small canonical video fixture for regression checks.

## Notes

- `video_motion` defaults to `edge_safe` segmentation. It removes edge-connected chroma background, then conservatively carves high-confidence closed internal green-screen islands such as halo centers and desk gaps.
- `pipeline-meta.json` records `requested_bg_color`, `observed_bg_color`, `segmentation_mode`, `effective_threshold`, internal-hole settings, alpha-hole QA, and internal background residue QA.
- Dreamina CLI is intentionally not a Python dependency; it is an external authenticated generator.
