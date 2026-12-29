# Strand

Live hair and beard try-on in the browser. Point a phone at your face, pick a style, and see it on
you as you move. Video never leaves the device.

**Status: phase 0, speed check.** The network in this version is *untrained*. The page tracks your
head, places a 3D hair shape, and runs a network of the planned size on every frame to measure
speed. The dark cap you see is a placeholder, not the finished look.

[Open the speed check](https://dhruvitmungra.github.io/strand/)

## How it works

1. MediaPipe finds the face, head pose and existing hair.
2. Three.js draws a simple 3D hair shape locked to the head. It says *where* hair goes, which way
   strands run and how deep they are.
3. The Strand network (about 1.8 million parameters, written from scratch) paints that area. After
   training it will also remove the hair or beard you already have.
4. The result is blended into the video. The rest of the face stays real camera pixels.

Frames stay on the GPU between steps 2 and 4: our WebGPU shaders and ONNX Runtime Web share one
device.

## Plan

| Phase | Question it answers | Continue if |
|---|---|---|
| **0. Speed check** | Can a phone browser run this live? | About 20 fps or more for the whole pipeline |
| 1. Teacher samples | Are the training pictures good enough? | Most of about 200 samples look real |
| 2. One haircut | Does it work end to end? | It runs live on a phone |
| 3. Blind test | Can people tell? | At least 40% of generated clips are judged real |
| 4 to 6 | More styles, product features, case study | |

## Repository

```
apps/web/   React + TypeScript app
ml/         PyTorch network, ONNX export, training notes
docs/       Decisions and privacy
```

Everything is built and tested in GitHub Actions. To run it yourself:

```bash
PYTHONPATH=ml python ml/export/export_onnx.py --out apps/web/public/models
cd apps/web
npm ci
npm run vendor
npm run dev
```

## Documents

- [Privacy](docs/PRIVACY.md)
- [Decision 1: 3D guide plus a small painting network](docs/adr/0001-guided-painter.md)
- [Decision 2: keep frames on the GPU](docs/adr/0002-gpu-pipeline.md)
- [Training on free resources](ml/TRAINING.md)
- [Third-party models and licences](docs/THIRD_PARTY.md)
