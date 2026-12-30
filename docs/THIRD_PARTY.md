# Third-party models and licences

| Item | Used for | Licence |
|---|---|---|
| MediaPipe Face Landmarker and [Hair Segmenter](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) | Face, pose and hair detection. Modified: usage logging removed | Apache 2.0 |
| ONNX Runtime Web | Running the network | MIT |
| Three.js, React, Zustand | App | MIT |
| [LCM_Dreamshaper_v7](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7) | Generating the demo portrait only | MIT |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Making before/after pairs for training. Not shipped in the app | Apache 2.0 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Checking those pairs automatically. Not shipped in the app | MIT |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) photos | Test photos, never trained on. Listed with credits in [photos.csv](../ml/teacher/photos.csv), not stored here | CC BY 2.0 each |

The person in the demo portrait does not exist.

**Checked and not used** because their terms rule out commercial use or changes: Baldy, HairMapper,
FaceSynthetics, FFHQ, and MI-GAN's released weights.
