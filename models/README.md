| File | What it is | Where it comes from |
|---|---|---|
| `mask.tflite` | Mask classifier | Made by `train_mask_model.py`. Test results are in `metrics.json`. |
| `yunet.onnx` | Face finder (YuNet) | [OpenCV Zoo](https://huggingface.co/opencv/face_detection_yunet), MIT license |
| `sface.onnx` | Face recognition (SFace), optional | Downloaded by `get_face_model.py`, Apache 2.0 license |
