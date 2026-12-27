"""Downloads the optional face recognition model (SFace, 37 MB) from the OpenCV project."""
import hashlib
import urllib.request

from vision import MODELS

URL = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"
SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

if __name__ == "__main__":
    data = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("The download is damaged or has changed. Nothing was saved.")
    (MODELS / "sface.onnx").write_bytes(data)
    print("Saved models/sface.onnx")
