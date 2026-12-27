# Smart Safety System

Watches a camera and checks if people wear a face mask properly. Results appear on a live dashboard.

![Dashboard](docs/dashboard.png)

## What it does

- Finds faces and marks each one: **Proper Mask**, **Improper Mask**, **No Mask** or **Unsure**
- Recognises people you have registered (optional)
- Saves one event per visit, with a photo of each violation, in SQLite
- Shows live video, results by hour and results by person
- Warns you after several violations within a minute, on screen and by email if you turn that on

## Run it

You need Python 3.10 or newer. The trained mask model is included.

```bash
pip install -r requirements.txt
python get_face_model.py     # optional: only to recognise people by name (37 MB)
python app.py                # open http://localhost:5000
```

To use a video file or network camera in place of the webcam:

```bash
CAMERA=my_video.mp4 python app.py
```

Other settings are in [config.py](config.py).

## How it works

1. **YuNet** finds the faces.
2. A small **MobileNetV3** network, fine-tuned for this project, looks at each face.
3. **SFace** compares the face with registered people. Only number vectors are saved for them, not their photos.
4. A result counts only when it stays the same for 3 frames. This stops one person from being logged 30 times a second.

## How good is it?

Trained on the public "Face Mask Detection" dataset (853 photos). Tested on 482 faces from 162 photos the model never saw. Faces from the same photo are never in both training and testing.

| Result | F1 score | Test faces |
|---|---|---|
| Proper Mask | 0.976 | 395 |
| No Mask | 0.917 | 70 |
| Improper Mask | **0.526** | 17 |
| All (accuracy) | 95.0% | 482 |

"Improper Mask" is weak because the dataset has very few examples. With the face finder included, 386 of the 482 faces were found, and 345 got the right label. Many missed faces are small or far away.

To train it again: `pip install -r requirements-train.txt`, then `python train_mask_model.py path/to/dataset`.

## API

| Address | Returns |
|---|---|
| `GET /video_feed` | Live video |
| `GET /api/stats` | Counts for the last 5 minutes |
| `GET /api/events?limit=50` | Latest events |
| `GET /api/hourly`, `GET /api/persons` | Today by hour, and results by person |
| `GET /api/snapshot/<id>` | Photo of a violation |
| `POST /api/register_face` | Form with `name` and `image` |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Limits

- There is **no login**, so it only accepts connections from your own computer. Add a login before you share it.
- It stores photos and names. Ask people first, and check your local privacy law.
- Recognising people who wear a mask is less reliable. This was not measured.
- Email alerts and a real webcam were not tested. The live check used a video file.
