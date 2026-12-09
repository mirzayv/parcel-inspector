# Parcel Inspector

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mirzayv/parcel-inspector/blob/main/train_yolo.ipynb)

A YOLOv8 model and a small web app that look at a parcel through a webcam, count the boxes in view and flag damage: holes, rips and water stains. It is the computer-vision half of a delivery-tracking idea: a carrier photographs a parcel at hand-off, and the inspection result becomes part of the shipment's history.

![Live demo: a cardboard box with a hole](docs/images/live_demo_damage.webp)

## How it works

1. **Detect.** A YOLOv8n model fine-tuned on parcel photos finds four classes: `package`, `hole`, `rip`, `wet`.
2. **Link damage to parcels.** Each damage box is attached to the parcel box that contains its centre. The model sometimes draws a parcel box that stops short of the edge, so damage just outside a box goes to the nearest parcel. That way the app can say "3 parcels, 1 damaged" rather than just listing boxes.
3. **Serve.** A FastAPI endpoint takes an image and returns the report as JSON (and an annotated JPEG if asked). The browser page streams webcam frames to it about twice a second and draws the boxes.

```
POST /inspect   (multipart image)  ->  {"status": "damaged", "parcels": 1, "damaged_parcels": 1, "findings": ["hole"], "boxes": [...]}
```

## Training

- Dataset: [Apizee DamagedPackages](https://universe.roboflow.com/apizedamagedboxes/apizee_damagedpackages), Roboflow Universe, CC BY 4.0. About 2,490 images: 2,002 train, 239 valid, 249 test.
- Model: YOLOv8n pretrained on COCO, 50 epochs at 640 px on a Colab T4 (about 30 minutes).
- Notebook: [`train_yolo.ipynb`](train_yolo.ipynb). The Roboflow key is read from Colab Secrets, never from the code.

### Results on the held-out test split

| Class | AP50 |
|---|---|
| package | 0.971 |
| hole | 0.799 |
| wet | 0.755 |
| rip | 0.106 |
| **all (mAP50)** | **0.658** (mAP50-95 0.430) |

![Training curves](docs/images/training_curves.png)

## What real-world testing showed

I tested the model with my own webcam and boxes, which it had never seen.

- A brown cardboard box was found at 91–93% confidence, and a finger-sized hole in it at 60–69%.
- Running inference at 960 px instead of the 640 px used in training raised the score on that small hole from 0.41 to 0.60, so the app infers at 960.
- A white glossy paper bag was still recognised as a parcel, but a hole in it was missed entirely. The training data is almost all brown cardboard, so this is a domain gap rather than a threshold problem.
- `rip` is the weakest class (test AP50 0.106). The app shows rips from 20% confidence, against 30–35% for the other classes, but most real tears are still missed.

## Next steps

- Add 50 or more of my own labelled photos (paper bags, torn boxes, phone camera lighting) and retrain.
- Try YOLOv8s and 100 epochs: validation mAP was still climbing at epoch 50.
- Send each inspection result to the delivery tracker as a tracking event.

## Run it locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# put the trained weights at weights/best.pt (from the notebook's last cell)
.venv/bin/uvicorn app.main:app --port 8010
```

Open http://localhost:8010 in Chrome and press **Start camera**, or upload a photo.

```bash
.venv/bin/pip install pytest && .venv/bin/python -m pytest -q tests
```
