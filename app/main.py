"""FastAPI service: POST an image, get back the parcel report and an annotated JPEG."""
import base64
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .inspector import ParcelInspector

app = FastAPI(title="Parcel Inspector")
inspector = ParcelInspector()
DEBUG_FRAME = os.getenv("DEBUG_FRAME")
STATIC = __file__.replace("main.py", "static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(f"{STATIC}/index.html")


@app.get("/health")
def health():
    return {"ok": True, "classes": list(inspector.model.names.values())}


@app.post("/inspect")
async def inspect(file: UploadFile = File(...), annotate: bool = True):
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image is larger than 8 MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Not an image")
    if DEBUG_FRAME:
        cv2.imwrite(DEBUG_FRAME, image)  # keeps only the latest frame, for offline debugging
    report = inspector.inspect(image)
    if annotate:
        ok, jpg = cv2.imencode(".jpg", inspector.draw(image, report), [cv2.IMWRITE_JPEG_QUALITY, 85])
        report["annotated"] = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
    return report
