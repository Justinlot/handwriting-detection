import string
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.betterCnn import BetterCNN

CLASSES = list(string.ascii_uppercase + string.digits)

model = BetterCNN()
model.load_state_dict(torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True))
model.eval()

app = FastAPI(title="Handwriting detection")
# Allow the page to be opened via VS Code Live Server (port 5500) as well
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (5500, 8001)],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


def to_mnist(img):
    """Same preprocessing as in training-data-generation/build_dataset.ipynb:
    black-on-white image -> 28x28 float, white-on-black, aspect kept, 20px box."""
    inv = 255 - img
    ys, xs = np.nonzero(inv > 30)
    if len(xs) == 0:
        raise HTTPException(400, "Das Bild ist leer")
    inv = inv[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = inv.shape
    s = 20.0 / max(h, w)
    inv = cv2.resize(inv, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.uint8)
    y, x = (28 - inv.shape[0]) // 2, (28 - inv.shape[1]) // 2
    out[y:y + inv.shape[0], x:x + inv.shape[1]] = inv
    return out / 255


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/predict")
def predict(image: bytes = Body(media_type="image/png")):
    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE) if image else None
    if img is None:
        raise HTTPException(400, "Ungültiges Bild")
    x = torch.tensor(to_mnist(img), dtype=torch.float32)[None, None]  # (1, 1, 28, 28)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    confidence, idx = probs.max(0)
    return {"prediction": CLASSES[idx.item()], "confidence": confidence.item()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
