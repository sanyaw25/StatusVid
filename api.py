from fastapi import FastAPI, UploadFile, File
from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
from model import Model
from test import test  # your modified test.py
import tempfile
import math
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Anomaly Detection API")

# Load STEAD tiny model
model_stead = Model(ff_mult=1, dims=(32,32), depths=(1,1))
model_stead.load_state_dict(torch.load("saved_models/888tiny.pkl", map_location=device))
model_stead.eval().to(device)

# Dataset wrapper for a single video
class SingleVideoDataset(Dataset):
    def __init__(self, features):
        self.features = features
    def __len__(self):
        return 1
    def __getitem__(self, idx):
        return torch.tensor(self.features, dtype=torch.float32), torch.tensor(0)

def extract_score(item):
    """
    Safely extract numeric score from item returned by test().
    Handles:
    - float
    - tuple (score, something_else)
    """
    if isinstance(item, tuple):
        return float(item[0])
    return float(item)

def sanitize_score(score: float) -> float:
    """
    Ensure score is JSON serializable.
    Converts NaN or inf to 0.0, clamps score to [0.0, 1.0].
    """
    if math.isnan(score) or math.isinf(score):
        logger.warning(f"Invalid score {score} detected. Replacing with 0.0")
        return 0.0
    return max(0.0, min(1.0, score))

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as tmp:
        tmp.write(await file.read())
        file_location = tmp.name

    # Load features
    features = np.load(file_location)

    # DataLoader for single video
    loader = DataLoader(SingleVideoDataset(features), batch_size=1)
    
    # Run STEAD
    scores = test(loader, model_stead, args=None, device=device, main=False)
    
    # Extract numeric score
    if isinstance(scores, list):
        video_score = extract_score(scores[0])
    else:
        video_score = extract_score(scores)

    # Sanitize before returning JSON
    video_score = sanitize_score(video_score)
    status = "Anomaly" if video_score >= 0.5 else "Normal"

    return {
        "video": file.filename,
        "status": status,
        "score": video_score
    }
