import torch
import torch.nn as nn
import librosa
import numpy as np
import os

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# EXACT SAME CRNN MODEL USED DURING TRAINING
# ----------------------------
class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.gru = nn.GRU(
            input_size=64,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = self.cnn(x)          # (B, C, F, T)
        x = x.mean(dim=2)        # (B, C, T)
        x = x.permute(0, 2, 1)   # (B, T, C)
        _, h = self.gru(x)
        return self.fc(h[-1])


# ----------------------------
# LOAD MODEL
# ----------------------------
model = CRNN()
model.load_state_dict(torch.load("model.pt", map_location=device))
model.to(device)
model.eval()


# ----------------------------
# AUDIO PREPROCESSING
# ----------------------------
SR = 16000
MAX_LEN = 8 * SR
N_MELS = 64

def preprocess(audio_bytes):

    temp_file = "temp.wav"

    with open(temp_file, "wb") as f:
        f.write(audio_bytes)

    y, _ = librosa.load(temp_file, sr=SR)

    if len(y) < MAX_LEN:
        y = np.pad(y, (0, MAX_LEN - len(y)))

    y = y[:MAX_LEN]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_mels=N_MELS
    )

    mel = librosa.power_to_db(mel, ref=np.max)

    mel = np.expand_dims(mel, axis=0)
    mel = np.expand_dims(mel, axis=0)

    return torch.tensor(mel, dtype=torch.float32)


# ----------------------------
# ROUTES
# ----------------------------
@app.get("/")
def home():
    return {"message": "Horn Detection Backend Running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    audio_bytes = await file.read()
    tensor = preprocess(audio_bytes).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    label = "Legal" if pred == 0 else "Illegal"

    return {
        "prediction": label,
        "confidence": round(confidence, 4)
    }
