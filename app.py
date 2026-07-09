from fastapi import FastAPI, UploadFile, File, HTTPException
from transformers import Wav2Vec2Model, Wav2Vec2Processor

import torch
import numpy as np
import librosa
import soundfile as sf
import io

MODEL_NAME = "facebook/wav2vec2-base"

SAMPLE_RATE = 16000
MAX_AUDIO_SECS = 8
MAX_W2V_FRAMES = 249

app = FastAPI(
    title="MindVoice Wav2Vec Service",
    version="1.0.0"
)

print("=" * 80)
print("Loading Wav2Vec2 model...")
print("=" * 80)

processor = Wav2Vec2Processor.from_pretrained(
    MODEL_NAME,
)

model = Wav2Vec2Model.from_pretrained(
    MODEL_NAME,
)

model.eval()

print("✅ Wav2Vec2 loaded successfully")


@app.get("/")
def root():
    return {
        "message": "MindVoice Wav2Vec Service"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME
    }


@app.post("/embedding")
async def embedding(file: UploadFile = File(...)):
    try:

        audio_bytes = await file.read()

        audio, sr = sf.read(io.BytesIO(audio_bytes))

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sr != SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=SAMPLE_RATE,
            )

        max_samples = SAMPLE_RATE * MAX_AUDIO_SECS

        if len(audio) > max_samples:
            audio = audio[:max_samples]

        inputs = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=False,
        )

        with torch.no_grad():
            outputs = model(**inputs)

        embedding = outputs.last_hidden_state.squeeze(0).cpu().numpy()

        T = embedding.shape[0]

        if T >= MAX_W2V_FRAMES:
            embedding = embedding[:MAX_W2V_FRAMES]
        else:
            embedding = np.pad(
                embedding,
                ((0, MAX_W2V_FRAMES - T), (0, 0)),
            )

        return {
            "shape": list(embedding.shape),
            "first_vector": embedding[0][:10].tolist(),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )