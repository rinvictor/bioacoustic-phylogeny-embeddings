"""
Extrae embeddings usando AST (Audio Spectrogram Transformer).
Modelo: MIT/ast-finetuned-audioset-10-10-0.4593 (768 dims, CLS token).
Entrenado en AudioSet — audio genérico, sin texto contrastivo (a diferencia de CLAP).

Uso: python embed_ast.py
Salida: embeddings/ast_embeddings.npy  (N × 768, float32)
"""

import csv
import numpy as np
import soundfile as sf
import librosa
import torch
from pathlib import Path
from transformers import ASTFeatureExtractor, ASTModel

BASE = Path(__file__).parent
SR_AST = 16000  # sample rate requerido por AST
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
BATCH = 8


def load_metadata():
    with open(BASE / "meta/metadata.csv") as f:
        return list(csv.DictReader(f))


def embed_ast(rows):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[embed_ast] Cargando {MODEL_ID} en {device}...")
    feature_extractor = ASTFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTModel.from_pretrained(MODEL_ID).to(device)
    model.eval()

    # Pre-cargar todos los audios (resampleados a 16kHz)
    print(f"[embed_ast] Cargando {len(rows)} clips...")
    audios = []
    for i, row in enumerate(rows):
        path = BASE / row["file"]
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR_AST:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR_AST)
        # Limitar a 10s para consistencia (AST trunca/padea internamente)
        audio = audio[: SR_AST * 10]
        audios.append(audio)
        if (i + 1) % 200 == 0:
            print(f"  cargados {i+1}/{len(rows)}")

    # Inferencia en batches
    print(f"[embed_ast] Inferencia en batches de {BATCH}...")
    embeddings = []
    n = len(audios)
    for start in range(0, n, BATCH):
        batch = audios[start:start + BATCH]
        inputs = feature_extractor(
            batch,
            sampling_rate=SR_AST,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.no_grad():
            out = model(**inputs)
            # pooler_output: (B, 768) — linear sobre el CLS token
            emb = out.pooler_output.cpu().numpy().astype(np.float32)
        embeddings.append(emb)
        if (start + BATCH) % 200 == 0 or start + BATCH >= n:
            print(f"  {min(start + BATCH, n)}/{n}")

    return np.vstack(embeddings)


if __name__ == "__main__":
    out_path = BASE / "embeddings/ast_embeddings.npy"
    if out_path.exists():
        print(f"[embed_ast] Ya existe {out_path} — borra para re-calcular")
    else:
        rows = load_metadata()
        emb = embed_ast(rows)
        np.save(str(out_path), emb)
        print(f"[embed_ast] {emb.shape} → {out_path}")
