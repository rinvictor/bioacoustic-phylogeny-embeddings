"""
Extrae embeddings usando BEATs fine-tuneado en bioacústica por Earth Species Project.
Modelo: esp_aves2_naturelm_audio_v1_beats (768d) — encoder de NatureLM-audio v1.
Entrenado específicamente en sonidos de animales; arquitectura BEATs (Microsoft).

Referencia: Miron et al. 2025 "What Matters for Bioacoustic Encoding" (ICLR 2026)

Uso: python embed_beats_bio.py
Salida: embeddings/beats_bio_embeddings.npy  (N × 768, float32)
"""

import csv
import numpy as np
import soundfile as sf
import librosa
import torch
from pathlib import Path

BASE    = Path(__file__).parent
SR      = 16000   # BEATs espera 16 kHz
MAX_S   = 10      # máximo 10 segundos por clip
MODEL_ID = "esp_aves2_naturelm_audio_v1_beats"


def load_metadata():
    with open(BASE / "meta/metadata.csv") as f:
        return list(csv.DictReader(f))


def embed_beats_bio(rows):
    import avex

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[embed_beats_bio] Cargando {MODEL_ID} en {device}...")
    model = avex.load_model(MODEL_ID, device=device)
    model.eval()

    embeddings = []
    n = len(rows)
    for i, row in enumerate(rows):
        path = BASE / row["file"]
        try:
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
            audio = audio[: SR * MAX_S]
            if len(audio) < 512:
                audio = np.zeros(SR, dtype=np.float32)

            with torch.no_grad():
                t   = torch.from_numpy(audio).unsqueeze(0).to(device)  # (1, T)
                out = model.batch_inference(t)                           # (1, frames, 768)
                emb = out.mean(dim=1)                                    # (1, 768)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            embeddings.append(emb.squeeze().cpu().numpy().astype(np.float32))
        except Exception as e:
            print(f"  WARN {path.name}: {e} — usando cero-vector")
            embeddings.append(np.zeros(768, dtype=np.float32))

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}")

    return np.array(embeddings, dtype=np.float32)


if __name__ == "__main__":
    out_path = BASE / "embeddings/beats_bio_embeddings.npy"
    if out_path.exists():
        print(f"[embed_beats_bio] Ya existe {out_path} — borra para re-calcular")
    else:
        rows = load_metadata()
        print(f"[embed_beats_bio] {len(rows)} clips")
        emb = embed_beats_bio(rows)
        np.save(str(out_path), emb)
        print(f"[embed_beats_bio] {emb.shape} → {out_path}")
