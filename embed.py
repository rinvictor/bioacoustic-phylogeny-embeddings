"""
Extrae embeddings de audio usando CLAP (Contrastive Language-Audio Pretraining).
CLAP es el equivalente de CLIP para audio — produce vectores de 512 dims
comparables entre clips de distintas especies.

Si CLAP no está disponible, usa MFCCs de librosa como fallback.
Los embeddings se guardan como .npy, igual que en /datos/graysky/embeddings/.
"""

import csv
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent
META_DIR = BASE / "meta"
EMBEDDINGS_DIR = BASE / "embeddings"

SR = 22050
SR_CLAP = 48000
CLAP_MODEL = "laion/clap-htsat-unfused"


def load_metadata():
    meta_path = META_DIR / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError("Ejecuta download_real.py primero")
    with open(meta_path) as f:
        return list(csv.DictReader(f))


def embed_with_clap(rows):
    from transformers import ClapModel, ClapProcessor
    import torch
    import soundfile as sf
    import librosa

    print(f"[embed] Cargando modelo CLAP ({CLAP_MODEL})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device)
    model.eval()

    embeddings = []
    for i, row in enumerate(rows):
        wav_path = BASE / row["file"]
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        # CLAP fue entrenado a 48000 Hz
        if sr != SR_CLAP:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR_CLAP)
        inputs = processor(audio=audio, sampling_rate=SR_CLAP, return_tensors="pt").to(device)
        with torch.no_grad():
            audio_out = model.audio_model(**inputs)
            pooled = audio_out.pooler_output          # (1, hidden_dim)
            projected = model.audio_projection(pooled) # (1, 512)
            emb = projected / projected.norm(dim=-1, keepdim=True)  # normalizar
        embeddings.append(emb.squeeze().cpu().numpy())
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)}")

    return np.array(embeddings, dtype=np.float32), "clap"


def embed_with_mfcc(rows):
    import librosa
    import soundfile as sf

    print("[embed] Usando MFCCs de librosa (instala transformers para CLAP)...")
    embeddings = []
    for i, row in enumerate(rows):
        wav_path = BASE / row["file"]
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)

        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=40)
        chroma = librosa.feature.chroma_stft(y=audio, sr=SR)
        contrast = librosa.feature.spectral_contrast(y=audio, sr=SR)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=SR)
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=SR)
        zcr = librosa.feature.zero_crossing_rate(audio)

        features = np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1),
            chroma.mean(axis=1),
            contrast.mean(axis=1),
            centroid.mean(axis=1), centroid.std(axis=1),
            rolloff.mean(axis=1), rolloff.std(axis=1),
            zcr.mean(axis=1), zcr.std(axis=1),
        ])
        embeddings.append(features.astype(np.float32))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)}")

    return np.array(embeddings, dtype=np.float32), "mfcc"


if __name__ == "__main__":
    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    rows = load_metadata()
    print(f"[embed] {len(rows)} clips")

    try:
        import transformers  # noqa: F401
        embeddings, method = embed_with_clap(rows)
    except (ImportError, Exception) as e:
        print(f"[embed] CLAP no disponible ({e}), usando MFCCs")
        embeddings, method = embed_with_mfcc(rows)

    out_path = EMBEDDINGS_DIR / f"{method}_embeddings.npy"
    np.save(str(out_path), embeddings)

    # Guardar qué método se usó para que reduce.py lo sepa
    (EMBEDDINGS_DIR / "method.txt").write_text(method)

    print(f"[embed] {embeddings.shape} → {out_path}")
    print("[embed] Listo.")
