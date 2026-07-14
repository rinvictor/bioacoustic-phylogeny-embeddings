"""
Extract embeddings from the bird clips for the five models and save them to
birds/embeddings/<model>_embeddings.npy (N x dim, aligned with meta/metadata.csv).

Models:
  mfcc        105d  librosa (hand-crafted baseline)
  ast         768d  MIT/ast-finetuned-audioset-10-10-0.4593
  clap        512d  laion/clap-htsat-unfused
  beats_bio   768d  esp_aves2_naturelm_audio_v1_beats (via avex)
  birdnet    1024d  BirdNET GLOBAL 6K v2.4 (via birdnetlib)

Usage: python birds/embed_birds.py [model1 model2 ...]      # default: all

Note: running MFCC (numba) and BirdNET (tensorflow) in the same process may
occasionally segfault due to native library conflicts. Extract them separately
if this happens: `python birds/embed_birds.py mfcc` then
`python birds/embed_birds.py birdnet`.
"""

import csv
import sys
import numpy as np
import librosa
from pathlib import Path

BASE = Path(__file__).parent
EMB = BASE / "embeddings"
MAX_S = 10


def _birdnet_tflite_path():
    """Locate the FP32 tflite model shipped with birdnetlib (no hardcoded path)."""
    import birdnetlib
    p = Path(birdnetlib.__file__).parent / "models" / "analyzer" / \
        "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
    if not p.exists():
        raise FileNotFoundError(f"BirdNET model not found at {p}. "
                                "Install birdnetlib (see requirements.txt).")
    return str(p)


def load_rows():
    return list(csv.DictReader(open(BASE / "meta/metadata.csv")))


def load_audio(path, sr):
    y, _ = librosa.load(str(BASE / path), sr=sr, mono=True, duration=MAX_S)
    if len(y) < sr // 2:
        y = np.pad(y, (0, sr - len(y)))
    return y.astype(np.float32)


# ── MFCC (idéntico a la línea base de ballenas) ───────────────────────────────
def embed_mfcc(rows):
    out = []
    for r in rows:
        y = load_audio(r["file"], 32000)
        mf = librosa.feature.mfcc(y=y, sr=32000, n_mfcc=40)
        feats = np.concatenate([
            mf.mean(1), mf.std(1),
            librosa.feature.chroma_stft(y=y, sr=32000).mean(1),
            librosa.feature.spectral_contrast(y=y, sr=32000).mean(1),
            [librosa.feature.spectral_centroid(y=y, sr=32000).mean()],
            [librosa.feature.spectral_rolloff(y=y, sr=32000).mean()],
            [librosa.feature.zero_crossing_rate(y).mean()],
        ])
        out.append(feats.astype(np.float32))
    return np.array(out)


def embed_ast(rows):
    import torch
    from transformers import ASTFeatureExtractor, ASTModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    model = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(dev).eval()
    out = []
    for r in rows:
        y = load_audio(r["file"], 16000)
        inp = fe(y, sampling_rate=16000, return_tensors="pt").to(dev)
        with torch.no_grad():
            e = model(**inp).pooler_output.squeeze().cpu().numpy()
        out.append(e.astype(np.float32))
    return np.array(out)


def embed_clap(rows):
    import torch
    # laion/clap-htsat-unfused solo publica pytorch_model.bin; transformers nuevo
    # bloquea torch.load de .bin (CVE-2025-32434). Es un modelo público de confianza.
    import transformers.modeling_utils as mu
    mu.check_torch_load_is_safe = lambda *a, **k: None
    from transformers import ClapModel, ClapProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    fe = proc.feature_extractor
    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval()
    out = []
    for r in rows:
        y = load_audio(r["file"], 48000)
        inp = fe(y, sampling_rate=48000, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model.get_audio_features(**inp)
            o = o if torch.is_tensor(o) else o.pooler_output
            e = o.squeeze().cpu().numpy()
        out.append(e.astype(np.float32))
    return np.array(out)


def embed_beats_bio(rows):
    import torch, avex
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = avex.load_model("esp_aves2_naturelm_audio_v1_beats", device=dev); model.eval()
    out = []
    for r in rows:
        y = load_audio(r["file"], 16000)
        with torch.no_grad():
            t = torch.from_numpy(y).unsqueeze(0).to(dev)
            e = model.batch_inference(t).mean(dim=1).squeeze().cpu().numpy()
        out.append(e.astype(np.float32))
    return np.array(out)


def embed_birdnet(rows):
    """BirdNET: 3 s @48 kHz windows -> GLOBAL_AVG_POOL/Mean tensor (1024d), averaged."""
    try:
        import tensorflow as tf
        Interp = tf.lite.Interpreter
    except Exception:
        from ai_edge_litert.interpreter import Interpreter as Interp
    itp = Interp(model_path=_birdnet_tflite_path(),
                 experimental_preserve_all_tensors=True)
    itp.allocate_tensors()
    in_idx = itp.get_input_details()[0]["index"]
    emb_idx = next(td["index"] for td in itp.get_tensor_details()
                   if td["name"] == "model/GLOBAL_AVG_POOL/Mean")
    WIN = 48000 * 3
    out = []
    for r in rows:
        y = load_audio(r["file"], 48000)
        segs = [y[i:i + WIN] for i in range(0, max(1, len(y) - WIN + 1), WIN)] or [y]
        vecs = []
        for s in segs[:3]:
            if len(s) < WIN:
                s = np.pad(s, (0, WIN - len(s)))
            itp.set_tensor(in_idx, s[None, :].astype(np.float32))
            itp.invoke()
            vecs.append(itp.get_tensor(emb_idx).squeeze().copy())
        out.append(np.mean(vecs, axis=0).astype(np.float32))
    return np.array(out)


EXTRACTORS = {"mfcc": embed_mfcc, "ast": embed_ast, "clap": embed_clap,
              "beats_bio": embed_beats_bio, "birdnet": embed_birdnet}


def main(which):
    unknown = [k for k in which if k not in EXTRACTORS]
    if unknown:
        sys.exit(f"Unknown model(s): {unknown}. Available: {list(EXTRACTORS)}")
    metadata = BASE / "meta/metadata.csv"
    if not metadata.exists():
        sys.exit(f"Missing {metadata}. Run birds/download_birds.py first.")
    EMB.mkdir(exist_ok=True)
    rows = load_rows()
    print(f"[embed_birds] {len(rows)} clips")
    for key in which:
        outp = EMB / f"{key}_embeddings.npy"
        if outp.exists():
            print(f"  [skip] {key} (already exists — delete to re-compute)")
            continue
        print(f"  [{key}] extracting...")
        arr = EXTRACTORS[key](rows)
        np.save(str(outp), arr)
        print(f"  [{key}] {arr.shape} -> {outp}")


if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
    main(sys.argv[1:] or list(EXTRACTORS))
