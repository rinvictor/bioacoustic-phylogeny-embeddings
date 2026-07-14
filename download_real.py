"""
Descarga datos reales de cetáceos desde confit/wmms-parquet (HuggingFace).
Dataset: Watkins Marine Mammal Sound Database — 32 especies, 1,697 clips.

Organiza los wavs en data/{especie}/ y regenera metadata.csv.
"""

import csv
import io
import numpy as np
import soundfile as sf
from pathlib import Path
from collections import Counter

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
META_DIR = BASE / "meta"
SR_TARGET = 22050


def load_hf_dataset():
    from datasets import load_dataset, Audio
    print("[download_real] Descargando confit/wmms-parquet desde HuggingFace...")
    ds = load_dataset("confit/wmms-parquet")
    # Acceder a bytes crudos sin necesitar torch/torchcodec
    ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_").replace("'", "").replace("-", "_")


def save_clips(dataset):
    import librosa

    DATA_DIR.mkdir(exist_ok=True)
    rows = []
    saved = 0
    skipped = 0

    for split_name in dataset.keys():
        split = dataset[split_name]
        print(f"[download_real] Split '{split_name}': {len(split)} clips")

        # Detectar columnas disponibles
        cols = split.column_names
        print(f"  Columnas: {cols}")

        for i, sample in enumerate(split):
            # Extraer especie
            if "label" in sample:
                species_raw = sample["label"]
                if isinstance(species_raw, int):
                    # Decodificar int → nombre si hay features
                    try:
                        species_raw = split.features["label"].int2str(species_raw)
                    except Exception:
                        species_raw = str(species_raw)
            elif "species" in sample and sample["species"]:
                species_raw = str(sample["species"])
            elif "category" in sample:
                species_raw = str(sample["category"])
            else:
                # Primer campo string disponible
                species_raw = str(next((sample[c] for c in cols if isinstance(sample[c], str)), "unknown"))

            species_key = slugify(species_raw)
            species_dir = DATA_DIR / species_key
            species_dir.mkdir(exist_ok=True)

            # Extraer audio
            audio_field = None
            for field in ["audio", "sound", "waveform"]:
                if field in sample and sample[field] is not None:
                    audio_field = sample[field]
                    break

            if audio_field is None:
                skipped += 1
                continue

            # Con decode=False: dict con 'bytes' (WAV crudo) y 'path'
            # Con decode=True: dict con 'array', 'sampling_rate', 'path'
            if isinstance(audio_field, dict):
                if "bytes" in audio_field and audio_field["bytes"]:
                    try:
                        audio_array, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
                    except Exception:
                        skipped += 1
                        continue
                elif "array" in audio_field:
                    audio_array = np.array(audio_field["array"], dtype=np.float32)
                    sr = audio_field.get("sampling_rate", SR_TARGET)
                else:
                    skipped += 1
                    continue
            elif isinstance(audio_field, bytes):
                try:
                    audio_array, sr = sf.read(io.BytesIO(audio_field), dtype="float32")
                except Exception:
                    skipped += 1
                    continue
            else:
                skipped += 1
                continue

            if len(audio_array) == 0:
                skipped += 1
                continue

            # Normalizar a mono
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)

            # Resamplear si hace falta
            if sr != SR_TARGET:
                audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=SR_TARGET)
                sr = SR_TARGET

            duration = len(audio_array) / sr
            if duration < 0.1:  # descartar clips demasiado cortos
                skipped += 1
                continue

            out_path = species_dir / f"{species_key}_{split_name}_{i:05d}.wav"
            sf.write(str(out_path), audio_array, sr)
            saved += 1

            rows.append({
                "file": str(out_path.relative_to(BASE)),
                "species_key": species_key,
                "species_label": species_raw,
                "pod": "",
                "duration_s": round(duration, 3),
                "samplerate": sr,
                "source": "confit/wmms-parquet",
                "split": split_name,
            })

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(split)}")

    print(f"\n[download_real] Guardados: {saved} clips | Descartados: {skipped}")
    return rows


def build_metadata(rows):
    META_DIR.mkdir(exist_ok=True)
    meta_path = META_DIR / "metadata.csv"
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(r["species_label"] for r in rows)
    print(f"\n[download_real] {len(rows)} clips — {len(counts)} especies:")
    for sp, n in sorted(counts.items(), key=lambda x: -x[1])[:15]:
        print(f"  {n:4d}  {sp}")
    if len(counts) > 15:
        print(f"  ... y {len(counts) - 15} más")

    return meta_path


if __name__ == "__main__":
    # Limpiar datos sintéticos previos
    import shutil
    if DATA_DIR.exists():
        print("[download_real] Limpiando datos sintéticos anteriores...")
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir()

    ds = load_hf_dataset()
    rows = save_clips(ds)

    if not rows:
        print("[ERROR] No se guardó ningún clip. Revisa el dataset.")
        exit(1)

    build_metadata(rows)
    print(f"\n[download_real] metadata.csv → {META_DIR / 'metadata.csv'}")
    print("[download_real] Listo.")
