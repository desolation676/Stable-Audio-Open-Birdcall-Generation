import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from frechet_audio_distance import FrechetAudioDistance

# Just FAD from PR notebook as script with slight adaptations

REPO_ROOT = Path(__file__).resolve().parents[2]
FLATS = REPO_ROOT / "flats"


def flat_folder_for_fad(nested_folder, out_name=None, n=None, seed=0, half=None):
    nested = Path(nested_folder)

    if out_name is None:
        out_name = f"{nested.name}_flat_pk"
    if n is not None:
        out_name += f"_n{n}_s{seed}"
    if half is not None:
        out_name += f"_half{half}"

    flat = FLATS / out_name

    if flat.exists() and any(flat.iterdir()):
        print(f"Directory '{flat}' already exists and contains files. Skipping flattening.")
        return flat

    flat.mkdir(parents=True, exist_ok=True)
    gen_wavs = sorted(nested.rglob("*.wav"))

    if half is not None:
        gen_wavs = random.Random(seed).sample(gen_wavs, len(gen_wavs))[half::2]
    if n is not None:
        assert len(gen_wavs) >= n, f"only {len(gen_wavs)} files in {nested}, need {n}"
        gen_wavs = random.Random(seed).sample(gen_wavs, n)

    for wav_file in tqdm(gen_wavs, desc=f"Flattening {nested.name}"):
        if wav_file.stat().st_size == 0:
            print(f"Empty file: {wav_file.name}")
            continue
        try:
            x, sr = sf.read(wav_file, dtype="float32", always_2d=True)
        except Exception as e:
            print(f"Failed to read {wav_file.name}. Error: {e}")
            continue
        if len(x) / sr < 0.5:
            print(f"File too short ({len(x) / sr:.2f}s): {wav_file.name}")
            continue

        dest_file = flat / wav_file.name
        counter = 1
        while dest_file.exists():
            dest_file = flat / f"{wav_file.stem}_{counter}{wav_file.suffix}"
            counter += 1

        x = x.mean(1)
        x = x * (10 ** (-1 / 20) / max(np.abs(x).max(), 1e-8))
        sf.write(dest_file, x, sr)

    print(f"{len(list(flat.iterdir()))} files in: {flat}")
    return flat


def load_vggish():
    _original_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        return FrechetAudioDistance(model_name="vggish", sample_rate=16000,   # PANN path of the lib is bugged
                                    use_pca=False, use_activation=False, verbose=False)
    finally:
        torch.load = _original_load


def evaluate_quality(frechet, real_audio_path, generated_audio_path, n=None, seed=0, real_half=None, gen_half=None):
    real_dir = flat_folder_for_fad(real_audio_path, half=real_half, seed=seed)
    gen_dir = flat_folder_for_fad(generated_audio_path, n=n, seed=seed, half=gen_half)
    score = frechet.score(str(real_dir), str(gen_dir))
    print(f"FAD {Path(generated_audio_path).name}: {score:.4f}")
    return score


def resolve(name):
    p = Path(name)
    return p if p.exists() else REPO_ROOT / "generations" / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--gens", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=630)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "fad.csv"))
    args = ap.parse_args()

    frechet = load_vggish()
    rows = []
    ref = Path(args.ref)

    if args.floor:
        s = evaluate_quality(frechet, ref, ref, seed=args.seed, real_half=0, gen_half=1)
        rows.append({"set": "floor (real half vs half)", "fad_vggish": s, "n": None})

    for name in args.gens:
        s = evaluate_quality(frechet, ref, resolve(name), n=args.n, seed=args.seed)
        rows.append({"set": name, "fad_vggish": s, "n": args.n})

    df = pd.DataFrame(rows).assign(reference=ref.name, date=datetime.now().strftime("%Y-%m-%d %H:%M"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print("\n" + df[["set", "fad_vggish"]].to_string(index=False))
    print(f"-> appended to {out}")


if __name__ == "__main__":
    main()
