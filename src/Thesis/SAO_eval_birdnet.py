import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
from birdnetlib import Recording
from birdnetlib.analyzer import Analyzer

# just birdnet eval script from PR with slight adaptations

REPO_ROOT = Path(__file__).resolve().parents[2]

EBIRD_TO_BIRDNET = {
    "amepip": "american pipit",
    "amerob": "american robin",
    "brebla": "brewer's blackbird",
    "casfin": "cassin's finch",
    "clanut": "clark's nutcracker",
    "daejun": "dark-eyed junco",
    "dusfly": "dusky flycatcher",
    "foxspa": "fox sparrow",
    "herthr": "hermit thrush",
    "mallar3": "mallard",
    "moublu": "mountain bluebird",
    "mouchi": "mountain chickadee",
    "norfli": "northern flicker",
    "orcwar": "orange-crowned warbler",
    "rocwre": "rock wren",
    "sposan": "spotted sandpiper",
    "warvir": "warbling vireo",
    "whcspa": "white-crowned sparrow",
    "yelwar": "yellow warbler",
    "yerwar": "yellow-rumped warbler",  # <- main species code, subspecies -> MYWA
    "gcrfin": "gray-crowned rosy-finch",
}


def evaluate_species_accuracy(audio_dir, analyzer, verbose=False):
    rows = []
    for class_folder in sorted(p for p in Path(audio_dir).iterdir() if p.is_dir()):
        code = class_folder.name.lower()
        target = EBIRD_TO_BIRDNET.get(code, code)

        for audio_file in sorted(class_folder.glob("*.wav")):
            try:
                recording = Recording(analyzer, str(audio_file), min_conf=0.1)
                recording.analyze()
                predictions = [d["common_name"].lower() for d in recording.detections]
                correct = any(target in pred for pred in predictions)
                if not correct and verbose:
                    print(f"[MISS] {audio_file.name} - Predicted: {predictions[:3]}")
            except Exception as e:
                print(f"Error processing {audio_file.name}: {e}")
                continue
            rows.append({"species": code, "file": audio_file.name, "correct": correct})
    return pd.DataFrame(rows)


def resolve(name):
    p = Path(name)
    return p if p.exists() else REPO_ROOT / "generations" / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "birdnet_accuracy.csv"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    analyzer = Analyzer()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    date = datetime.now().strftime("%Y-%m-%d %H:%M")

    for name in args.dirs:
        d = resolve(name)
        clips = evaluate_species_accuracy(d, analyzer, args.verbose)
        per_sp = clips.groupby("species").correct.agg(correct="sum", total="size")
        per_sp["acc_pct"] = (100 * per_sp.correct / per_sp.total).round(1)

        macro = per_sp.acc_pct.mean()
        micro = 100 * clips.correct.mean()

        print(f"\n--- BirdNET Accuracy Results {d.name} ---")
        for sp, r in per_sp.iterrows():
            print(f"{EBIRD_TO_BIRDNET.get(sp, sp).title()}: {r.acc_pct:.1f}% ({r.correct}/{r.total})")

        # macro = each species weighted equally, micro = each clip weighted equally
        print(f"\nMACRO ACCURACY (per species): {macro:.2f}%")
        print(f"MICRO ACCURACY (per clip):    {micro:.2f}%")

        res = per_sp.reset_index().assign(set=d.name, date=date)
        summary = pd.DataFrame([{"species": "_MACRO", "acc_pct": round(macro, 2), "set": d.name, "date": date},
                                {"species": "_MICRO", "acc_pct": round(micro, 2), "total": len(clips),
                                 "set": d.name, "date": date}])
        pd.concat([res, summary]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"-> appended to {out}")


if __name__ == "__main__":
    main()
