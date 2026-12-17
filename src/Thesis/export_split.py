import argparse
import json
from pathlib import Path

import pandas as pd
import soundfile as sf

from dataset import BirdDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-path", required=True)
    ap.add_argument("--class-mapping-path", required=True)
    ap.add_argument("--split", choices=["val", "test"], default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-size", type=int, default=524288)
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--overlap-margin-db", type=float, default=3.0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hidden", default=None)  # json
    ap.add_argument("--holdout", action="store_true")  # only hidden
    ap.add_argument("--domain", choices=["xc", "soundscape"], default=None)
    args = ap.parse_args()

    # holdout = all sets, only held-out samples
    # !holdout = samples stay hidden, like in training
    if args.holdout:
        # holdout needs hidden
        # holdout goes over all sets is eval set for domain experiment
        split = ["train", "val", "test"]
    elif args.split:
        split = args.split

    ds = BirdDataset(parquet_path=args.parquet_path, class_mapping_path=args.class_mapping_path,
                     split=args.split, sample_size=args.sample_size, target_sr=args.sample_rate,
                     target_channels=1, overlap_margin_db=args.overlap_margin_db,
                     random_crop=False, cache_dir=args.cache_dir,
                     gate_alpha="manifest", hidden_path=args.hidden, holdout=args.holdout)

    indices = range(len(ds))
    # keep only wanted domain
    if args.domain is not None:
        indices = [i for i in indices if ds.anchors.dataset.iloc[i] == args.domain]

    out = Path(args.out)
    rows = []
    for i in indices:
        clip, meta = ds[i]
        a = ds.anchors.iloc[i]
        n_real = int(meta["padding_mask"][0].sum().item())
        audio = clip[0, :n_real].numpy()  # drop zero padding of short files

        species_dir = out / a.species
        species_dir.mkdir(parents=True, exist_ok=True)
        fname = meta["event_id"].replace("/", "_").replace(":", "_") + ".wav"
        sf.write(species_dir / fname, audio, args.sample_rate)

        rows.append({"file": f"{a.species}/{fname}", "event_id": meta["event_id"],
                     "species": a.species, "species_id": meta["species_id"],
                     "dataset": a.dataset, "split": a.split, "source_path": a.source_path,
                     "duration_s": n_real / args.sample_rate})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "manifest.csv", index=False)
    (out / "export_config.json").write_text(json.dumps({**vars(args), "counts": ds.counts}, indent=2))

    print(f"{len(manifest)} clips -> {out}")
    print(manifest.groupby(["dataset", "species"]).size().unstack(0).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
