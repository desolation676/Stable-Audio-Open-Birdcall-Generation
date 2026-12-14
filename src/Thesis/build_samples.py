import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from tinytag import TinyTag

from pipelines import SoundscapePipeline, XenoCantoPipeline
from dataset import BirdDataset


def build_dataset_parquets(pipeline, source_paths, out_path, dataset):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in tqdm(source_paths, desc=dataset):
        try:
            for r in pipeline.precompute_events(path):
                r["dataset"] = dataset
                r["event_id"] = f"{dataset}/{r['event_id']}"
                rows.append(r)
        except Exception as exc:
            print(f"  SKIP {Path(path).name}: {type(exc).__name__}: {exc}")

    df = pd.DataFrame(rows)
    df.to_parquet(out_path)

    # record of the settings that produced this manifest
    cfg = {**pipeline.gating_config(), "dataset": dataset}
    out_path.with_suffix(".config.json").write_text(json.dumps(cfg, indent=2))

    n_pass = int(df.passes_gate.sum()) if len(df) else 0
    print(f"\n{len(df)} events, {n_pass} pass the gate, {df.species.nunique() if len(df) else 0} species")
    return df


def file_group(src, dataset):
    # group ss by files and xc by author
    if dataset == "soundscape":
        return f"ss:{Path(src).stem}"
    try:
        rec = (TinyTag.get(src).artist or "").strip().lower()
    except Exception:
        rec = ""
    return f"xc_rec:{rec}" if rec else f"xc_file:{Path(src).stem}"


def make_split(df, seed=0, n_splits=10, test_folds=(0,), val_folds=(1,)):
    # fold 0 and 1 = 10% test, fold 2 = 5% val
    # one row per source file, assign group
    files = (df.groupby(["source_path", "dataset"]).species.agg(lambda s: s.value_counts().index[0]).reset_index())
    files["group"] = [file_group(s, d) for s, d in zip(files.source_path, files.dataset)]
    files["split"] = "train"

    # calculate folds dataset independent
    for _, part in files.groupby("dataset"):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        # split equally across species and artists/files
        for k, (_, idx) in enumerate(sgkf.split(part, part.species, part.group)):
            if k in test_folds:
                files.loc[part.index[idx], "split"] = "test"
            elif k in val_folds:
                files.loc[part.index[idx], "split"] = "val"
    return files[["source_path", "group", "split"]]


def merge_parquets(shard_paths, out_path, split_path, seed=0):
    # read parquets from each dataset and merge them into one for the dataloader
    df = pd.concat([pd.read_parquet(p) for p in shard_paths], ignore_index=True)
    dupes = int(df.event_id.duplicated().sum())
    assert dupes == 0, f"{dupes} duplicate event_ids across shards"

    split_path = Path(split_path)
    if split_path.exists():
        split = pd.read_csv(split_path)
        print(f"Using existing split: {split_path}")
    else:
        split = make_split(df, seed)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(split_path, index=False)
        print(f"Split saved at {split_path}")

    df = df.merge(split, on="source_path", how="left", validate="many_to_one")
    assert df.split.notna().all(), "files missing from split"
    print(pd.crosstab([df.dataset, df.species, ], df.split))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"merged {len(df)} events from {len(shard_paths)} shards -> {out_path}")
    return df


def make_hidden(manifest, class_mapping, species, out_path, n_files, seed=0):
    # make hidden_json for selected species to hide most files
    kw = dict(parquet_path=manifest, class_mapping_path=class_mapping, target_channels=1, random_crop=False)
    stem = lambda p: PureWindowsPath(p).stem

    # get anchors
    ss = BirdDataset(split="train", **kw).anchors
    ss = ss[ss.dataset == "soundscape"]
    rng = np.random.default_rng(seed)
    files = {}

    # draw files randomly
    for sp in species:
        candidates = sorted(ss[ss.species == sp].source_path.map(stem).unique())
        files[sp] = sorted(rng.choice(candidates, size=min(n_files, len(candidates)), replace=False).tolist())

    # save as json for dataset.py
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"seed": seed, "n_files": n_files, "files": files}))
    print(f"saved to {out_path}")

    # initialisations for prints
    train = BirdDataset(split="train", hidden_path=out_path, **kw).anchors
    print(train.groupby(["species", "dataset"]).size().unstack(fill_value=0).to_string())
    hold = BirdDataset(split=["train", "val", "test"], hidden_path=out_path, holdout=True, **kw).anchors
    print(hold.assign(file=hold.source_path.map(stem)).groupby("species").agg(windows=("event_id", "size"),
                                                                              files=("file", "nunique")).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["soundscape", "xc"])
    ap.add_argument("--audio-dir", nargs="+")
    ap.add_argument("--annotations")
    ap.add_argument("--class-mapping")
    ap.add_argument("--cache-dir", default="cache/")
    ap.add_argument("--glob", default="*.flac")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge_parquets", nargs="+")
    ap.add_argument("--gate-threshold", type=float, default=None)
    ap.add_argument("--min_dur_s", type=float, default=0.05)
    ap.add_argument("--background_percentile", type=float, default=25)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split-file", default="splits/split_v1.csv")
    ap.add_argument("--hide", nargs="+")
    ap.add_argument("--manifest")
    ap.add_argument("--n-hidden-files", type=int, default=3)
    args = ap.parse_args()

    if args.merge_parquets:
        merge_parquets(args.merge_parquets, args.out, args.split_file)
        return

    if args.hide:
        make_hidden(args.manifest, args.class_mapping, args.hide, args.out, args. n_hidden_files)
        return

    EXTS = {".mp3", ".wav", ".flac"}
    paths = sorted(p for d in args.audio_dir for p in Path(d).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)

    if args.limit:
        paths = paths[:args.limit]
    print(f"{len(paths)} files")

    if args.dataset == "soundscape":
        pipe = SoundscapePipeline(
            annotations_csv=args.annotations,
            cache_dir=args.cache_dir,
            gate_threshold=args.gate_threshold,
            background_percentile=args.background_percentile,
            min_dur_s=args.min_dur_s
        )
    else:
        pipe = XenoCantoPipeline(
            class_mapping=args.class_mapping,
            cache_dir=args.cache_dir,
        )

    build_dataset_parquets(pipe, paths, args.out, args.dataset)
    for reason, files in pipe.skipped.items():
        print(f"skipped ({reason}): {len(files)}")


if __name__ == "__main__":
    main()
