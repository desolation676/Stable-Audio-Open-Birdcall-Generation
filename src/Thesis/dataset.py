import numpy as np
import pandas as pd
from torch.utils.data import Dataset, WeightedRandomSampler
from DSP_helpers import db_margin, loudness_normalize
from pipelines import get_class_mapping
import torch
from scipy.io import wavfile
import math
from pathlib import Path, PureWindowsPath
import json

DOMAIN_ID = {"xc": 0, "soundscape": 1}


class BirdDataset(Dataset):
    def __init__(self, parquet_path, class_mapping_path, split="train", sample_size=524288, target_sr=44100,
                 target_channels=2
                 , jitter=3.0, overlap_margin_db=3.0, random_crop=True, cache_dir=None, gate_alpha="manifest",
                 hidden_path=None, holdout=False):
        self.sr = target_sr
        self.sample_size = sample_size
        self.target_channels = target_channels
        # implement specific prompt?
        self.class_mapping = get_class_mapping(class_mapping_path)
        self.window_s = sample_size / target_sr
        self.jitter = jitter
        self.split = split
        self.random_crop = random_crop

        df = pd.read_parquet(parquet_path)
        assert "split" in df.columns, "Run merge with split first"

        # for training on linux but cache from windows
        if cache_dir is not None:
            df["wav_path"] = df.wav_path.map(lambda p: str(Path(cache_dir) / PureWindowsPath(p).name))
        # rival = same file different species event but all events for now
        # rivals dont exist for XC as they are all separate files. No extra handling needed
        self.rivals_by_file = {k: v for k, v in df.groupby("wav_path")}
        # only rows of current split become anchors, but overlap is still checked for cross contamination
        xc_rows = df.dataset == "xc"
        if gate_alpha == "manifest":
            keep = df.passes_gate
        elif gate_alpha is None:
            keep = xc_rows | df.snr_db.notna()
        else:
            keep = xc_rows | (df.snr_db.notna() & (df.gate_p.isna() | (df.gate_p <= gate_alpha)))

        splits = [split] if isinstance(split, str) else list(split)
        anchors = df[df.split.isin(splits) & keep & df.species.isin(self.class_mapping)]
        self.counts = {"split": int(df.split.isin(splits).sum()), "gate": len(anchors)}

        # For domain conditioning, hide the anchors of selected species
        self.hidden_ids = set()
        if hidden_path is not None:
            anchors = self.hide(df, anchors, hidden_path, holdout)
            self.counts["hidden" if not holdout else "holdout"] = len(anchors)

        anchors = self.dedup(anchors)
        self.counts["dedup"] = len(anchors)
        anchors = self.veto_overlaps(anchors, overlap_margin_db)
        self.counts["veto"] = len(anchors)
        if self.hidden_ids:
            self.counts["of which hidden-call veto"] = self.n_hidden_veto

        print(f"[{split}] " + " ".join(f"{k}: {v}" for k, v in self.counts.items()))

        self.anchors = anchors.reset_index(drop=True)

    def start_range(self, a):
        # int cause we only work with full samples
        s = int(round(a.start_s * self.sr))
        e = int(round(a.end_s * self.sr))

        # safe indexing
        if a.dataset == "xc":
            lo, hi = min(s, e - self.sample_size), max(s, e - self.sample_size)
        else:
            j = int(round(self.jitter * self.sr))
            slack = max(0, (self.sample_size - (e - s)) // 2)
            j = min(j, slack)
            c = (s + e) // 2 - self.sample_size // 2
            lo, hi = c - j, c + j
        last = max(0, int(a.n_samples) - self.sample_size)
        lo, hi = max(0, min(lo, last)), max(0, min(hi, last))
        return lo, max(lo, hi)

    def hide(self, df, anchors, hidden_path, holdout):
        """hide soundscape annotations  of hidden species for domain conditioning"""
        # get allowed files for all species and grap file names
        allowed = json.loads(Path(hidden_path).read_text())["files"]
        stem = df.source_path.map(lambda p: PureWindowsPath(p).stem)
        is_allowed = [s in allowed.get(sp, []) for s, sp in zip(stem, df.species)]
        # mask, only include if all 3 are true
        hidden = df.species.isin(list(allowed)) & (df.dataset == "soundscape") & ~pd.Series(is_allowed, index=df.index)

        # holdout true = train, drops all hidden
        # holdout false = eval, keeps only hidden
        if holdout:
            return anchors[hidden.loc[anchors.index]]
        self.hidden_ids = set(df.event_id[hidden])
        return anchors[~hidden.loc[anchors.index]]

    def dedup(self, anchors):
        """Combine overlapping or back to back events of same species into (sample sized) window"""
        keep = []
        for _, grp in anchors.groupby(["wav_path", "species"], sort=False):
            last_end = -float("inf")
            for _, e in grp.sort_values("start_s").iterrows():
                if e.start_s > last_end:
                    keep.append(e.event_id)
                    last_end = (e.start_s + e.end_s) / 2 + self.window_s / 2
        return anchors[anchors.event_id.isin(keep)]

    def veto_overlaps(self, anchors, overlap_margin_db):
        """Checks overlapping events of different species """
        keep = []
        self.n_hidden_veto = 0

        for _, a in anchors.iterrows():
            lo, hi = self.start_range(a)
            window_start = lo / self.sr
            window_end = (hi + self.sample_size) / self.sr
            r = self.rivals_by_file[a.wav_path]
            # not same event, not same species, rival not finished before window start, rival starts during active window
            r = r[(r.event_id != a.event_id) & (r.species != a.species)
                  & (r.end_s > window_start) & (r.start_s < window_end)]

            # hidden never kept
            if self.hidden_ids and r.event_id.isin(self.hidden_ids).any():
                self.n_hidden_veto += 1
                continue

            # check if anchor is  higher energy as all rivals on band
            if r.empty or all(db_margin(a.call_energy, x) >= overlap_margin_db for x in r.call_energy):
                keep.append(a.event_id)

        return anchors[anchors.event_id.isin(keep)]

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        a = self.anchors.iloc[idx]
        lo, hi = self.start_range(a)

        if hi <= lo:
            start = lo
        elif self.random_crop:
            start = lo + int(torch.randint(0, hi - lo + 1, (1,)).item())
        else:
            start = (lo + hi) // 2

        _, data = wavfile.read(a.wav_path, mmap=True)
        clip = torch.from_numpy(np.asarray(data[start:start + self.sample_size]).copy()).float()

        # check size, pad with 0
        n_real = clip.numel()
        if n_real < self.sample_size:
            clip = torch.nn.functional.pad(clip, (0, self.sample_size - n_real))

        # padding mask shows which samples are real and which are padding for training wrapper
        padding_mask = torch.ones(self.sample_size)
        padding_mask[n_real:] = 0.0

        clip = clip.unsqueeze(0)

        # convert to stereo
        if self.target_channels > 1:
            clip = clip.repeat(self.target_channels, 1)

        assert clip.shape[-1] == self.sample_size
        # expects tuple
        return clip, {
            "species_id": self.class_mapping[a.species]["id"],
            "domain_id": DOMAIN_ID[a.dataset],
            "seconds_start": 0,
            "seconds_total": math.ceil(n_real / self.sr),
            "padding_mask": [padding_mask],
            "prompt": "A field recording of a bird singing in nature, stereo audio",
            "event_id": a.event_id,
        }


def species_sampler(ds, alpha=0.5, seed=None):
    """Wrapper for balanced WeightedRandomSampler, alpha defines aggressiveness"""
    counts = ds.anchors.species.value_counts()
    w = ds.anchors.species.map(lambda s: counts[s] ** -alpha).to_numpy()
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples=len(ds), replacement=True, generator=gen)
