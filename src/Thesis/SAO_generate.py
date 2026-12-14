import argparse
import inspect
import json
from pathlib import Path

import torch
import torchaudio
from einops import rearrange
from safetensors.torch import load_file
from tqdm import tqdm

from stable_audio_tools.inference.generation import generate_diffusion_cond
from stable_audio_tools.models.factory import create_model_from_config
from stable_audio_tools.models.utils import load_ckpt_state_dict

# Just generation from PR notebook as script with slight adaptations
EXTRA = {"apg_scale": 0.0} if "apg_scale" in inspect.signature(generate_diffusion_cond).parameters else {}
DOMAIN_ID = {"xc": 0, "soundscape": 1}
REPO_ROOT = Path(__file__).resolve().parents[2]


def generate_samples(model, model_name, samples, class_mappings, out_root, cfg=6.0, audio_length=12,
                     sample_rate=44100, steps=100, hybrid=False, device="cuda", domain=None, species=None):

    with open(class_mappings, "r", encoding="utf-8") as file:
        class_mappings = json.load(file)

    if species:
        class_mappings = {k: v for k, v in class_mappings.items() if k in species}

    sample_size = int(audio_length * sample_rate)

    base_dir = Path(out_root) / model_name
    base_dir.mkdir(parents=True, exist_ok=True)

    for class_name, mapping in class_mappings.items():
        target_id = mapping["id"]
        target_str = mapping["name"]

        class_dir = base_dir / class_name
        class_dir.mkdir(exist_ok=True)

        if hybrid:
            prompt = f"A field recording of a {target_str} singing in nature, stereo audio."
        else:
            prompt = "A field recording of a bird singing in nature, stereo audio"

        conditioning = [{
            "prompt": prompt,
            "seconds_start": 0,
            "seconds_total": audio_length,
            "species_id": target_id,
        }]
        if domain is not None:
            conditioning[0]["domain_id"] = DOMAIN_ID[domain]

        for sample_idx in tqdm(range(samples), desc=f"Generating {class_name} (ID: {target_id})", unit="sample"):
            file_out = class_dir / f"{class_name}_{sample_idx + 1}.wav"
            if file_out.exists():
                continue

            dynamic_seed = 1000 * target_id + sample_idx
            with torch.no_grad():
                output = generate_diffusion_cond(
                    model,
                    steps=steps,
                    cfg_scale=cfg,
                    conditioning=conditioning,
                    sample_size=sample_size,
                    sigma_min=0.3,
                    sigma_max=500,
                    sampler_type="dpmpp-3m-sde",
                    device=device,
                    seed=dynamic_seed,
                    **EXTRA,
                )

            output = output.to(torch.float32).div(torch.max(torch.abs(output))).clamp(-1, 1).cpu()
            output = rearrange(output, "b d n -> d (b n)")
            torchaudio.save(file_out, output, sample_rate)

    print(f"Generations saved to {base_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--class-mapping", required=True)
    ap.add_argument("--cfg", nargs="+", type=float, default=[6.0])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "generations"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--domain", default=None)
    ap.add_argument("--species", nargs="+", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        model_config = json.load(f)

    sample_rate = model_config["sample_rate"]
    model = create_model_from_config(model_config)
    model.load_state_dict(load_file(args.model), strict=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device, dtype=torch.bfloat16).eval()
    print("extra generation args:", EXTRA)

    name = args.name or Path(args.model).stem
    if args.domain:
        name += f"_{args.domain}"
    for cfg in args.cfg:
        generate_samples(model, f"{name}_cfg{cfg:g}", args.n, args.class_mapping, args.out,
                         cfg=cfg, sample_rate=sample_rate, steps=args.steps, hybrid=args.hybrid,
                         device=device, domain=args.domain, species=args.species)


if __name__ == "__main__":
    main()
