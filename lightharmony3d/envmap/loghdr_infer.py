#!/usr/bin/env python
"""Inference of the LDR -> log-HDR LoRA on FLUX.2-klein-base-9B.

Loads FLUX.2-klein-base-9B + the LoRA through ai-toolkit's model/network classes directly (no training loop),
then runs one control-image conditioned generation per input panorama.
Output = 8-bit RGB PNG log panel (same encoding as the training target). Reconstruct the HDR with
envmap.merge (or envmap.loghdr_merge) afterwards (CPU).

Usage:
  python -m lightharmony3d.envmap.loghdr_infer [--base <FLUX.2-klein-base-9B dir>] [--lora <LoRA .safetensors>] \\
      --controls dir_or_files --out-dir out --scene indoor --aitk <ai-toolkit checkout>   # or --caption-dir <dir with <name>.txt>
--base / --lora default to paths.klein_base() / paths.loghdr_lora().
Memory: transformer + text encoder qfloat8, low_vram -> about 15 GB peak GPU memory; fits a 32 GB GPU.
The text encoder (Qwen3-8B) must be reachable through HF_HOME (same as training).
"""
import os, sys, glob, json, time, argparse

from lightharmony3d import paths

DEFAULT_AITK = os.environ.get("AITK", os.path.join(paths.REPO, "ai-toolkit"))

PROMPT = ("Convert this 360 degree equirectangular LDR panorama into its log-encoded HDR radiance map at the same exposure. "
          "Every pixel of the output is the natural logarithm of one plus the linear radiance, normalised so that radiance 10000 "
          "maps to white, then gamma encoded, so the image looks dark and flat while light sources stay bright. "
          "Keep every object, edge and texture exactly in place; do not add, remove or move anything. Regions clipped to white in the "
          "input must recover their true brightness and colour: lamps, windows, the sky and the sun become the brightest areas, graded "
          "by how strong they really are, exactly as a calibrated HDR camera would record.")


def caption(scene=None):
    return PROMPT + (f" This is an {scene} scene." if scene in ("indoor", "outdoor") else "")


def list_controls(items):
    out = []
    for it in items:
        if os.path.isdir(it):
            out += sorted(glob.glob(os.path.join(it, "*.png")) + glob.glob(os.path.join(it, "*.jpg")))
        else:
            out += sorted(glob.glob(it)) if any(c in it for c in "*?[") else [it]
    return out


def build_model(args):
    import torch
    sys.path.insert(0, args.aitk)  # ai-toolkit is used from a checkout, not an installed package
    os.chdir(args.aitk)  # ai-toolkit resolves extensions relative to its root
    from toolkit.config_modules import ModelConfig, NetworkConfig
    from toolkit.util.get_model import get_model_class
    from toolkit.lora_special import LoRASpecialNetwork

    model_config = ModelConfig(name_or_path=args.base, arch=args.arch, quantize=not args.no_quantize, qtype=args.qtype,
                               quantize_te=not args.no_quantize, qtype_te=args.qtype, low_vram=args.low_vram, dtype="bf16",
                               model_kwargs={"match_target_res": True})
    ModelClass = get_model_class(model_config)
    sd = ModelClass(device=args.device, model_config=model_config, dtype="bf16", noise_scheduler=ModelClass.get_train_scheduler())
    t0 = time.time()
    sd.load_model()
    print(f"[{time.time() - t0:.0f}s] base model loaded ({args.arch}, quantize={not args.no_quantize})", flush=True)
    unet = sd.get_model_to_train()
    unet.requires_grad_(False); unet.eval()
    network_config = NetworkConfig(type="lora", linear=args.rank, linear_alpha=args.alpha)
    kw = {}
    if hasattr(sd, "target_lora_modules"):
        kw["target_lin_modules"] = sd.target_lora_modules
    network = LoRASpecialNetwork(
        text_encoder=sd.text_encoder, unet=unet, lora_dim=args.rank, multiplier=1.0, alpha=args.alpha,
        train_unet=True, train_text_encoder=False, conv_lora_dim=None, conv_alpha=None,
        is_sdxl=model_config.is_xl or model_config.is_ssd, is_v2=model_config.is_v2, is_v3=model_config.is_v3,
        is_pixart=model_config.is_pixart, is_auraflow=model_config.is_auraflow, is_flux=model_config.is_flux,
        is_lumina2=model_config.is_lumina2, is_ssd=model_config.is_ssd, is_vega=model_config.is_vega, dropout=None,
        use_text_encoder_1=model_config.use_text_encoder_1, use_text_encoder_2=model_config.use_text_encoder_2,
        use_bias=False, is_lorm=False, network_config=network_config, network_type="lora",
        transformer_only=network_config.transformer_only, is_transformer=sd.is_transformer, base_model=sd, **kw)
    network.force_to(torch.device(args.device), dtype=torch.float32)
    sd.network = network
    network._update_torch_multiplier()
    network.apply_to(sd.text_encoder, unet, False, True)
    network.can_merge_in = False  # quantized base: never merge in/out
    extra = network.load_weights(args.lora)
    if extra:
        print(f"warning: {len(extra)} extra keys in LoRA file ignored", flush=True)
    network.is_active = True
    network.eval()
    print(f"[{time.time() - t0:.0f}s] LoRA loaded: {args.lora}", flush=True)
    return sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=paths.klein_base(), help="FLUX.2-klein-base-9B folder (same files as training)")
    ap.add_argument("--lora", default=paths.loghdr_lora(), help="LoRA .safetensors (ai-toolkit format)")
    ap.add_argument("--controls", nargs="+", required=True, help="control PNGs: files, globs or directories (1024x512 sRGB EV0)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scene", default=None, choices=[None, "indoor", "outdoor"], help="append ' This is an <scene> scene.' to the prompt")
    ap.add_argument("--caption-dir", nargs="*", default=None, help="dirs searched for <name>.txt to use as the prompt (training captions)")
    ap.add_argument("--prompt", default=None, help="override the whole prompt")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--arch", default="flux2_klein_9b")
    ap.add_argument("--qtype", default="qfloat8")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--low-vram", action="store_true", default=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--aitk", default=DEFAULT_AITK, help="ai-toolkit root")
    ap.add_argument("--chunk", type=int, default=8, help="images per generate_images call (progress granularity)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.base, args.lora, args.out_dir = (os.path.abspath(x) for x in (args.base, args.lora, args.out_dir))  # build_model chdirs

    controls = list_controls(args.controls)
    if args.limit:
        controls = controls[: args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    todo = []
    for c in controls:
        name = os.path.splitext(os.path.basename(c))[0]
        outp = os.path.join(args.out_dir, name + ".png")
        if os.path.exists(outp) and not args.overwrite:
            continue
        if args.prompt:
            p = args.prompt
        else:
            p = caption(args.scene)
            for cd in (args.caption_dir or []):
                if os.path.exists(os.path.join(cd, name + ".txt")):
                    p = open(os.path.join(cd, name + ".txt")).read().strip(); break
        todo.append((os.path.abspath(c), os.path.abspath(outp), p))
    print(f"controls={len(controls)} todo={len(todo)} steps={args.steps} g={args.guidance} seed={args.seed} -> {args.out_dir}", flush=True)
    with open(os.path.join(args.out_dir, "_infer_args.json"), "w") as f:
        json.dump({**vars(args), "prompt_used": todo[0][2] if todo else None, "n": len(todo)}, f, indent=1)
    if not todo:
        return

    import torch
    sd = build_model(args)
    from toolkit.config_modules import GenerateImageConfig
    t0 = time.time(); done = 0
    for i in range(0, len(todo), args.chunk):
        cfgs = [GenerateImageConfig(prompt=p, width=args.width, height=args.height, negative_prompt="", seed=args.seed,
                                    guidance_scale=args.guidance, num_inference_steps=args.steps, network_multiplier=1.0,
                                    output_path=outp, output_ext="png", ctrl_img_1=c)
                for c, outp, p in todo[i: i + args.chunk]]
        with torch.no_grad():
            sd.generate_images(cfgs, sampler="flowmatch")
        done += len(cfgs)
        print(f"  {done}/{len(todo)}  {(time.time() - t0) / done:.1f} s/img", flush=True)
    missing = [outp for _, outp, _ in todo if not os.path.exists(outp)]
    print(f"DONE {done} images in {time.time() - t0:.0f}s; missing={len(missing)}", flush=True)
    if missing:
        print("missing:", missing[:5]); sys.exit(2)


if __name__ == "__main__":
    main()
