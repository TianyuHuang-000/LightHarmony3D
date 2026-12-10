#!/usr/bin/env python
"""Anchored zero-shot panorama completion with FLUX.2 klein base 9B, followed by the post-hoc exposure fix that keeps the lights.
Two modes:
  --mode clean    (default): strength 1.0 = pure-noise start, the panorama only as reference image, CFG 4, 50 steps; at the first step
                  whose sigma_next <= --corr-sigma (0.36 = Difix3D+ tau 200) the clean estimate x0 is decoded, exposure-corrected in
                  pixel space (keep-lights gain against the input, envmap.exposure_fix), re-encoded and the latent shifted by
                  -(1 - sigma_next) * (enc(dec(x0)) - enc(corrected)); plain denoising afterwards (the anchor step).
                  The scene is redrawn clean (streaks / smears gone, holes filled, lights kept), textures are the model's (24-27 dB vs input).
  --mode faithful: alpha-aware start (sigma_px = sigma_g + (1 - sigma_g)(1 - alpha)), strength 0.85: holes filled, visible region kept
                  as is, artifacts included.
Both end with the post-hoc low-frequency gain fix (keep-lights).  The anchor step has three rules: (i) low-frequency gain against the
input with keep-lights, (ii) measured ceiling (--anchor-ceiling), (iii) dark measured ceiling (--dark-ceiling).
Per item writes <work>/<id>/{input.png, alpha.png, raw.png, completed.png, stage_r.json}; skips items whose completed.png exists.
Usage: HF_HUB_OFFLINE=1 python -m lightharmony3d.envmap.complete --manifest <items.json> --work <dir> [--mode clean|faithful --corr-sigma 0.36 --steps 50 --guidance 4 --seed 0]
Ablation switches (all default off, the default call is unchanged):
  --anchor-off   no anchor step at all: no in-loop correction, no output fix (completed = raw)
  --no-inloop    the three rules on the output only, not inside the sampling loop
  --no-fade      rule (i) gain not faded out over luminance 0.5-0.9 (with --dark-min-elev -90: the full rules without their range limits)
  --no-gain      rule (i) off (no low-frequency gain, no keep-lights clamp); rules (ii) / (iii) as asked"""
import argparse, json, os, sys, time
import numpy as np, torch
from PIL import Image

from lightharmony3d import paths
from lightharmony3d.envmap.manifest import WORK
from lightharmony3d.envmap.exposure_fix import fit_gain, lin, srgb, stats, LUM

W = paths.klein_base(); REPO = "black-forest-labs/FLUX.2-klein-base-9B"
QWEN = paths.qwen3_8b()
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")   # prompt files shipped with the package
PROMPT_DIR = f"{PROMPTS}/indoor"


def lum(a): return a[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
def psnr(a, b, m):
    d = ((a.astype(np.float32) - b.astype(np.float32)) ** 2)[m].mean(); return float(99.0 if d == 0 else 10 * np.log10(255 ** 2 / d))


def measured_ceiling(Fl, Pl, P, vis, ceil_min=0.1):
    """Anchor-step rule (ii), measured ceiling: the clean redraw tends to paint observed, unclipped lamps at clipped white, and the
    log-luminance LoRA then treats them as lights of unknown magnitude.  Where the input is observed (vis), bright (linear MAX channel
    >= ceil_min; max channel, not luminance, so warm lamps count) and NOT clipped (max channel < 250), the input value is a measured upper
    bound -- the estimate's max-channel ratio r = max(F) / max(P) is soft-kneed, r' = 1 + ln r for r > 1 (all channels scaled alike, hue
    kept); where the estimate CLIPPED such a pixel (max >= 0.98) it goes back to the measured value (hard).  Clipped input pixels are
    handled by keep-lights (never dimmer), holes are untouched."""
    Pm = Pl.max(-1); Fm = Fl.max(-1); m = vis & (Pm >= ceil_min) & (P.max(-1) < 250)
    r = Fm / np.maximum(Pm, 1e-6); over = m & (r > 1.0); hard = over & (Fm >= 0.98)      # hard: the estimate CLIPPED a measured pixel -> back to the measurement
    fac = np.ones_like(r); fac[over] = (1.0 + np.log(r[over])) / r[over]; fac[hard] = 1.0 / r[hard]   # soft knee elsewhere (1 + ln r)
    out = Fl * fac[..., None]
    return out, dict(n_candidates=int(m.sum()), n_over=int(over.sum()), n_hard=int(hard.sum()), r_max_before=float(r[m].max()) if m.any() else None,
                     r_max_after=float((out.max(-1)[m] / np.maximum(Pm[m], 1e-6)).max()) if m.any() else None, ceil_min=ceil_min)


def dark_ceiling(Fl, Pl, vis, ceil_min=0.1, floor=0.01, sigma=4.0, min_elev=0.0):
    """Anchor-step rule (iii), dark measured ceiling: observed DARK pixels (linear max channel < ceil_min) are measurements too.  The gain
    fit skips them (min channel <= 0.01) and rule (ii) only looks at bright ones, so the black sky of a scene
    captured after dark (S5) can come back as a blue day sky (visible sky 0.01 -> 0.09 without this rule).  Low-frequency cap: on those pixels the estimate's blurred max channel may not
    exceed max(blurred input max channel, floor); the factor is low-pass, so the model's texture stays and only the level comes down.
    Holes untouched.  Only above min_elev: on the whole sphere it froze the dark smears of a close-up table (SynCom artwall) into black
    blotches; below the horizon dark observed pixels are mostly reconstruction artifacts, and the sky / ceiling is what lights the insertion."""
    import cv2
    h = Pl.shape[0]; elev = 90.0 - 180.0 * (np.arange(h) + 0.5) / h
    m = vis & (Pl.max(-1) < ceil_min) & (elev > min_elev)[:, None]
    if not m.any(): return Fl, dict(n_dark=0, n_over=0)
    mf = m.astype(np.float32); den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigma), 1e-6)
    lp = lambda x: cv2.GaussianBlur(x.astype(np.float32) * mf, (0, 0), sigma) / den   # noqa: E731
    r = lp(Fl.max(-1)) / np.maximum(lp(Pl.max(-1)), floor); over = m & (r > 1.0)
    fac = np.ones_like(r); fac[over] = 1.0 / r[over]
    return Fl * fac[..., None], dict(n_dark=int(m.sum()), n_over=int(over.sum()), r_max=float(r[m].max()), floor=floor, sigma=sigma, min_elev=min_elev)


def exposure_fix(A, P, al, thr=0.97, ceiling=False, ceil_min=0.1, dark=False, dark_floor=0.01, dark_min_elev=0.0, gain=True, fade=True):
    """keep-lights exposure fix on arrays (A = model output, P = input, both uint8 RGB; al = alpha 0..1); ceiling = rule (ii) too; dark = rule (iii)"""
    vis = al > thr; Pl = lin(P); ok = vis & (Pl.min(-1) > 0.01) & (Pl.max(-1) < 0.9)
    Al = lin(A); G = fit_gain(Al, Pl, ok) if gain else np.ones_like(Al)
    t = np.clip(((Pl @ LUM) - 0.5) / 0.4, 0, 1); w = t * t * (3 - 2 * t) if fade else np.zeros_like(t)
    G = G ** (1 - w)[..., None]; Fl = Al / G
    clipped = vis & (P.max(-1) >= 250)
    if gain: Fl[clipped] = np.maximum(Fl[clipped], Pl[clipped])
    cs = ds = None
    if ceiling: Fl, cs = measured_ceiling(Fl, Pl, P, vis, ceil_min)
    if dark: Fl, ds = dark_ceiling(Fl, Pl, vis, ceil_min, dark_floor, min_elev=dark_min_elev)
    F = (srgb(Fl) * 255 + 0.5).astype(np.uint8)
    return F, dict(before=stats(A, P, vis), after=stats(F, P, vis), gain_min=float(G.min()), gain_max=float(G.max()), n_ok=int(ok.sum()), ceiling=cs, dark=ds)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=f"{WORK}/items.json"); ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--mode", default="clean", choices=["clean", "faithful"]); ap.add_argument("--strength", type=float, default=None, help="default: clean 1.0, faithful 0.85")
    ap.add_argument("--corr-sigma", type=float, default=0.36); ap.add_argument("--steps", type=int, default=50); ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--work", default=WORK); ap.add_argument("--prompt-dir", default=PROMPT_DIR, help="dir with prompt.txt + negative.txt (default: prompts/indoor; prompts/outdoor is used for outdoor items, see --prompt-dir-outdoor)")
    ap.add_argument("--anchor-ceiling", action="store_true", help="anchor-step rule (ii), measured ceiling: observed, bright (linear max channel >= --ceil-min), unclipped input pixels cap the estimate (soft knee 1 + ln r), applied at the sigma-0.36 anchor step and in the post fix")
    ap.add_argument("--ceil-min", type=float, default=0.1, help="min linear max-channel of the input pixel to be a measured ceiling (near-black excluded: ratio noisy); 0.4 missed lamps painted larger than in the input")
    ap.add_argument("--prompt-dir-outdoor", default=f"{PROMPTS}/outdoor", help="prompt for items with kind == outdoor (the indoor prompt turned S5's dark sky into walls); '' = use --prompt-dir for all")
    ap.add_argument("--dark-ceiling", action="store_true", help="anchor-step rule (iii): observed dark pixels (linear max < --ceil-min) cap the estimate's low-frequency level at max(input, --dark-floor); in-loop and post")
    ap.add_argument("--dark-floor", type=float, default=0.01); ap.add_argument("--dark-min-elev", type=float, default=0.0, help="rule (iii) only above this elevation (deg)")
    ap.add_argument("--anchor-off", action="store_true", help="ablation: no anchor step (no in-loop correction, no output fix)")
    ap.add_argument("--no-inloop", action="store_true", help="ablation: rules on the output only"); ap.add_argument("--no-fade", action="store_true", help="ablation: no 0.5-0.9 fade of rule (i)")
    ap.add_argument("--no-gain", action="store_true", help="ablation: rule (i) off")
    ap.add_argument("--cooldown", type=float, default=0.0, help="seconds to idle after every image (eases sustained GPU load)"); a = ap.parse_args()
    strength = a.strength if a.strength is not None else (1.0 if a.mode == "clean" else 0.85)
    items = json.load(open(a.manifest))
    if a.ids: items = [i for i in items if i["id"] in a.ids]
    todo = [i for i in items if not os.path.exists(f"{a.work}/{i['id']}/completed.png")]
    print(f"items {len(items)} todo {len(todo)} | mode {a.mode} strength {strength} corr_sigma {a.corr_sigma if a.mode == 'clean' else None} steps {a.steps} guidance {a.guidance} seed {a.seed}", flush=True)
    if not todo: print("STAGE_R_DONE"); return
    P = open(f"{a.prompt_dir}/prompt.txt").read().strip(); NEG = open(f"{a.prompt_dir}/negative.txt").read().strip(); print("prompt_dir", a.prompt_dir, flush=True)
    outdoor_dir = a.prompt_dir_outdoor if (a.prompt_dir_outdoor and any(i.get("kind") == "outdoor" for i in todo)) else None
    if outdoor_dir: P_o = open(f"{outdoor_dir}/prompt.txt").read().strip(); NEG_o = open(f"{outdoor_dir}/negative.txt").read().strip(); print("prompt_dir (outdoor items)", outdoor_dir, flush=True)
    from transformers import Qwen3ForCausalLM, Qwen2TokenizerFast
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    mod = sys.modules[Flux2KleinPipeline.__module__]; compute_empirical_mu = mod.compute_empirical_mu
    t0 = time.time()
    tok = Qwen2TokenizerFast.from_pretrained(QWEN); te = Qwen3ForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16)
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.bfloat16); sched = FlowMatchEulerDiscreteScheduler.from_pretrained(REPO, subfolder="scheduler")
    pipe = Flux2KleinPipeline(scheduler=sched, vae=vae, text_encoder=te, tokenizer=tok, transformer=None, is_distilled=False)
    with torch.no_grad():
        e_pos = pipe.encode_prompt(P, device="cpu")[0]; e_neg = pipe.encode_prompt(NEG, device="cpu")[0]
        e_pos_o, e_neg_o = (pipe.encode_prompt(P_o, device="cpu")[0], pipe.encode_prompt(NEG_o, device="cpu")[0]) if outdoor_dir else (None, None)
    pipe.text_encoder = None; del te; import gc; gc.collect()
    tr = Flux2Transformer2DModel.from_single_file(f"{W}/flux-2-klein-base-9b.safetensors", config=REPO, subfolder="transformer", torch_dtype=torch.bfloat16)
    pipe.register_modules(transformer=tr); pipe.to("cuda"); e_pos, e_neg = e_pos.to("cuda", torch.bfloat16), e_neg.to("cuda", torch.bfloat16)
    if outdoor_dir: e_pos_o, e_neg_o = e_pos_o.to("cuda", torch.bfloat16), e_neg_o.to("cuda", torch.bfloat16)
    print(f"loaded in {time.time() - t0:.0f} s; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    import cv2
    # record the model output of every scheduler step (x0 = x - sigma * v) for the in-loop correction
    state = {}; orig_step = pipe.scheduler.step
    def rec_step(model_output, timestep, sample, **kw):
        state["v"] = model_output.float(); state["x"] = sample.float(); return orig_step(model_output, timestep, sample, **kw)
    pipe.scheduler.step = rec_step
    bn_m = vae.bn.running_mean.view(1, -1, 1, 1).float(); bn_s = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).float()
    Hh, Wd = 32, 64
    def unpack(l): return l.permute(0, 2, 1).reshape(1, 128, Hh, Wd)
    def pack(z): return z.reshape(1, 128, Hh * Wd).permute(0, 2, 1)
    @torch.no_grad()
    def dec(z):
        img = vae.decode(pipe._unpatchify_latents(z.float() * bn_s + bn_m).to(torch.bfloat16), return_dict=False)[0]
        return ((img.float().clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0).cpu().numpy()
    @torch.no_grad()
    def enc(img):
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].to("cuda", torch.bfloat16) * 2 - 1
        return pipe._encode_vae_image(t, generator=None).float()
    full = np.linspace(1.0, 1 / a.steps, a.steps)
    for it in todo:
        od = f"{a.work}/{it['id']}"; os.makedirs(od, exist_ok=True)
        pano = Image.open(it["pano"]).convert("RGB").resize((1024, 512), Image.LANCZOS); pano.save(f"{od}/input.png"); Pn = np.array(pano)
        alim = Image.open(it["alpha"]).convert("L").resize((1024, 512), Image.BILINEAR); alim.save(f"{od}/alpha.png")
        al = np.array(alim).astype(np.float32) / 255; vis = al > 0.97; hole = al < 0.5
        Pl = lin(Pn); Lp = Pl @ LUM; tt = np.clip((Lp - 0.5) / 0.4, 0, 1); w_px = tt * tt * (3 - 2 * tt)
        ok_px = vis & (Pl.min(-1) > 0.01) & (Pl.max(-1) < 0.9); clipped = vis & (Pn.max(-1) >= 250)
        with torch.no_grad():
            img_t = pipe.image_processor.preprocess(pano, height=512, width=1024).to("cuda", torch.bfloat16)
            z0 = pipe._encode_vae_image(img_t, generator=None).float()
        al_lat = torch.from_numpy(cv2.resize(al, (Wd, Hh), interpolation=cv2.INTER_AREA)).to("cuda")[None, None]
        t_start = int(a.steps - a.steps * strength); sig = full[t_start:]
        mu = compute_empirical_mu(image_seq_len=Hh * Wd, num_steps=len(sig)); sg = float(np.exp(mu) / (np.exp(mu) + (1 / sig[0] - 1)))
        sigma_px = sg + (1 - sg) * (1 - al_lat)
        g = torch.Generator("cuda").manual_seed(a.seed); t1 = time.time()
        noise = torch.randn(z0.shape, generator=g, device="cuda", dtype=torch.float32)
        init = ((1 - sigma_px) * z0 + sigma_px * noise).to(torch.bfloat16)
        log = dict(n=0, at=None, gain=None, ceil=None, dark=None)
        def cb(p, i, t, kw):
            if a.mode != "clean" or log["n"] > 0 or a.anchor_off or a.no_inloop: return {}
            S = p.scheduler.sigmas; s_i = float(S[i]); s_n = float(S[i + 1]) if i + 1 < len(S) else 0.0
            if s_n > a.corr_sigma: return {}
            lat = kw["latents"].float(); x0 = state["x"] - s_i * state["v"]
            I = dec(unpack(x0)); Il = lin((I * 255).astype(np.float32)); G = fit_gain(Il, Pl, ok_px) if not a.no_gain else np.ones_like(Il)
            G = G ** (1 - (0 * w_px if a.no_fade else w_px))[..., None]; Fl = Il / G
            if not a.no_gain: Fl[clipped] = np.maximum(Fl[clipped], Pl[clipped])
            if a.anchor_ceiling: Fl, log["ceil"] = measured_ceiling(Fl, Pl, Pn, vis, a.ceil_min)
            if a.dark_ceiling: Fl, log["dark"] = dark_ceiling(Fl, Pl, vis, a.ceil_min, a.dark_floor, min_elev=a.dark_min_elev)
            d = pack(enc(I) - enc(np.clip(srgb(Fl), 0, 1)))
            log["n"] += 1; log["at"] = (i, round(s_n, 3)); log["gain"] = [float(G.min()), float(G.max())]
            return {"latents": (lat - (1 - s_n) * d).to(kw["latents"].dtype)}
        use_o = bool(outdoor_dir) and it.get("kind") == "outdoor"
        out = pipe(image=[pano], latents=init, sigmas=list(sig), num_inference_steps=len(sig), prompt_embeds=e_pos_o if use_o else e_pos, negative_prompt_embeds=e_neg_o if use_o else e_neg,
                   height=512, width=1024, guidance_scale=a.guidance, generator=g, callback_on_step_end=cb).images[0]
        dt = time.time() - t1; out.save(f"{od}/raw.png"); A = np.array(out)
        if a.anchor_off: F, fx = A.copy(), dict(anchor_off=True)
        else: F, fx = exposure_fix(A, Pn, al, ceiling=a.anchor_ceiling, ceil_min=a.ceil_min, dark=a.dark_ceiling, dark_floor=a.dark_floor, dark_min_elev=a.dark_min_elev, gain=not a.no_gain, fade=not a.no_fade)
        Image.fromarray(F).save(f"{od}/completed.png")
        La = lum(A); Lf = lum(F)
        r = dict(id=it["id"], mode=a.mode, strength=strength, corr_sigma=a.corr_sigma if a.mode == "clean" else None, corrected_at=log["at"], inloop_gain=log["gain"],
                 anchor_ceiling=a.anchor_ceiling, inloop_ceiling=log["ceil"], dark_ceiling=a.dark_ceiling, inloop_dark=log["dark"],
                 t5=dict(anchor_off=a.anchor_off, no_inloop=a.no_inloop, no_fade=a.no_fade, no_gain=a.no_gain, dark_min_elev=a.dark_min_elev),
                 prompt="outdoor" if use_o else os.path.basename(a.prompt_dir.rstrip("/")),
                 sigma_g=round(sg, 3), steps=len(sig), guidance=a.guidance, seed=a.seed, seconds=round(dt, 1),
                 hole_pct=round(float(100 * hole.mean()), 2), vis_pct=round(float(100 * vis.mean()), 2),
                 raw_vis_psnr=psnr(A, Pn, vis), raw_mean_ratio=float(La[vis].mean() / max(lum(Pn)[vis].mean(), 1e-6)),
                 fixed_vis_psnr=psnr(F, Pn, vis), fixed_mean_ratio=float(Lf[vis].mean() / max(lum(Pn)[vis].mean(), 1e-6)),
                 hole_dark_pct=float(100 * (Lf[hole] < 25).mean()) if hole.sum() else None, fix=fx)
        json.dump(r, open(f"{od}/stage_r.json", "w"), indent=1)
        if a.cooldown > 0: torch.cuda.synchronize(); time.sleep(a.cooldown)
        print(f"{it['id']:22s} {a.mode} s{strength:g} sigma_g {sg:.2f} {len(sig)} steps {dt:5.1f} s" + (f" corr at {log['at']} gain {log['gain'][0]:.2f}-{log['gain'][1]:.2f}" if log["at"] else "")
              + (f" ceil {log['ceil']['n_over']}/{log['ceil']['n_candidates']} px (hard {log['ceil']['n_hard']}) r_max {log['ceil']['r_max_before']:.2f}->{log['ceil']['r_max_after']:.2f}" if log["ceil"] else "") + f" | hole {r['hole_pct']:.1f}% | raw PSNR {r['raw_vis_psnr']:.1f} x{r['raw_mean_ratio']:.2f} -> fixed PSNR {r['fixed_vis_psnr']:.1f} x{r['fixed_mean_ratio']:.2f} (lin mid x{((fx.get('after') or {}).get('lin_mid') or 0):.2f}) | hole still dark {r['hole_dark_pct']}", flush=True)
    print("STAGE_R_DONE", flush=True)


if __name__ == "__main__":
    main()
