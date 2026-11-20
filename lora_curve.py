import logging
import re

import comfy.hooks
import comfy.utils
import folder_paths


def parse_curve(text):
    """'0:0, 0.5:1' -> [(0.0, 0.0), (0.5, 1.0)]  (x = fraction of steps, y = strength)"""
    pts = []
    for part in re.split(r"[,;\n]+", text):
        part = part.strip()
        if not part:
            continue
        try:
            x, y = part.split(":")
            pts.append((float(x), float(y)))
        except ValueError:
            raise ValueError(
                f"LoRA Curve: can't read '{part}'. Use 'position:strength' pairs, e.g. 0:0, 0.5:1"
            )
    if not pts:
        raise ValueError("LoRA Curve: curve is empty. Example: 0:0, 0.5:1")
    pts.sort(key=lambda p: p[0])
    return pts


def sample_curve(pts, x):
    """Linear interpolation, held flat before the first and after the last point."""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def sigma_to_percent(ms, sigma):
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if ms.percent_to_sigma(mid) > sigma:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def step_bounds(model, sigmas):
    ms = model.get_model_object("model_sampling")
    n = len(sigmas) - 1
    sig = [float(x) for x in sigmas]
    bounds = (
        [0.0]
        + [sigma_to_percent(ms, (sig[i - 1] + sig[i]) / 2) for i in range(1, n)]
        + [1.0]
    )
    return n, bounds


class LoraHookLoad:
    """Load one LoRA with its own strength curve. Chain nodes via prev_hooks to stack LoRAs."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "sigmas": ("SIGMAS",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                     "tooltip": "Max strength. The curve is multiplied by this."},
                ),
                "curve": (
                    "STRING",
                    {"multiline": True, "default": "0:0, 0.5:1", "dynamicPrompts": False},
                ),
                "keyframes": (
                    "INT",
                    {"default": 10, "min": 2, "max": 100,
                     "tooltip": "More = smoother curve but slower (LoRA is re-patched at each keyframe)"},
                ),
                "low_vram": (
                    "BOOLEAN",
                    {"default": True,
                     "tooltip": "Don't cache patched weights per keyframe (less VRAM, slower). Use the MODEL output of the last Hook Load node for this to take effect."},
                ),
            },
            "optional": {
                "prev_hooks": ("HOOKS",),
            },
        }

    RETURN_TYPES = ("HOOKS", "MODEL")
    RETURN_NAMES = ("HOOKS", "model")
    FUNCTION = "load"
    CATEGORY = "conditioning"

    def load(self, model, sigmas, lora_name, strength, curve, keyframes, low_vram, prev_hooks=None):
        pts = parse_curve(curve)
        n, bounds = step_bounds(model, sigmas)

        k = max(2, min(keyframes, n))
        kf_group = comfy.hooks.HookKeyframeGroup()
        last = None
        for j in range(k):
            step = (j * n) // k          # first step of this segment
            frac = step / n              # fraction of sampled steps elapsed
            val = sample_curve(pts, frac)
            if last is not None and abs(val - last) < 1e-6:
                continue                 # same strength as before: no re-patch needed
            last = val
            kf_group.add(
                comfy.hooks.HookKeyframe(strength=val, start_percent=bounds[step])
            )

        path = folder_paths.get_full_path("loras", lora_name)
        lora = comfy.utils.load_torch_file(path, safe_load=True)
        hooks = comfy.hooks.create_hook_lora(
            lora=lora, strength_model=strength, strength_clip=0.0
        )
        # keyframes go on THIS lora's hooks before combining, so each lora keeps its own curve
        hooks.set_keyframes_on_hooks(hook_kf=kf_group)
        if prev_hooks is not None:
            hooks = prev_hooks.clone_and_combine(hooks)

        if low_vram:
            try:
                model = model.clone()
                model.set_hook_mode(comfy.hooks.EnumHookMode.MinVram)
            except Exception as e:
                logging.warning(f"LoRA Hook Load: couldn't set low-vram hook mode ({e})")
        return (hooks, model)


def parse_pattern(text):
    """'1,0' or '1|0|0' -> [1.0, 0.0, 0.0]  (multipliers of the LoRA strength, cycled by step)"""
    vals = []
    for part in re.split(r"[,|;\s]+", text.strip()):
        if not part:
            continue
        try:
            vals.append(float(part))
        except ValueError:
            raise ValueError(
                f"LoRA Alternate: can't read '{part}'. Use numbers like 1,0 or 1,0,0 or 1,0.5,0"
            )
    if not vals:
        raise ValueError("LoRA Alternate: pattern is empty. Example: 1,0")
    return vals


class LoraHookAlternate:
    """Switch a LoRA on/off (or between strengths) by step, cycling a pattern. Chain via prev_hooks."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "sigmas": ("SIGMAS",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                     "tooltip": "Strength when the pattern says 1. The pattern is multiplied by this."},
                ),
                "pattern": (
                    "STRING",
                    {"multiline": False, "default": "1,0", "dynamicPrompts": False,
                     "tooltip": "Cycles by step. 1,0 = on/off every other step. 1,0,0 = on every third step. 1,0.5,0 also works."},
                ),
                "low_vram": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "prev_hooks": ("HOOKS",),
            },
        }

    RETURN_TYPES = ("HOOKS", "MODEL")
    RETURN_NAMES = ("HOOKS", "model")
    FUNCTION = "load"
    CATEGORY = "conditioning"

    def load(self, model, sigmas, lora_name, strength, pattern, low_vram, prev_hooks=None):
        vals = parse_pattern(pattern)
        n, bounds = step_bounds(model, sigmas)

        kf_group = comfy.hooks.HookKeyframeGroup()
        last = None
        for i in range(n):
            val = vals[i % len(vals)]
            if last is not None and abs(val - last) < 1e-6:
                continue                 # same as previous step: no re-patch needed
            last = val
            kf_group.add(comfy.hooks.HookKeyframe(strength=val, start_percent=bounds[i]))

        path = folder_paths.get_full_path("loras", lora_name)
        lora = comfy.utils.load_torch_file(path, safe_load=True)
        hooks = comfy.hooks.create_hook_lora(
            lora=lora, strength_model=strength, strength_clip=0.0
        )
        hooks.set_keyframes_on_hooks(hook_kf=kf_group)
        if prev_hooks is not None:
            hooks = prev_hooks.clone_and_combine(hooks)

        if low_vram:
            try:
                model = model.clone()
                model.set_hook_mode(comfy.hooks.EnumHookMode.MinVram)
            except Exception as e:
                logging.warning(f"LoRA Hook Alternate: couldn't set low-vram hook mode ({e})")
        return (hooks, model)


class LoraHooksApply:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"conditioning": ("CONDITIONING",), "hooks": ("HOOKS",)}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "apply"
    CATEGORY = "conditioning"

    def apply(self, conditioning, hooks):
        out = []
        for t in conditioning:
            d = t[1].copy()
            prev = d.get("hooks")
            d["hooks"] = prev.clone_and_combine(hooks) if prev is not None else hooks
            out.append([t[0], d])
        return (out,)
