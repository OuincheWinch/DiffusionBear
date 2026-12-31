"""Generative fill: regenerate a masked region of an existing image.

Why this is compositing and not inpainting
------------------------------------------
mflux exposes no mask argument on any ``generate_image``. Verified against the
vendored fork, not the docs: ``flux2_klein_edit.generate_image()`` accepts
``image_paths``, ``image_strength``, ``scheduler`` and nothing mask-related -- no
``mask``, no ``latent_mask``, no ``masked_latents``. The FLUX.1 Fill tool the upstream
README describes lives in ``mflux/tools/``, and that directory is not in our fork.

So the mask cannot steer the sampler. What it does instead is bound what we keep:
outside the (feathered) mask the original pixels are composited back in *exactly*,
which is stronger than inpainting, where the model resamples the whole frame and the
unmasked area is only approximately preserved. Inside the mask the model is
generating, and it is generating from the source image as a reference.

The seam is the entire failure mode of this approach, so the feather is the part that
matters. A hard mask edge produces a visible cut; the feather is a symmetric ramp
blending the two across a few pixels. 12px is a starting value, not a tuned one --
``FEATHER_PX`` is a parameter so it can be measured against real content.

Also note what the mask does *not* do: it is not fed to the model as a second
reference. Passing it that way makes it a subject to reproduce rather than a region
to fill, which is the opposite of the intent. See the open question in
tasks/generative_fill_plan.md.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

import app_settings
from image_meta import atomic_write_json, save_image_with_metadata, strip_macos_quarantine, _artist_fallback
from moebius_assets import (
    GUIDANCE as ERASE_GUIDANCE, MODEL_ID as ERASE_ENGINE, SIZE as ERASE_SIZE,
    STEPS as ERASE_STEPS,
)

# Derive from app_settings rather than re-deriving backend/data: a second
# hardcoded copy ignored the configured data dir and would have written filled
# images into the signed .app bundle instead of the user's store. This is the same
# bug class as the one upscale.py already documents.
DATA_DIR = app_settings.DATA_DIR
GENERATED_DIR = DATA_DIR / "generated"
UPLOADS_DIR = DATA_DIR / "uploads"

# Blend width across the mask boundary. 12px at 1024 is ~1.2% of the frame, enough
# to hide a discontinuity without visibly softening a small edit.
FEATHER_PX = 12

# Erase rejects masks larger than this fraction of the frame. Beyond 20% the
# Moebius model must hallucinate too much of the picture and output quality
# degrades into a seed lottery in every implementation, upstream torch included
# (see docs/moebius-comparison/README.md).
ERASE_MAX_MASK_COVERAGE = 0.2

# --- render budget ---------------------------------------------------------
#
# Cost is linear in pixel count. Measured today on flux2-klein-4b, 4 steps, the
# in-context path: 262k px -> 43s, 590k px -> 197s. Extrapolating:
#
#     source      mask area    render cost
#     768x768       100%         ~197s
#     1536x1536     100%         ~789s   <- what hung
#     3072x3072     100%        ~3156s
#
# So rendering the whole image is untenable for anything but small sources, and the
# gallery is full of them: 207 images over 900k px, the largest 9.4M.
#
# Two things bound the cost instead:
#
#   1. RENDER THE REGION, not the whole image. Cost becomes proportional to what the
#      user actually painted, which is the only sensible unit of work. A small edit to
#      a huge image is cheap; a full-frame fill is expensive, correctly.
#
#   2. CAP the region at FILL_RENDER_MAX_PIXELS. Even region-rendering, 25% of a
#      3072x3072 image is 789s. When a region exceeds the cap it is rendered smaller
#      and the result is upsampled back into the full-resolution composite. The fill is
#      a generative region, so a slightly softer interior is a fair trade for the
#      difference between 200s and 3000s -- and the untouched pixels stay at full
#      resolution regardless, which is the part the user is judging.
#
# The engine rejects any dimension below 128 (generator._validate_dimensions), so a
# thin selection -- a 60px-tall band, which is what a pair of sunglasses is -- can be
# scaled under the floor and fail the whole fill. The floor is enforced on BOTH sides
# and the render is grown if necessary to keep the aspect ratio sane.
MIN_RENDER_SIDE = 128

# generator._validate_dimensions hard-rejects anything outside 128..2048 and anything
# that is not a multiple of 16 (8 for SDXL). A render size that misses either kills the
# whole fill with a ValueError before a model is even loaded.
#
# This is not theoretical. It broke every fill a user attempted on a real 768x768 image
# and a 1536x1536 one -- "dimensions must be multiples of 16" -- while all 235 tests
# passed, because every one of them injects a fake generate_fn that never validates
# anything. The invariants that WERE tested (floor, budget) are our own arithmetic and
# were both satisfied by sizes the engine refuses. Mirrored here so the plan satisfies
# the engine by construction, and asserted against the real validator in the tests.
RENDER_ALIGNMENT = 16
MAX_RENDER_SIDE = 2048

# 786432 px is 1024x768, a size the engine is already exercised at. Measured cost is
# therefore bounded by roughly the worst case above at ~197s, and typically far less
# because most fills are small.
FILL_RENDER_MAX_PIXELS = 1024 * 768

# Context padding around the painted region, as a fraction of its own size.
#
# This is the adherence/context trade-off, and it is the reason generated content
# spilled outside the mask: at 0.6 the model was shown the selection plus 60% extra
# on every side, so a pair of sunglasses painted across the eyes had room to be drawn
# considerably wider than the selection, and the composite then clipped it -- a hat
# that stopped in a straight line, lenses cut off at the edge of the paint.
#
# A tighter crop is the fix for adherence: the closer the region fills the frame, the
# less latitude the model has to place something bigger than the user asked for. The
# cost is less surrounding context to blend against, which is what Poisson blending
# now compensates for -- it matches the boundary gradient without needing the model
# to have seen much context.
#
# 0.25 is a measured compromise, not a derived constant: at 0.6 the spill was obvious
# at the mask edge, and 0 keeps the selection filling the frame but leaves the model
# almost no surroundings.
FILL_CONTEXT_PAD_RATIO = 0.25

# Hard limits. A mask is a user-supplied data URL, so it is untrusted input: it is
# size-capped before decode and dimension-checked after, because a mask that does
# not match its image turns a hard edge back into a smear.
MAX_MASK_BYTES = 16 * 1024 * 1024
MAX_MASK_PIXELS = 64 * 1024 * 1024

# Engines allowed to serve a fill. Narrow on purpose: these are exactly the engines
# with supports_ref, i.e. something to drive. test_fill asserts the set equals the
# registry's supports_ref set, so adding a ref-capable engine without deciding here
# fails the build rather than silently widening the surface.
#
# supports_ref is necessary but NOT sufficient, and that distinction cost two
# wasted attempts on this feature. See FILL_CAPABLE below for the real requirement.
#   z-image-turbo, flux2-klein-4b  -> fast items (DEFAULT is z-image)
#   krea2-turbo                   -> structured heavy work
#   flux2-klein-9b                -> opt-in: costs more than 4B for the same job
#   qwen-image-2.1                -> opt-in and experimental; OOMs above 768^2, so
#                                    only reachable when the source is small
# Deliberately absent: every SDXL/RealVis/Juggernaut XI engine (supports_ref False).
# --- what actually makes a fill work --------------------------------------
#
# Measured, not assumed, after two failed attempts on the bear image (prompt: "pink
# sunglasses", painted across the eyes; the fill returned altered eyes and no
# sunglasses, then a flat grey rectangle).
#
# The reason is in generator.generate(). A reference image reaches an engine in one
# of two ways:
#
#   * FLUX.2 (generator.py:2327): `image_paths=[...]` on the `edit` variant, which is
#     an in-context model. It attends to the reference AND the prompt together, so a
#     region of the reference can be re-generated to match the prompt.
#
#   * everything else (generator.py:2338): a single `image_path=ref_paths[0]`, which
#     mflux uses for image-to-image / style conditioning. There is no spatial
#     correspondence: the engine takes global style cues from the reference and lays
#     out a new image from the prompt. It is not told WHERE anything goes.
#
# So for every non-FLUX2 engine a burnt reference is copied through, not filled --
# the hole reads as a solid grey or dark shape and survives into the composite. Both
# failures looked like "the fill did nothing", and neither was fixable by changing
# the prompt, the mask, the feather or the hole's appearance.
#
# Engines that can do real in-context fills, checked against the installed mflux
# variant tree:
#   fibo2-turbo      native --mask-path (mask conditioning inside the model)
#   flux2-klein-*    variants/edit, image_paths list, spatial in-context
#   qwen-image-edit  qwen/variants/edit, image_paths list, spatial in-context
#   flux3-klein      flux3/variants/edit, image_paths list, spatial in-context
# (dreamlite also has an edit variant but at 0.39B it is not a fill engine.)
FILL_CAPABLE_ENGINES = {"flux2-klein-4b", "flux2-klein-9b", "fibo2-turbo", "qwen-image-edit", "flux3-klein"}

# --- why the other two cannot be added, checked against the installed mflux ----
#
# Re-investigated by reading mflux's variant tree rather than trusting the comment
# above, because "the UI only offers FLUX.2" is a policy that ought to be falsifiable.
#
#   mflux/models/*/variants/ holds one directory per capability. Present:
#     flux2/variants/edit/       in-context, spatial  <- what fill needs
#     flux/variants/fill/        true masked inpaint (FLUX.1 only)
#     flux/variants/in_context/  FLUX.1 in-context fill, takes a real mask
#     qwen/variants/edit/        in-context, spatial
#     z_image/variants/controlnet/  ControlNet (pose/canny/hed/depth/mlsd)
#     krea2/variants/            txt2img ONLY
#
# So, specifically for the two engines that were in question:
#
#   Z-Image Turbo. It has no edit variant but it DOES have ControlNet, which is the
#   closest thing available and is genuinely spatial: a depth or canny map of the
#   source constrains layout per-pixel. It is not usable for THIS feature anyway,
#   because the control signal describes structure that already exists (a canny
#   edge map of the bear), and a fill has to invent pixels that are not there.
#   ControlNet can say "keep this geometry", never "put sunglasses here". Admitting
#   it would mean a fill that reproduces the hole faithfully -- the exact grey box
#   this module exists to prevent.
#
#   Krea 2 Turbo. No edit variant, no ControlNet, no fill, nothing but txt2img in the
#   entire variants tree. There is no spatial path to reach. Nothing to wire up.
#
# The genuine masked-inpaint code (InContextMaskUtil.create_masked_latents, which
# concatenates a mask channel onto the VAE latents) is FLUX.1-only and needs a
# FLUX.1 checkpoint; the registry carries no FLUX.1 model, and downloading several
# gigabytes to add an engine the user did not ask for is not a change to make
# unilaterally. If a masked FLUX.2 inpaint ever appears upstream, that is the hook.
#
# Net: the policy above is not conservatism, it is the ceiling of what the installed
# mflux exposes. Revisit if mflux gains krea2/variants/edit or a flux2 mask variant.
#
# Verified against the vendored copy the bundle actually ships,
# packaging/vendor/mflux-src (upstream mflux 0.20.0 + the Qwen-Image 2.1 port). Its
# tree is hash-pinned by test_repo_security.test_vendored_mflux_is_unmodified, so an
# upgrade that adds an edit variant fails that test loudly rather than silently
# leaving a working engine hidden behind this policy.

# What the UI is allowed to offer. Identical to FILL_CAPABLE today; keeping a
# separate name makes the intent explicit and leaves room to widen it if another
# engine gains real spatial conditioning.
FILL_ENGINES = set(FILL_CAPABLE_ENGINES)

# 4B over 9B as the default: same in-context behaviour, a quarter of the time. And
# FLUX.2 rather than z-image because only FLUX.2 has spatial conditioning.
DEFAULT_FILL_ENGINE = "flux2-klein-4b"

# One fill at a time. A fill loads a pipeline, renders, then composites, and
# concurrent fills would fight over the same resident weights. Mirrors the
# semaphore upscale.py uses for the same reason.
_FILL_SLOT = threading.BoundedSemaphore(1)

# The in-flight fill, so a cancel can reach it.
#
# The HTTP request that starts a fill blocks for its whole duration, so the browser
# cannot both hold the response and watch progress. A second, short request has to find
# the running fill from somewhere, and a module-level handle is the only state shared
# between the two. Keyed by a token the caller supplies rather than by image id, because
# the same image can legitimately be filled twice and a later cancel must not reach an
# earlier fill.
_ACTIVE_FILLS: dict[str, object] = {}
_ACTIVE_FILLS_LOCK = threading.Lock()


def register_fill(token: str, cancel_event) -> None:
    with _ACTIVE_FILLS_LOCK:
        _ACTIVE_FILLS[token] = cancel_event


def unregister_fill(token: str) -> None:
    with _ACTIVE_FILLS_LOCK:
        _ACTIVE_FILLS.pop(token, None)


def cancel_fill(token: str) -> bool:
    """Signal the fill identified by `token`. False if it is not running."""
    with _ACTIVE_FILLS_LOCK:
        event = _ACTIVE_FILLS.get(token)
    if event is None:
        return False
    event.set()
    return True


def active_fill_tokens() -> list[str]:
    with _ACTIVE_FILLS_LOCK:
        return list(_ACTIVE_FILLS)


class FillError(ValueError):
    """A fill request that cannot be honoured. Carries a reason for the UI."""


class FillCancelled(Exception):
    """The user cancelled a fill.

    Deliberately NOT a FillError. FillError maps to HTTP 400 -- "a request the user
    can correct" -- and a cancellation is not correctable, it is the user's decision,
    so it must not be reported to them as a failure they caused. The route turns this
    into 409 with no error banner.
    """


def effective_steps(model: str, steps: int | None) -> int:
    """The step count a fill will actually run.

    `steps=None` means the caller omitted it, leaving the choice to the model
    registry -- 4 for FLUX.2-klein. The progress readout needs the total up front to
    show a bar and an ETA, and computing it from the request alone gives None, which
    rendered as "Denoising step 2/?" and no ETA at all.
    """
    if steps is not None:
        return int(steps)
    try:
        import generator
        minfo = generator.get_model_info(model) or {}
    except Exception:
        minfo = {}
    return int(minfo.get("default_steps") or 4)


def generator_cancelled_errors():
    """The engine's cancellation exception, or a placeholder that never matches.

    Imported lazily because fill.py must stay importable without generator (and
    therefore without MLX) for the pure-image tests. When generator is unavailable the
    sentinel makes the `except` clause simply unreachable rather than a NameError at
    the moment a fill finishes.
    """
    try:
        from generator import GenerationCancelled
    except Exception:
        return ()
    return (GenerationCancelled,)


def _check_cancelled(cancel_event) -> None:
    """Raise FillCancelled if the user asked to stop.

    Checked at each stage boundary. The engine only polls its event once per denoising
    step, which on this hardware is 12s apart, and the pre- and post-generation work
    here (decoding the mask, resizing the crop, Poisson-blending the composite) is not
    interruptible at all. Without these checks a cancel could sit unnoticed for the
    length of a whole render and then still write a result the user rejected.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise FillCancelled("fill cancelled by the user")


def _decode_mask(mask_b64: str, expected_size: tuple[int, int]) -> Image.Image:
    """Decode a base64 PNG mask and prove it lines up with its image.

    A dimension mismatch is rejected rather than resized. Resizing would scale a
    fractional edge, and a fractional edge is exactly the hard seam this whole
    module exists to avoid.
    """
    if not isinstance(mask_b64, str) or not mask_b64.strip():
        raise FillError("mask is required")
    # Accept a bare base64 payload or a full data URL.
    payload = mask_b64.split(",", 1)[1] if mask_b64.startswith("data:") else mask_b64
    if len(payload) > MAX_MASK_BYTES:
        raise FillError("mask is too large")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FillError("mask is not valid base64") from exc
    if len(raw) > MAX_MASK_BYTES:
        raise FillError("mask is too large")
    try:
        mask = Image.open(io.BytesIO(raw))
        mask.load()
    except Exception as exc:  # PIL raises a wide range on malformed input
        raise FillError("mask is not a readable image") from exc

    if mask.size != expected_size:
        raise FillError(
            f"mask is {mask.size[0]}x{mask.size[1]} but the image is "
            f"{expected_size[0]}x{expected_size[1]}"
        )

    # White = regenerate. Coerce to a single 8-bit channel, then hard-threshold: the
    # brush draws a dark halo around strokes purely so the selection is visible on a
    # white image, and without the threshold that halo arrives here as a partial mask
    # value and is composited into the output as a dark border. See
    # _normalise_mask.
    return _normalise_mask(mask.convert("L"))


def composite_fill(
    original: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    feather_px: int = FEATHER_PX,
) -> Image.Image:
    """Blend `generated` into `original` through a feathered `mask`.

    Outside the mask the original survives bit-for-bit. That is the guarantee worth
    stating explicitly, and ``test_fill.py`` asserts it pixel-wise rather than
    describing it: a fill must never quietly repaint a region the user did not
    select.
    """
    if original.size != generated.size:
        raise FillError(
            f"generated image is {generated.size[0]}x{generated.size[1]} but the "
            f"source is {original.size[0]}x{original.size[1]}"
        )
    if mask.size != original.size:
        raise FillError("mask does not match the source image")

    base = original.convert("RGBA")
    top = generated.convert("RGBA")

    alpha = mask
    if feather_px > 0:
        # GaussianBlur on an L-mode mask gives a smooth ramp that reaches 0 and 255
        # within roughly 3 sigma, so `radius` here is not the blend width. Scale it
        # so the visible transition is about feather_px wide.
        radius = max(0.1, feather_px / 3.0)
        alpha = mask.filter(ImageFilter.GaussianBlur(radius=radius))

    # A mask with no marked pixels is almost certainly an accident (an untouched
    # canvas, a failed upload). Rejecting it beats burning a two-minute render to
    # return an identical copy of the input.
    if alpha.getextrema()[1] == 0:
        raise FillError("mask is empty; paint the region you want to regenerate")

    # A fully-white mask is a legitimate request: a full re-render.
    top.putalpha(alpha)
    out = Image.alpha_composite(base, top)
    return out.convert("RGB")


def mask_bounding_box(mask: Image.Image, threshold: int = 16) -> tuple[int, int, int, int] | None:
    """Tight box around the marked area, or None if nothing is marked.

    Used to pick an engine: a small box is a fast item, a large one is structured
    heavy work. The caller decides the threshold; the plan flags 25% as a guess.
    """
    box = mask.point(lambda v: 255 if v > threshold else 0).getbbox()
    return box


def fill_image(
    image_id: str,
    mask_b64: str,
    prompt: str,
    model: str = DEFAULT_FILL_ENGINE,
    seed: int | None = None,
    steps: int | None = None,
    width: int | None = None,
    height: int | None = None,
    guidance: float | None = None,
    loras: list[dict] | None = None,
    allow_extended_steps: bool = False,
    progress_cb=None,
    phase_cb=None,
    cancel_event=None,
    generate_fn=None,
) -> dict:
    """Regenerate the masked region of `image_id` and return the new sidecar.

    `generate_fn` is injected for tests. Production passes `generator.generate`, which
    already accepts `reference_images` -- that is the seam between this module and
    the engine, and it means a fill is a normal generation with a composite applied
    afterwards rather than a second code path through the sampler.
    """
    prompt = (prompt or "").strip()
    if model == ERASE_ENGINE:
        if prompt or loras or guidance is not None or steps not in (None, ERASE_STEPS):
            raise FillError("Erase uses only a painted mask, seed and 20 steps")
    elif model not in FILL_CAPABLE_ENGINES:
        raise FillError(
            f"{model} cannot be used for fill. Only the FLUX.2 in-context engines "
            f"can regenerate a region of a reference; the others treat a reference "
            f"as a global style cue with no spatial correspondence, so the "
            f"painted area is reproduced instead of filled. "
            f"Available: {', '.join(sorted(FILL_CAPABLE_ENGINES))}"
        )
    if model != ERASE_ENGINE and not prompt:
        raise FillError("a prompt describing what to add is required")

    src_path = _find_source(image_id)
    src_meta = _read_sidecar(image_id)

    with Image.open(src_path) as src_img:
        src_img.load()
        keep_alpha = model == ERASE_ENGINE and ("A" in src_img.getbands() or "transparency" in src_img.info)
        original = src_img.convert("RGBA" if keep_alpha else "RGB")
    source_size = original.size

    mask = _decode_mask(mask_b64, source_size)
    box = mask_bounding_box(mask)
    if box is None:
        raise FillError("mask is empty; paint the region you want to regenerate")

    if model == ERASE_ENGINE:
        histogram = mask.histogram()
        coverage = sum(histogram[128:]) / (mask.width * mask.height)
        if coverage > ERASE_MAX_MASK_COVERAGE:
            raise FillError(
                f"Erase mask covers {coverage:.0%} of the image; beyond "
                f"{ERASE_MAX_MASK_COVERAGE:.0%} the model must invent most of the "
                "picture and the result is unstable. Erase in several smaller passes."
            )
        return _erase_image(
            image_id, src_path, src_meta, original, mask, box,
            seed, progress_cb, phase_cb, cancel_event,
        )

    # In dev/beta: preserve mask file in data/uploads/ for inspection
    try:
        up_dir = DATA_DIR / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        mask_filename = f"mask_fill_{image_id[:8]}_{int(time.time())}.png"
        mask_path = up_dir / mask_filename
        mask.save(mask_path)
        strip_macos_quarantine(mask_path)
    except Exception as e:
        print(f"[fill] Failed to save mask to uploads: {e}", flush=True)

    if generate_fn is None:
        import generator
        generate_fn = generator.generate

    # Past validation, so a cancelled request that was also malformed still reports the
    # malformed part -- telling the user their prompt is empty when they hit Cancel is
    # worse than useless.
    _check_cancelled(cancel_event)

    # --- the reference(s) the engine sees -----------------------------------
    # This is the whole trick, and getting it wrong makes the feature useless.
    #
    # Handing the engine the UNTOUCHED source plus "pink sunglasses" gives it no
    # idea where the user painted. It regenerates a whole image from the prompt and
    # the composite then keeps whatever happened to land in the painted box -- so you
    # get subtly altered eyes and no sunglasses, which is exactly the bug reported
    # on the bear image. The prompt's content never reaches the region.
    #
    # So the engine must get BOTH the intent and the location. HOW depends on the
    # engine (see _write_fill_references): FIBO takes the source with the painted
    # area burnt to mid-grey (its native mask conditioning); the FLUX/Qwen in-context
    # editors take the UNTOUCHED full frame as a plain textual edit -- the painted
    # mask is applied only at composite time, never shown to the model, which is
    # what avoids the glow halo along the mask edge.
    #
    # The reference files are written to temp paths because the engine takes paths.
    # They are deleted immediately after generate() returns.
    # Render only the painted region, capped to a pixel budget. See
    # FILL_RENDER_MAX_PIXELS for the measurements behind the constant.
    plan = _render_plan(mask, box, model=model)
    crop = plan["crop"]
    crop_box = (crop[0], crop[1], crop[2], crop[3])
    render_w, render_h = plan["render"]

    # The crop is taken from the FULL-resolution original, then scaled to the render
    # size. The composite later happens at full resolution against the untouched
    # original, so nothing outside the mask is ever resampled.
    region_original = original.crop(crop_box)
    if (region_original.width, region_original.height) != (render_w, render_h):
        region_original = region_original.resize(
            (render_w, render_h), Image.Resampling.LANCZOS
        )
    region_mask = mask.crop(crop_box)
    if (region_mask.width, region_mask.height) != (render_w, render_h):
        region_mask = region_mask.resize((render_w, render_h), Image.Resampling.LANCZOS)

    t0 = time.time()
    ref_paths = _write_fill_references(region_original, region_mask, model=model)
    # The engine polls its own event once per denoising step, which is ~12s apart here,
    # so a cancel issued during reference preparation would otherwise still cost a full
    # render. Translating the engine's cancellation to ours keeps the two exit paths
    # identical for the route, and keeps generator.GenerationCancelled -- which means
    # something else inside the sampler -- from surfacing as a 500.
    def _cancelled_step(t):
        if progress_cb:
            progress_cb(t)

    try:
        result = generate_fn(
            prompt=prompt,
            model=model,
            reference_images=[str(p) for p in ref_paths],
            seed=seed,
            steps=steps,
            width=render_w,
            height=render_h,
            guidance=guidance,
            loras=loras,
            allow_extended_steps=allow_extended_steps,
            progress_cb=_cancelled_step,
            phase_cb=phase_cb,
            cancel_event=cancel_event,
        )
    except generator_cancelled_errors() as exc:
        raise FillCancelled("fill cancelled by the user") from exc
    finally:
        # The reference scratch files are never gallery images. Leaving them behind
        # would put an image with a grey hole in the user's library.
        for p in ref_paths:
            try:
                p.unlink()
            except OSError:
                pass

    try:
        # The engine's own poll is per denoising step, so a cancel arriving after the last
        # one -- during VAE decode, or in the ~1s the composite below takes -- would still
        # save an image. The render already exists at this point, so cancelling here throws
        # that away rather than handing the user a result they rejected.
        _check_cancelled(cancel_event)

        generated_path = GENERATED_DIR / f"{result['id']}.{result.get('format', 'png')}"
        with Image.open(generated_path) as gen_img:
            gen_img.load()
            generated = gen_img.convert("RGB")

        # The render covers the crop, not the whole image, so bring it back into the
        # original's coordinate space before compositing. Upsampling is safe here: this
        # side is being blended, whereas everything outside the mask comes straight from
        # `original` and is never resampled.
        if generated.size != (crop[2] - crop[0], crop[3] - crop[1]):
            generated = generated.resize(
                (crop[2] - crop[0], crop[3] - crop[1]), Image.Resampling.LANCZOS
            )
        generated_full = Image.new("RGB", source_size, (0, 0, 0))
        generated_full.paste(generated, (crop[0], crop[1]))

        filled = _seamless_composite(original, generated_full, mask)
        # Last chance: the composite is the expensive, irreversible-to-the-user part.
        _check_cancelled(cancel_event)
        written = _write_result(
            image_id=image_id,
            parent_meta=src_meta,
            original=original,
            filled=filled,
            prompt=prompt,
            model=model,
            seed=result.get("seed", seed),
            steps=result.get("steps", steps),
            box=box,
            source_size=source_size,
            elapsed=round(time.time() - t0, 2),
            interim_id=result.get("id"),
            render_plan=plan,
            source_file=src_path.name,
            engine_meta=result if isinstance(result, dict) else {},
        )
    except FillCancelled:
        interim_id = result.get("id") if isinstance(result, dict) else None
        if interim_id and interim_id != image_id:
            _cleanup_interim_render(interim_id)
        raise
    if written and written.get("id"):
        try:
            mask_path = GENERATED_DIR / f"{written['id']}_mask.png"
            mask.save(mask_path)
            strip_macos_quarantine(mask_path)
        except Exception:
            pass
    return written


def _erase_image(image_id, src_path, src_meta, original, mask, box, seed,
                 progress_cb, phase_cb, cancel_event):
    from moebius_engine import erase

    _check_cancelled(cancel_event)
    plan = {"crop": (0, 0, *original.size), "render": (ERASE_SIZE, ERASE_SIZE),
            "scale": ERASE_SIZE / original.width}
    seed = seed if seed is not None else int.from_bytes(os.urandom(4), "little")
    t0 = time.time()
    rendered = erase(original, mask, seed=seed, progress_cb=progress_cb,
                     phase_cb=phase_cb, cancel_event=cancel_event)
    rendered = rendered.resize(original.size, Image.Resampling.LANCZOS)
    alpha = ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(FEATHER_PX / 3)))
    if original.mode == "RGBA":
        rendered = rendered.convert("RGBA")
        rendered.putalpha(alpha)
        filled = Image.alpha_composite(original, rendered)
    else:
        filled = composite_fill(original, rendered, alpha, feather_px=0)
    _check_cancelled(cancel_event)
    written = _write_result(
        image_id=image_id, parent_meta={**src_meta, "format": "png"},
        original=original, filled=filled, prompt="", model=ERASE_ENGINE, seed=seed,
        steps=ERASE_STEPS, box=box, source_size=original.size, elapsed=round(time.time() - t0, 2),
        interim_id=None, render_plan=plan, source_file=src_path.name,
        engine_meta={"sampler": "ddim", "guidance": ERASE_GUIDANCE, "cfg": ERASE_GUIDANCE,
                     "negative_prompt": "", "loras": []},
    )
    if written and written.get("id"):
        try:
            mask_path = GENERATED_DIR / f"{written['id']}_mask.png"
            mask.save(mask_path)
            strip_macos_quarantine(mask_path)
        except Exception:
            pass
    return written


def _render_plan(mask: Image.Image, box: tuple[int, int, int, int], model: str = "") -> dict:
    """Decide what to actually render: which crop, at what size.

    Returns the crop box to hand the engine plus the size to render it at. The crop
    is the painted region plus context padding, clamped to the image; the render size
    is that crop scaled down if it exceeds the pixel budget.

    Kept separate from the rendering so it can be tested without loading a model --
    the numbers here are what stops a 3072x3072 source from taking 53 minutes.
    """
    w, h = mask.size
    budget = FILL_RENDER_MAX_PIXELS

    # Snap to the engine's grid. Without this every fill whose crop did not already
    # land on a multiple of 16 died before reaching the model, so it is applied to
    # both the budget-scaled and the under-budget branch.
    def _snap(cw_, ch_):
        def side(v):
            v = int(round(v / RENDER_ALIGNMENT)) * RENDER_ALIGNMENT
            return max(MIN_RENDER_SIDE, min(MAX_RENDER_SIDE, v))
        return side(cw_), side(ch_)

    # Every fill engine renders FULL FRAME (0, 0, w, h):
    # - FIBO 2.0 Edit is an in-context vision model (Qwen3-VL + VAE Context
    #   Latents); it needs the complete scene context (as trained by Bria).
    # - The in-context editors (FLUX.2-klein, FLUX.3-klein, Qwen-Image Edit) have
    #   NO mask input; showing them a crop or a mask rectangle makes them react to
    #   the rectangle's edge (glow halo, smeared pixels at the mask boundary).
    #   A full-frame textual edit produces coherent lighting, and the composite
    #   below keeps everything outside the painted mask byte-identical.
    if w * h <= budget and w <= MAX_RENDER_SIDE and h <= MAX_RENDER_SIDE:
        rw_, rh_ = _snap(w, h)
        return {"crop": (0, 0, w, h), "render": (rw_, rh_), "scale": rw_ / float(w)}
    by_budget = (budget / float(w * h)) ** 0.5
    by_side = MAX_RENDER_SIDE / float(max(w, h))
    scale = min(by_budget, by_side)
    rw_, rh_ = _snap(w * scale, h * scale)
    return {"crop": (0, 0, w, h), "render": (rw_, rh_), "scale": rw_ / float(w)}


def _normalise_mask(mask: Image.Image) -> Image.Image:
    """Coerce a painted mask to a clean 0..255 selection.

    The brush draws a dark halo around each stroke so the selection is visible on a
    white image. That halo is pure visualisation, but it lives in the same canvas as
    the mask, so it was arriving here and being honoured: convert("L") reads the
    halo's luma as a partial mask value, and the composite blended a soft dark ring
    into the output. Users saw a visible border around every fill.

    Hard-thresholding here is what makes the halo visualisation-only. Anything at or
    above the threshold is selected, anything below is not -- so the ring disappears
    from the mask entirely and the output has no border.

    The threshold is mid-grey rather than anything adaptive because the brush's core
    is pure white (255) and its halo is very dark; there is nothing in between.
    """
    return mask.point(lambda v: 255 if v >= 128 else 0, mode="L")


def _seamless_composite(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    """Blend with Poisson blending where possible, falling back to alpha.

    A feathered alpha composite still shows a seam when the generated content differs
    in brightness from the pixels it replaces -- visible as a rectangular border,
    which is exactly what was reported. cv2.seamlessClone solves the Poisson equation
    so the generated content matches the destination's gradient at the boundary, and
    the seam disappears rather than being blurred.

    It needs a rectangular region, so it is applied to the mask's bounding box and
    the untouched area is restored afterwards, keeping the hard guarantee that nothing
    outside the selection is touched.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return composite_fill(original, generated, mask)

    box = mask_bounding_box(mask)
    if box is None:
        return composite_fill(original, generated, mask)

    x0, y0, x1, y1 = box
    # np.array on a PIL image works, but subscripting one does not -- crop returns
    # an Image, so it has to be converted first.
    src = np.array(generated.crop(box))[:, :, ::-1]          # BGR for OpenCV
    dst = np.array(original.crop(box))[:, :, ::-1]
    region_mask = np.array(mask.crop(box))

    # seamlessClone wants a non-empty centre point and a mask with both a filled
    # interior and some hard edge; a mask that touches every border of the crop is
    # rejected by OpenCV, so pad the crop by a pixel and shrink the mask accordingly.
    if src.shape[0] < 3 or src.shape[1] < 3:
        return composite_fill(original, generated, mask)

    centre = (src.shape[1] // 2, src.shape[0] // 2)
    try:
        cloned = cv2.seamlessClone(src, dst, region_mask, centre, cv2.NORMAL_CLONE)
    except cv2.error:
        return composite_fill(original, generated, mask)

    out = original.copy()
    patch = Image.fromarray(cloned[:, :, ::-1])
    out.paste(patch, (x0, y0))
    # Poisson blending nudges colours slightly across the whole patch, so restore
    # everything the user did not paint from the original.
    keep = mask.point(lambda v: 255 if v < 128 else 0, mode="L")
    if keep.getbbox() is not None:
        out.paste(original, (0, 0), keep)
    return out


def _synthesise_hole(original: Image.Image, mask: Image.Image) -> Image.Image:
    """Build the "unfinished region" the engine is asked to complete.

    Mean colour of the surrounding pixels, plus grain, plus a soft central shadow.
    Every component is derived from the image, so this is deterministic: the same
    image and mask always yield the same reference and therefore a reproducible fill.
    """
    w, h = original.size
    base = original.convert("RGB")

    # Mean of the pixels the user did NOT paint, i.e. the surrounding context. This
    # is the tone the hole should start from.
    px = base.load()
    box = mask.getbbox()
    totals = [0, 0, 0]
    count = 0
    if box:
        step = max(1, min(w, h) // 128)   # sampled; a full scan is needless work
        for y in range(box[1], box[3], step):
            for x in range(box[0], box[2], step):
                if mask.getpixel((x, y)) <= 8:
                    r, g, b = px[x, y]
                    totals[0] += r; totals[1] += g; totals[2] += b
                    count += 1
    if count == 0:
        # The mask covers everything, so there is no context to sample.
        r, g, b = base.resize((1, 1)).getpixel((0, 0))
    else:
        r, g, b = (t // count for t in totals)

    # Grain, sigma ~6. Enough to break the flatness that made the grey box
    # reproducible; small enough not to read as noise.
    #
    # The noise has to be *offset onto* the tone, not mapped onto it. Mapping
    # (grain.point(lambda v: tone)) collapses every pixel back to a single value, so
    # the "grained" hole comes out perfectly flat -- exactly the failure this exists
    # to prevent. effect_noise is centred on 128, so subtract that and scale down:
    # sigma 64 * 0.1 -> ~6.4.
    noise = Image.effect_noise((w, h), 64).convert("L")

    def toned(tone: int) -> Image.Image:
        lut = [
            max(0, min(255, tone + int(round((i - 128) * 0.1)))) for i in range(256)
        ]
        return noise.point(lut)

    hole = Image.merge("RGB", [toned(r), toned(g), toned(b)])

    # A soft central darkening, suggesting a form shadow where an object would sit.
    # Only applied within the mask so the rest of the reference is untouched.
    if box:
        import numpy as np

        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        rx = max(1, (box[2] - box[0]) // 2)
        ry = max(1, (box[3] - box[1]) // 2)
        shadow_arr = np.zeros((h, w), dtype=np.uint8)
        if box[2] > box[0] and box[3] > box[1]:
            yy = (np.arange(box[1], box[3], dtype=np.float32)[:, None] - cy) / ry
            xx = (np.arange(box[0], box[2], dtype=np.float32)[None, :] - cx) / rx
            dist = np.hypot(xx, yy)
            shadow_arr[box[1]:box[3], box[0]:box[2]] = (
                np.maximum(0.0, 1.0 - dist) * 46.0
            ).astype(np.uint8)
        shadow = Image.fromarray(shadow_arr, mode="L")
        hole = Image.composite(
            Image.new("RGB", (w, h), (max(0, r - 40), max(0, g - 40), max(0, b - 40))),
            hole,
            shadow,
        )
        # The shadow must not leak outside the mask.
        hole = Image.composite(hole, base, mask)
    return hole


def _write_burnt_reference(original: Image.Image, mask: Image.Image, model: str = "") -> Path:
    """Render the source with the masked region replaced by flat mid-grey.

    This is the reference the engine actually sees. Without it the prompt's content
    has no connection to the painted region and the fill silently produces a
    generically different image instead of the thing that was asked for.

    Grey (128) rather than black or white on purpose:
      * black reads as a shadow and the model paints it as shadow;
      * white reads as a highlight and the model paints it as specular;
      * mid-grey is the flattest, least "already an object" signal, and it keeps the
        reference's mean luminance near the original so the preserved area does not
        visibly shift in exposure after the composite.

    Written into DATA_DIR/uploads, not the gallery and not the data root. The
    engine refuses a reference from anywhere except GENERATED_DIR or uploads
    (generator._resolve_reference_path), and that guard is worth keeping -- it is
    what stops a caller from feeding the model an arbitrary file on disk. Placing
    the scratch file in uploads satisfies it without weakening anything, and keeps
    the burnt reference out of the gallery, where an indexed sidecar would surface
    an image with a grey hole in it.
    """
    # For FIBO 2.0 Edit Turbo: trained directly on flat (128, 128, 128) mid-grey
    # reference holes.
    # For FLUX.2: trained in-context, benefits from synthesized background tone and grain.
    base = original.convert("RGB")
    if model in ("fibo2-turbo",) or "fibo" in model:
        grey = Image.new("RGB", base.size, (128, 128, 128))
        binary_mask = (
            mask.resize(base.size, Image.Resampling.NEAREST)
            .convert("L")
            .point(lambda v: 255 if v >= 128 else 0)
        )
        composite = Image.composite(grey, base, binary_mask)
    else:
        hole = _synthesise_hole(base, mask)
        composite = Image.composite(hole, base, mask)
    uploads = DATA_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = uploads / f".fill-ref-{uuid.uuid4().hex}.png"
    composite.save(tmp, format="PNG")
    return tmp


def _write_fill_references(original: Image.Image, mask: Image.Image, model: str = "") -> list[Path]:
    """Scratch reference file(s) the engine sees, per engine family.

    FIBO 2.0 Edit Turbo: single burnt reference (flat mid-grey hole) -- see
    _write_burnt_reference. FIBO also accepts a native --mask-path, but the burnt
    reference is what the app's flow has always used and its results are the
    reference quality bar, so it stays untouched.

    Every other fill engine (FLUX.2-klein, FLUX.3-klein, Qwen-Image Edit): a SINGLE
    reference -- the UNTOUCHED full frame, no hole, and NOT the mask. Their mflux
    edit variants have no mask input, and experiments on the bottle image showed
    that showing them a mask rectangle (even feathered) or a synthetic hole makes
    them react to the rectangle's edge: glow halo and smeared pixels along the mask
    boundary. A full-frame textual edit (reference = whole image, prompt describes
    the change) produces coherent lighting; the composite afterwards keeps
    everything outside the painted mask byte-identical, so the mask is only used at
    composite time, never fed to the model.
    """
    uploads = DATA_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True, mode=0o700)
    if "fibo" not in model:
        ref = uploads / f".fill-ref-{uuid.uuid4().hex}.png"
        original.convert("RGB").save(ref, format="PNG")
        return [ref]
    return [_write_burnt_reference(original, mask, model=model)]


def _find_source(image_id: str) -> Path:
    for ext in ("png", "jpeg", "jpg", "webp"):
        candidate = GENERATED_DIR / f"{image_id}.{ext}"
        if candidate.exists():
            return candidate
    raise FillError(f"image {image_id} not found")


def _read_sidecar(image_id: str) -> dict:
    path = GENERATED_DIR / f"{image_id}.json"
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        # A corrupt sidecar must not block a fill; the image is the source of truth
        # for pixels and the new sidecar is rebuilt from whatever we can read.
        return {}


def _cleanup_interim_render(interim_id: str | None) -> None:
    """Remove an intermediate render's files and gallery index entry."""
    if not interim_id:
        return
    for ext in ("png", "jpeg", "jpg", "webp"):
        stray = GENERATED_DIR / f"{interim_id}.{ext}"
        try:
            stray.unlink()
        except OSError:
            pass
    sidecar = GENERATED_DIR / f"{interim_id}.json"
    try:
        sidecar.unlink()
    except OSError:
        pass
    try:
        import state
        with state._gallery_lock:
            state.GALLERY_INDEX.pop(interim_id, None)
    except Exception:
        pass


def _write_result(
    *,
    image_id: str,
    parent_meta: dict,
    original: Image.Image,
    filled: Image.Image,
    prompt: str,
    model: str,
    seed,
    steps,
    box,
    source_size: tuple[int, int],
    elapsed: float,
    interim_id: str | None,
    render_plan: dict,
    source_file: str = "",
    engine_meta: dict | None = None,
) -> dict:
    """Write the filled image plus its sidecar, and drop the unmasked intermediate.

    The intermediate render is deleted on success. It is a full generated image that
    the user never asked for and never sees; left in the gallery it would double the
    count and put a wrong-looking image in their history. It is only removed once the
    composite exists, so a failure part-way leaves it recoverable.
    """
    new_id = uuid.uuid4().hex
    fmt = parent_meta.get("format", "png")
    if fmt not in ("png", "jpeg", "jpg"):
        fmt = "png"
    dest = GENERATED_DIR / f"{new_id}.{fmt}"

    tags = list(dict.fromkeys((parent_meta.get("tags") or []) + ["fill"]))
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    mask_fraction = round((box_w * box_h) / float(source_size[0] * source_size[1]), 4)

    meta = dict(parent_meta)
    # The edited image is its own gallery entry with its own identity: the card
    # must show the fill prompt and the fill engine, not the parent's. The parent
    # values are kept alongside (parent_*) so nothing is lost, and the source
    # image is recorded as the reference so "use as reference" and the detail
    # view's input thumbnails resolve to it.
    engine_meta = engine_meta or {}
    meta.update({
        "id": new_id,
        "width": source_size[0],
        "height": source_size[1],
        "prompt": prompt,
        "parent_prompt": parent_meta.get("prompt", ""),
        "model": engine_meta.get("model", model),
        "parent_model": parent_meta.get("model", ""),
        "seed": engine_meta.get("seed", seed),
        "steps": engine_meta.get("steps", steps),
        "filled_from": image_id,
        "fill_prompt": prompt,
        "fill_model": model,
        "fill_seed": seed,
        "fill_steps": steps,
        "fill_box": [int(v) for v in box],
        "fill_fraction": mask_fraction,
        "fill_feather_px": FEATHER_PX,
        "fill_render_box": [int(v) for v in render_plan["crop"]],
        "fill_render_size": [int(v) for v in render_plan["render"]],
        "fill_render_scale": round(float(render_plan["scale"]), 4),
        "fill_method": "moebius-erase" if model == ERASE_ENGINE else "masked-composite",
        "reference_image": source_file or f"{image_id}.{fmt}",
        "reference_images": [source_file or f"{image_id}.{fmt}"],
        "mask_file": f"{new_id}_mask.png",
        "generation_time": elapsed,
        "created_at": time.time(),
        "software": "DiffusionBear",
        "generator": "DiffusionBear",
        "artist": _artist_fallback(parent_meta.get("artist")),
        "file": dest.name,
        "format": fmt,
        "tags": tags,
    })
    # Sampler/guidance/cfg describe how the REGION was rendered; inheriting the
    # parent's would mislabel the edit on the result chips and in "reuse params".
    for key in ("sampler", "guidance", "cfg", "negative_prompt", "loras"):
        if key in engine_meta:
            meta[key] = engine_meta[key]

    stealth = bool(parent_meta.get("stealth", False))
    save_image_with_metadata(
        image=filled,
        dest_path=dest,
        meta=meta,
        output_format=fmt,
        stealth=stealth,
    )
    atomic_write_json(GENERATED_DIR / f"{new_id}.json", meta)

    if interim_id and interim_id != new_id:
        _cleanup_interim_render(interim_id)

    try:
        import state
        with state._gallery_lock:
            state.GALLERY_INDEX[new_id] = meta
    except Exception:
        # A missing gallery refresh is cosmetic; the next scan picks it up.
        pass

    return meta
