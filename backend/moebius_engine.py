import gc
from functools import lru_cache

from moebius_assets import MODEL_ID, UNET_FILE, VAE_FILE, complete


@lru_cache(maxsize=1)
def _load(unet, vae, unet_mtime, vae_mtime):
    from moebius_mlx import Moebius

    return Moebius(unet, vae)


def unload_model() -> None:
    _load.cache_clear()
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def erase(image, mask, *, seed, progress_cb=None, phase_cb=None, cancel_event=None):
    from fill import FillCancelled, FillError
    from generator import GenerationCancelled, generation_slot, resolve_local_model_path

    directory = resolve_local_model_path(MODEL_ID)
    if directory is None or not complete(directory):
        raise FillError("Download Moebius from the Models tab before using Erase")

    from moebius_mlx import MoebiusCancelled

    unet, vae = directory / UNET_FILE, directory / VAE_FILE
    try:
        if phase_cb:
            phase_cb("queued", "Waiting for the generation engine...")
        with generation_slot(cancel_event):
            if phase_cb:
                phase_cb("loading", "Loading Moebius...")
            model = _load(unet, vae, unet.stat().st_mtime_ns, vae.stat().st_mtime_ns)
            return model.erase(
                image, mask, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, cancel_event=cancel_event,
            )
    except (GenerationCancelled, MoebiusCancelled) as exc:
        raise FillCancelled("erase cancelled by the user") from exc
