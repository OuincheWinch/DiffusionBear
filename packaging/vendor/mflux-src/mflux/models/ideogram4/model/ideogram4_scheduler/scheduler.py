import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True, slots=True)
class Ideogram4LogitNormalSchedule:
    mean: float
    std: float = 1.0
    logsnr_min: float = -15.0
    logsnr_max: float = 18.0

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        values = np.asarray(t, dtype=np.float64)
        scalar = values.ndim == 0
        work = np.atleast_1d(values)
        normal = NormalDist()
        z = np.empty_like(work, dtype=np.float64)
        z[work <= 0.0] = -np.inf
        z[work >= 1.0] = np.inf
        inner = (work > 0.0) & (work < 1.0)
        if np.any(inner):
            ndtri = np.vectorize(normal.inv_cdf, otypes=[np.float64])
            z[inner] = ndtri(work[inner])
        y = self.mean + self.std * z
        shifted = 1.0 - (1.0 / (1.0 + np.exp(-y)))
        t_min = 1.0 / (1.0 + math.exp(0.5 * self.logsnr_max))
        t_max = 1.0 / (1.0 + math.exp(0.5 * self.logsnr_min))
        result = np.clip(shifted, t_min, t_max).astype(np.float32)
        return result[0] if scalar else result


@dataclass(frozen=True, slots=True)
class Ideogram4SamplerPreset:
    num_steps: int
    guidance_schedule: tuple[float, ...]
    mu: float
    std: float = 1.0

    def __post_init__(self) -> None:
        if len(self.guidance_schedule) != self.num_steps:
            raise ValueError(
                f"guidance_schedule has length {len(self.guidance_schedule)}, expected num_steps={self.num_steps}"
            )


class Ideogram4Scheduler:
    PRESETS: dict[str, Ideogram4SamplerPreset] = {
        "V4_QUALITY_48": Ideogram4SamplerPreset(
            num_steps=48,
            guidance_schedule=(3.0,) * 3 + (7.0,) * 45,
            mu=0.0,
            std=1.5,
        ),
        "V4_DEFAULT_20": Ideogram4SamplerPreset(
            num_steps=20,
            guidance_schedule=(3.0,) * 2 + (7.0,) * 18,
            mu=0.0,
            std=1.75,
        ),
        "V4_TURBO_12": Ideogram4SamplerPreset(
            num_steps=12,
            guidance_schedule=(3.0,) + (7.0,) * 11,
            mu=0.5,
            std=1.75,
        ),
    }

    @staticmethod
    def get_preset(name: str | None) -> Ideogram4SamplerPreset:
        key = (name or "V4_DEFAULT_20").strip().upper()
        try:
            return Ideogram4Scheduler.PRESETS[key]
        except KeyError as exc:
            supported = ", ".join(sorted(Ideogram4Scheduler.PRESETS))
            raise ValueError(f"Unknown Ideogram 4 preset {name!r}. Supported: {supported}") from exc

    @staticmethod
    def make_step_intervals(num_steps: int) -> np.ndarray:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        return np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float32)

    @staticmethod
    def make_timesteps(
        *,
        num_steps: int,
        height: int,
        width: int,
        mu: float,
        std: float,
        alpha: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        schedule = Ideogram4Scheduler._get_schedule_for_resolution((height, width), known_mean=mu, std=std, alpha=alpha)
        intervals = Ideogram4Scheduler.make_step_intervals(num_steps)
        t_values = schedule(intervals[1:])
        s_values = schedule(intervals[:-1])
        return t_values, s_values

    @staticmethod
    def ideogram46_logit_mu(height: int, width: int) -> float:
        """Input mu for the Ideogram 4.6 turbo logit-normal preset.

        Comfy's scheduler adds 0.5*ln(W*H/512^2) to the input mu.  The 4.6
        reference implementation targets an effective mean of
        1.25 + 0.25*ln(W*H/512^2), so the input mu is resolution-corrected
        here before that standard resolution shift is applied.
        """
        ratio = (int(width) * int(height)) / float(512 * 512)
        return 1.25 - 0.25 * math.log(ratio)

    @staticmethod
    def make_ideogram46_timesteps(
        *,
        num_steps: int,
        shift: float = 1.0,
        num_train_timesteps: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """FlowMatchEulerDiscreteScheduler values from the Ideogram 4.6 checkpoint.

        The official scheduler config has use_dynamic_shifting=false and shift=1.
        Diffusers starts at sigma=1, ends at sigma=1/num_train_timesteps, applies
        the static shift transform, then appends the terminal sigma zero.  The
        sampling loops consume the arrays from the end backwards, so return them
        in ascending-current-sigma order like make_timesteps().
        """
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        sigmas = np.linspace(1.0, 1.0 / float(num_train_timesteps), num_steps)
        sigmas = float(shift) * sigmas / (1.0 + (float(shift) - 1.0) * sigmas)
        descending = np.concatenate([sigmas, np.zeros(1, dtype=sigmas.dtype)])
        t_values = descending[:-1][::-1].astype(np.float32)
        s_values = descending[1:][::-1].astype(np.float32)
        return t_values, s_values

    @staticmethod
    def make_ideogram46_inverted_timesteps(
        *,
        num_steps: int,
        shift: float = 1.0,
        num_train_timesteps: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ideogram 4.6 uniform spacing expressed in Ideogram 4.x cleanliness order.

        The raw FlowMatch sigmas descend from noise sigma 1 toward clean sigma 0.
        Ideogram 4.x inference integrates in the opposite cleanliness direction,
        from t 0 (noise) toward t 1 (clean).  Inverting with t=1-sigma therefore
        keeps the official uniform step spacing while preserving the positive
        Euler pairing used by the existing Ideogram port.  Arrays are returned in
        the same storage order as make_timesteps(): the sampling loop consumes
        them from the end backwards.
        """
        sigma_t, sigma_s = Ideogram4Scheduler.make_ideogram46_timesteps(
            num_steps=num_steps,
            shift=shift,
            num_train_timesteps=num_train_timesteps,
        )
        # make_ideogram46_timesteps stores sigma in ascending order so that the
        # backward-consuming loop visits 1 -> 0.  Subtracting those ascending
        # sigmas from 1 yields descending cleanliness arrays, which is the
        # storage order expected by the same backward-consuming positive loop.
        t_values = (1.0 - sigma_t).astype(np.float32)
        s_values = (1.0 - sigma_s).astype(np.float32)
        return t_values, s_values

    @staticmethod
    def _get_schedule_for_resolution(
        image_resolution: tuple[int, int],
        known_resolution: tuple[int, int] = (512, 512),
        known_mean: float = 1.0,
        std: float = 1.0,
        alpha: float = 0.5,
    ) -> Ideogram4LogitNormalSchedule:
        num_pixels = image_resolution[0] * image_resolution[1]
        known_pixels = known_resolution[0] * known_resolution[1]
        mean = known_mean + float(alpha) * math.log(num_pixels / known_pixels)
        return Ideogram4LogitNormalSchedule(mean=mean, std=std)
