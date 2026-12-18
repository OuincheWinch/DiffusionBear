import { licenceSummaryFor } from "../data/licences.js";

// Official lab homepages for built-in models whose creators maintain a
// dedicated product/research site. Models without a standalone lab homepage
// fall back to their upstream Hugging Face / Civitai repository.
const OFFICIAL_LAB_LINKS = {
  "flux1-schnell": { label: "Black Forest Labs", url: "https://blackforestlabs.ai/" },
  "flux2-klein-4b": { label: "Black Forest Labs", url: "https://blackforestlabs.ai/" },
  "flux2-klein-9b": { label: "Black Forest Labs", url: "https://blackforestlabs.ai/" },
  "flux3-klein": { label: "Black Forest Labs", url: "https://blackforestlabs.ai/" },
  "ideogram-4.6-dev-fp8": { label: "Ideogram", url: "https://ideogram.ai/" },
  "krea2-turbo": { label: "Krea AI", url: "https://www.krea.ai/" },
  "fibo2-turbo": { label: "Bria AI", url: "https://bria.ai/" },
  "rmbg-3.0": { label: "Bria AI", url: "https://bria.ai/" },
  "qwen-image-2.1": { label: "Qwen", url: "https://qwen.ai/" },
  "qwen-image-2.1-turbo": { label: "Qwen", url: "https://qwen.ai/" },
  "qwen-image-edit": { label: "Qwen", url: "https://qwen.ai/" },
  "rd-flow-64": { label: "Retro Diffusion", url: "https://www.retrodiffusion.ai/" },
  "juggernaut-xl-lightning": { label: "RunDiffusion", url: "https://rundiffusion.com/" },
  "juggernaut-xi": { label: "RunDiffusion", url: "https://rundiffusion.com/" },
  "ming-image-design": { label: "inclusionAI", url: "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design" },
  "ming-image-design-layer": { label: "inclusionAI", url: "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer" },
  "moss-image-sft": { label: "OpenMOSS", url: "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT" },
  "moss-image-base": { label: "OpenMOSS", url: "https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base" },
  "kromoss": { label: "lodestones", url: "https://huggingface.co/lodestones/Kromoss" },
  "z-image-turbo": { label: "Tongyi-MAI", url: "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo" },
  "jeveration": { label: "Jeveration", url: "https://huggingface.co/linlinlinlinsdada/Jeveration" },
  "anima-turbo": { label: "CircleStone Labs", url: "https://huggingface.co/circlestone-labs/Anima" },
  "dreamlite-mobile": { label: "DreamLite", url: "https://huggingface.co/carlofkl/DreamLite-mobile" },
  "realvis-xl-v5": { label: "SG161222", url: "https://huggingface.co/SG161222/RealVisXL_V5.0" },
  "realvis-xl-v5-lightning": { label: "SG161222", url: "https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning" },
  "pony": { label: "Civitai", url: "https://civitai.com/models/257749/pony-diffusion-v6-xl" },
};

function safeHttpUrl(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  return /^https?:\/\//i.test(trimmed) ? trimmed : null;
}

function hostLabel(url) {
  try {
    const host = new URL(url).hostname.replace(/^www\./i, "").toLowerCase();
    if (host === "huggingface.co" || host === "hf.co") return "Hugging Face";
    if (host.includes("civitai")) return "Civitai";
    if (host === "github.com") return "GitHub";
    return host;
  } catch {
    return "Source";
  }
}

function withUtm(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    if (!parsed.searchParams.has("utm_source")) {
      parsed.searchParams.set("utm_source", "DiffusionBear");
    }
    return parsed.toString();
  } catch {
    return rawUrl;
  }
}

/**
 * Resolve the official lab homepage for a model, falling back to its upstream
 * licence URL, Civitai model page, or Hugging Face repository.
 */
export function modelSourceLink(model) {
  if (!model || typeof model !== "object") return null;
  const id = String(model.id || "").trim().toLowerCase();
  if (id && OFFICIAL_LAB_LINKS[id]) {
    const entry = OFFICIAL_LAB_LINKS[id];
    return { label: entry.label, url: withUtm(entry.url) };
  }

  const licUrl = safeHttpUrl(licenceSummaryFor(model)?.url);
  if (licUrl) {
    return { label: hostLabel(licUrl), url: withUtm(licUrl) };
  }

  const civitaiId = model.civitai_model_id;
  if (civitaiId != null && /^\d+$/.test(String(civitaiId).trim())) {
    return {
      label: "Civitai",
      url: withUtm(`https://civitai.com/models/${String(civitaiId).trim()}`),
    };
  }

  const repo = typeof model.repo === "string" ? model.repo.trim() : "";
  if (repo && /^[^/\s]+\/[^/\s]+$/.test(repo)) {
    return {
      label: "Hugging Face",
      url: withUtm(`https://huggingface.co/${repo}`),
    };
  }

  return null;
}

const MODEL_DISPLAY_OVERRIDES = {
  "ideogram-4.6-dev-fp8": "Ideogram 4.6 Dev Q4",
  "ideogram-4-fp8": "Ideogram 4 Q4",
};

/**
 * Format an internal model ID for display in queue, stack, and recovery UIs
 * without leaking legacy quantization suffixes like `-fp8`.
 */
export function formatModelDisplayName(modelId, models = null) {
  if (!modelId) return "";
  if (Array.isArray(models)) {
    const match = models.find((m) => m?.id === modelId);
    if (match?.name) return match.name;
  }
  return MODEL_DISPLAY_OVERRIDES[modelId] || modelId;
}
