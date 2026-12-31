import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, API_BASE, imageUrl, loraCompatibility, pickPath, withMediaToken } from "../api";
import {
  apiErrorMessage,
  errorDetailForNextError,
  modelRepairNavigationDetail,
} from "../utils/apiErrorMessage.js";
import { civitaiModelUrl } from "../civitai";
import Dialog from "./Dialog";
import GenerationStack from "./GenerationStack";
import ResultCanvas from "./ResultCanvas";
import FillBrush from "./FillBrush";
import UniversalDownloader from "./UniversalDownloader";
import LoraManagerDrawer from "./LoraManagerDrawer";
import ModelInstaller from "./ModelInstaller";
import ModelSelect from "./ModelSelect";
import FirstRunWelcome from "./FirstRunWelcome";
import RamFitBadge from "./RamFitBadge";
import { useMachineMemoryGb } from "../utils/ramFit";
import PersistentDownloadProgress from "./PersistentDownloadProgress";
import GenerationParams from "./GenerationParams";
import SizeSelector from "./SizeSelector";
import { findLoraEntry, generationLoraPayload, getModelBase, isKreaDistillLora, isMossDistillLora, isQwenDistillLora, isQwenEditModel, recallLoras, rememberLoras, reuseLoras } from "../utils/loraUtils";
import { normalizeRequest, referenceItems, referencePreview, resolveRequestModel } from "../utils/requestUtils";
import { useGenerationJob } from "../hooks/useGenerationJob";
import { useRmbgStatus } from "../hooks/useRmbgStatus";
import { useModelConfig } from "../hooks/useModelConfig";
import { isActiveModelDownload, useModelDownloads } from "../hooks/useModelDownloads";
import { useModelIntegrity } from "../hooks/useModelIntegrity";
import { useLoraPanel } from "../hooks/useLoraPanel";
import { useSettings } from "../hooks/useSettings";
import { useI18n } from "../i18n/I18nContext";
import { formatBytes } from "../utils/formatBytes";
import {
  composeBoxesIntoPrompt,
  composeIdeogramBoxesIntoPrompt,
  isIdeogramJsonPrompt,
  parseBoxesFromPromptText,
  boxColor,
  extractNounId,
  spatialBoxesPayload,
  MAX_SPATIAL_BOXES,
  capSpatialBoxes,
  remapImageTokensAfterRemoval,
} from "../utils/spatialBoxes";
import { autoStepsForModel, explicitStepsPayload } from "../utils/autoSteps";
import { MAX_SAFE_SEED } from "../utils/seedUtils";
import { MAX_ENHANCER_PROMPT_BYTES, utf8ByteLength } from "../utils/promptBudget";

function randomId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `id_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function getNextSeed(currentSeed) {
  if (currentSeed != null && currentSeed !== "" && Number.isSafeInteger(Number(currentSeed))) {
    const current = Number(currentSeed);
    return current >= MAX_SAFE_SEED ? 0 : current + 1;
  }
  return Math.floor(Date.now() % 1000000);
}

function escapeRegExp(string) {
  return string.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isModelRunnable(entry) {
  if (!entry) return true;
  if (entry.installed !== false) return true;
  return Boolean(entry.is_builtin && entry.integrity_status === "legacy_incompatible");
}

function modelNeedsConfirmation(modelInfo) {
  // Labels may still say "experimental" for honesty; only an explicit backend
  // flag may interrupt a launch. Qwen-Image 2.1 is now a supported engine and
  // its label carried the word, which made every launch show a modal.
  return Boolean(
    modelInfo?.experimental
      || modelInfo?.requires_confirmation
      || modelInfo?.confirmation_required,
  );
}

function enhancerEngineFor(modelInfo, model) {
  return modelInfo?.id
    || modelInfo?.enhancer_engine
    || modelInfo?.prompt_enhancer_engine
    || modelInfo?.enhancer_key
    || modelInfo?.ecosystem
    || model
    || "";
}

function kreaDistillUpdater(steps, registry) {
  if (steps > 4) {
    return (prev) => prev.filter((lora) => !isKreaDistillLora(lora));
  }
  const regEntry = (registry || []).find(
    (lora) => lora.base_model === "krea2" && isKreaDistillLora(lora),
  );
  if (!regEntry?.path) return (prev) => prev;
  return (prev) => {
    const has3 = prev.some((lora) => String(lora?.path || "").includes("krea2_turbo_3step"));
    const cleaned = has3
      ? prev.filter((lora) => !String(lora?.path || "").includes("krea2_turbo_4step"))
      : prev;
    if (cleaned.some(isKreaDistillLora)) return cleaned;
    return [...cleaned, {
      path: regEntry.path,
      scale: 1.0,
      name: regEntry.name,
      base_model: regEntry.base_model || "krea2",
      autoDistill: true,
    }];
  };
}

function qwenDistillUpdater(steps, registry) {
  if (steps > 2) {
    // The DMD2 adapter is trained for 2 steps, but do not delete it when the
    // user deliberately tests a longer schedule. Keep their active selection.
    return (prev) => prev;
  }
  const regEntry = (registry || []).find(
    (l) => l.base_model === "qwen" && isQwenDistillLora(l),
  );
  if (!regEntry?.path) return (prev) => prev;
  return (prev) => {
    if (prev.some(isQwenDistillLora)) return prev;
    return [...prev, {
      path: regEntry.path,
      scale: 1.0,
      name: regEntry.name,
      base_model: regEntry.base_model || "qwen",
      autoDistill: true,
    }];
  };
}

// Swatches carry the i18n key rather than the label: the table lives at module
// level, outside the component, so it cannot call useI18n(). `hex` stays literal
// because it is the value being inserted into the prompt.
const HEX_PALETTE = [
  { key: "generate.palette.neonPink", hex: "#FF3366" },
  { key: "generate.palette.cyberCyan", hex: "#00E5FF" },
  { key: "generate.palette.cyberGold", hex: "#FFD700" },
  { key: "generate.palette.electricViolet", hex: "#7928CA" },
  { key: "generate.palette.neonGreen", hex: "#00FF66" },
  { key: "generate.palette.tangerine", hex: "#FF5500" },
  { key: "generate.palette.pureWhite", hex: "#FFFFFF" },
  { key: "generate.palette.matteBlack", hex: "#111111" },
  { key: "generate.palette.royalBlue", hex: "#2E5BFF" },
  { key: "generate.palette.lavender", hex: "#E056FD" },
  { key: "generate.palette.crimson", hex: "#FF0033" },
  { key: "generate.palette.emerald", hex: "#00B894" },
];

const SPATIAL_BOX_PRESETS = [
  { key: "center", label: "Center", coords: "[250, 250, 750, 750]" },
  { key: "left", label: "Left", coords: "[100, 50, 900, 500]" },
  { key: "right", label: "Right", coords: "[100, 500, 900, 950]" },
  { key: "top", label: "Top", coords: "[50, 100, 500, 900]" },
  { key: "bottom", label: "Bottom", coords: "[500, 100, 950, 900]" },
];

function parseBoundingBoxes(text) {
  if (!text || typeof text !== "string") return [];
  const regex = /\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]/g;
  const boxes = [];
  let match;
  while ((match = regex.exec(text)) !== null) {
    const ymin = parseInt(match[1], 10);
    const xmin = parseInt(match[2], 10);
    const ymax = parseInt(match[3], 10);
    const xmax = parseInt(match[4], 10);
    if (
      ymin >= 0 && ymin <= 1000 &&
      xmin >= 0 && xmin <= 1000 &&
      ymax >= 0 && ymax <= 1000 &&
      xmax >= 0 && xmax <= 1000 &&
      ymin <= ymax && xmin <= xmax
    ) {
      boxes.push([ymin, xmin, ymax, xmax]);
    }
  }
  return boxes.slice(0, 10);
}

export default function GenerateForm({ onGenerated, initialParams, onModelChange, onImageSaved, onImageDeleted, pendingReference, onPendingReferenceConsumed, onReferenceLimit, activeTab, onGenerationStatusChange }) {
  const { t } = useI18n();
  const [isPaintingMask, setIsPaintingMask] = useState(false);
  const [paintedMaskData, setPaintedMaskData] = useState(null);
  const {
    jobId,
    status,
    jobPhase,
    jobPhaseDetail,
    progress,
    error,
    errorDetail,
    setError: setJobError,
    setErrorDetail,
    generatingPrompt,
    runningModelId,
    currentResult,
    setCurrentResult,
    batchResults,
    setBatchResults,
    cancelledBatchSummary,
    submittedParams,
    setSubmittedParams,
    showSwitchDialog,
    setShowSwitchDialog,
    activateJob,
    cancelJob,
  } = useGenerationJob({
    onGenerated,
    onImageSaved,
    onMaskedGenerationComplete: (mask) => {
      if (paintedMaskData !== mask) return;
      setIsPaintingMask(false);
      setPaintedMaskData(null);
    },
  });

  function setError(nextError, detail = null) {
    setJobError(nextError);
    setErrorDetail((current) => errorDetailForNextError(nextError, detail, current));
  }

  // A cancel that fails means the job is still running. The dialog closes either way,
  // so without this the user was told their generation had stopped when it had not.
  const [switchError, setSwitchError] = useState("");
  const [generationPostInFlight, setGenerationPostInFlight] = useState(false);
  const [seedValidationError, setSeedValidationError] = useState("");
  const generationPostInFlightRef = useRef(false);
  const errorBannerRef = useRef(null);
  const [repairFeedback, setRepairFeedback] = useState("");
  const downloads = useModelDownloads();

  const {
    models,
    model,
    setModel,
    modelInfo,
    loading: modelsLoading,
    error: modelsError,
    refreshModels,
  } = useModelConfig({ onModelChange });
  const modelsNeedApiKey = modelsError?.status === 401;

  useEffect(() => {
    if (modelInfo && !modelInfo.supports_painted_mask) {
      setIsPaintingMask(false);
      setPaintedMaskData(null);
    }
  }, [modelInfo]);

  const { integrity, repairing, refresh: refreshIntegrity, verifyOne, repairModel } = useModelIntegrity({
    onVerificationComplete: refreshModels,
  });

  const integrityStatus = modelInfo?.is_builtin ? modelInfo?.integrity_status : null;
  const hasIntegrityIssue = Boolean(
    modelInfo?.is_builtin && integrityStatus && integrityStatus !== "ok"
  );
  const canGenerate = isModelRunnable(modelInfo);
  const ramGb = useMachineMemoryGb();
  const showWelcome = !modelsLoading && !modelsError
    && !models.some((m) => !m.is_utility && isModelRunnable(m));

  const { settings: appSettings, refresh: refreshAppSettings } = useSettings();

  // Short tag for the Enhance button ("1.5B" / "0.5B"): product designations,
  // not translated prose -- same class as model labels from the backend.
  // Unknown or missing values mean qwen15, matching the backend default.
  const enhancerModelTag = appSettings?.enhancer_model === "qwen05" ? "0.5B" : "1.5B";

  // Single source of truth for the app header title: keep it in sync with the
  // model that is actually selected (covers model changes from "Reuse params"
  // in the Browser tab, which updates `model` without going through switchModel).
  useEffect(() => {
    if (modelInfo?.label) onModelChange?.(modelInfo.label, canGenerate);
  }, [modelInfo?.label, canGenerate, onModelChange]);

  // Broadcast generation status to App header for persistent cross-tab indicator
  useEffect(() => {
    const isGenerating = status === "generating" || status === "queued";
    const runningModel = runningModelId ? models.find((m) => m.id === runningModelId) : null;
    const runningModelLabel = runningModel?.label || runningModelId || modelInfo?.label;
    const runningModelRunnable = runningModel ? isModelRunnable(runningModel) : canGenerate;

    onGenerationStatusChange?.({
      isGenerating,
      status,
      phase: jobPhase,
      progress,
      runningModelId,
      runningModelLabel,
      runningModelRunnable,
    });
  }, [status, jobPhase, progress, runningModelId, models, modelInfo, canGenerate, onGenerationStatusChange]);

  // Settings (including the enhancer backend choice) can change in the
  // Parameters tab while this form stays mounted. Refresh on return so the
  // Enhance button tag never shows a stale model.
  useEffect(() => {
    if (activeTab === "generate") {
      refreshAppSettings?.();
      refreshIntegrity?.();
    }
  }, [activeTab, refreshAppSettings, refreshIntegrity]);
  // A pending reference arriving from the browser card is appended through the
  // same addRefImage every other entry point uses, so model support, duplicate
  // filtering and the over-limit dialog behave identically everywhere.
  // addRefImage is a per-render closure; route the call through a ref so the
  // effect always invokes the latest version without listing it as a dep
  // (which would refire on every render).
  const addRefImageRef = useRef(addRefImage);
  addRefImageRef.current = addRefImage;
  useEffect(() => {
    if (pendingReference == null) return;
    const added = addRefImageRef.current({
      id: randomId(),
      path: pendingReference.path,
      preview: pendingReference.preview,
      name: String(pendingReference.path || "").split("/").pop(),
    });
    // Consume the pending reference only when it was actually taken (added,
    // or the over-limit dialog opened). If the current model does not support
    // references (e.g. Anima Turbo), keep it pending: switching to a
    // ref-capable model refires this effect through the model-support dep and
    // the image is added then, instead of being silently dropped.
    if (added) onPendingReferenceConsumed?.();
    // The dep must be derived from the modelInfo prop: supportsRef is a const
    // defined further down and reading it here would throw a TDZ ReferenceError.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingReference, Boolean(modelInfo?.supports_ref || modelInfo?.supports_multi_reference)]);

  // Names of selected LoRAs the current model cannot accept, with the reason.
  const [loraCheck, setLoraCheck] = useState(null);

  const {
    loras,
    setLoras,
    loraRegistry,
    setLoraRegistry,
    refreshLoraRegistry,
    newLora,
    setNewLora,
    savingLora,
    uploadProgress,
    activeTriggerWords,
    uploadLoraFile,
    saveNewLora,
  } = useLoraPanel({
    onError: setError,
    onRecovered: (message) => setError((previous) => (previous === message ? null : previous)),
  });

  useEffect(() => {
    if (!error) return;
    errorBannerRef.current?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  }, [error]);

  const lastRefreshedJobRef = useRef(null);
  useEffect(() => {
    if (!jobId || status !== "done" || lastRefreshedJobRef.current === jobId) return;
    lastRefreshedJobRef.current = jobId;
    refreshLoraRegistry();
  }, [jobId, status, refreshLoraRegistry]);

  // A Krea 2 state can carry the legacy 4-step distill adapter next to the
  // current 3-step recipe. Never show or send both.
  const effectiveLoras = useMemo(() => {
    const pathOf = (lora) => String(lora?.path || "");
    if (!loras.some((lora) => pathOf(lora).includes("krea2_turbo_3step"))) return loras;
    return loras.filter((lora) => !pathOf(lora).includes("krea2_turbo_4step"));
  }, [loras]);

  const setLorasSafe = useCallback((update) => {
    setLoras((previous) => {
      const next = typeof update === "function" ? update(previous) : update;
      if (!Array.isArray(next)) return next;
      const has3 = next.some((lora) => String(lora?.path || "").includes("krea2_turbo_3step"));
      return has3
        ? next.filter((lora) => !String(lora?.path || "").includes("krea2_turbo_4step"))
        : next;
    });
  }, [setLoras]);

  const handleBrowseLora = async () => {
    try {
      const res = await pickPath({
        kind: "file",
        title: t("generate.lora.pathPlaceholder"),
        extensions: ["safetensors", "bin"],
      });
      if (!res.cancelled && res.path) {
        const filename = res.path.split("/").pop() || "";
        const guessedName = filename.replace(/\.(safetensors|bin)$/i, "");
        setNewLora((prev) => ({
          ...prev,
          path: res.path,
          name: prev.name || guessedName,
        }));
      }
    } catch (e) {
      console.error(e);
    }
  };

  const [prompt, setPrompt] = useState("");
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [steps, setStepsValue] = useState(4);
  const [stepsIsAuto, setStepsIsAuto] = useState(true);
  const setSteps = useCallback((value) => {
    setStepsValue(value);
  }, []);
  const setAutoSteps = useCallback((value) => {
    setStepsValue(value);
    setStepsIsAuto(true);
  }, []);
  const setUserSteps = useCallback((value) => {
    setStepsValue(value);
    setStepsIsAuto(false);
  }, []);
  const [allowExtendedSteps, setAllowExtendedSteps] = useState(false);
  const [guidance, setGuidance] = useState(1.0);
  const [seed, setSeed] = useState("");
  const [batch, setBatch] = useState(1);
  useEffect(() => {
    if (seedValidationError) setSeedValidationError("");
  }, [seed]);
  const [negativePrompt, setNegativePrompt] = useState("");
  const [sampler, setSampler] = useState("euler_trailing");
  const [mossDistill, setMossDistill] = useState("auto");
  const [cacheInterval, setCacheInterval] = useState(1);
  const [clipSkip, setClipSkip] = useState(2);
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    // The acknowledgement is bound to one model and one request shape.
    setAllowExtendedSteps(false);
  }, [model]);

  const promptRef = useRef(null);
  const [refImages, setRefImages] = useState([]); // [{id, path, preview, name}]
  const [refStrength, setRefStrength] = useState(0.6);
  // ControlNet-Union control image (qwen-image-2.1-turbo): replaces the reference image.
  const [controlImage, setControlImage] = useState(null); // {id, path, preview, name}
  const [controlnetStrength, setControlnetStrength] = useState(1.0);
  const [showColorPicker, setShowColorPicker] = useState(false);
  const [showPromptTools, setShowPromptTools] = useState(false);
  const promptToolsRef = useRef(null);
  const promptToolsTriggerRef = useRef(null);
  const [customHex, setCustomHex] = useState("#FF3366");
  const [outputFormat, setOutputFormat] = useState("png");
  const [transparentPng, setTransparentPng] = useState(false);
  const [mossfetVae, setMossfetVae] = useState(false);
  const [unlockReferenceCap, setUnlockReferenceCap] = useState(false);
  const [stealthMode, setStealthMode] = useState(false);
  const [allowDownloads, setAllowDownloads] = useState(false);
  // Consent given from the "download required" banner: the retry is submitted
  // before the allowDownloads state update has rendered.
  const downloadConsentRef = useRef(false);
  const [fastVae, setFastVae] = useState(true);
  const [magicPrompt, setMagicPrompt] = useState(false);
  // Magic Prompt auto-activation: attaching a first reference image turns it on
  // (structured captions are what keep chained edits consistent), unless the
  // user toggled the checkbox themselves or a hydrated generation set it.
  const magicPromptTouchedRef = useRef(false);
  const handleMagicPromptToggle = useCallback((next) => {
    magicPromptTouchedRef.current = true;
    setMagicPrompt(Boolean(next));
  }, []);
  const [maxPixels, setMaxPixels] = useState(null);
  const [numLayers, setNumLayers] = useState("");
  const [enhancing, setEnhancing] = useState(false);
  const [enhanceJson, setEnhanceJson] = useState(false);
  const mingAutoJsonRef = useRef(false);

  useEffect(() => {
    if (modelInfo?.engine === "ming" && modelInfo?.task !== "layer-decompose") {
      setEnhanceJson((previous) => {
        if (!previous) mingAutoJsonRef.current = true;
        return true;
      });
    } else if (mingAutoJsonRef.current) {
      mingAutoJsonRef.current = false;
      setEnhanceJson(false);
    }
  }, [modelInfo?.engine, modelInfo?.task]);

  const toggleEnhanceJson = () => {
    mingAutoJsonRef.current = false;
    setEnhanceJson((previous) => !previous);
  };

  useEffect(() => {
    if (!modelInfo?.supports_magic_prompt) return;
    if (magicPromptTouchedRef.current) return;
    if (refImages.length > 0 && !magicPrompt) setMagicPrompt(true);
  }, [refImages.length, modelInfo?.supports_magic_prompt, magicPrompt]);

  // LiteCa is an engine-level toggle (/api/engine/status), not a per-generation
  // setting: mirror App.jsx so the Ideogram low-steps warning follows live edits.
  const [litecaEnabled, setLitecaEnabled] = useState(false);
  useEffect(() => {
    let alive = true;
    const apply = (value) => setLitecaEnabled(Boolean(value?.metal?.liteca_enabled));
    api("/api/engine/status").then((value) => { if (alive && value) apply(value); }).catch(() => {});
    const onTuningChanged = (event) => {
      if (event?.detail) apply(event.detail);
    };
    window.addEventListener("diffusionbear:engine-tuning-changed", onTuningChanged);
    return () => {
      alive = false;
      window.removeEventListener("diffusionbear:engine-tuning-changed", onTuningChanged);
    };
  }, []);
  const [enhanceFeedback, setEnhanceFeedback] = useState(null);
  const [preEnhancePrompt, setPreEnhancePrompt] = useState(null);
  const [enhanceSuggestion, setEnhanceSuggestion] = useState(null);
  const [showEnhanceWarning, setShowEnhanceWarning] = useState(false);
  /* Item waiting on the over-limit dialog: Yes replaces the last reference,
     No drops this item. Null means no dialog. */
  const [refLimitItem, setRefLimitItem] = useState(null);
  const enhanceAbortRef = useRef(null);
  const enhanceRequestRef = useRef(0);
  const hydrationKeyRef = useRef(null);
  const pendingRequestRef = useRef(null);
  const loraMemoryRef = useRef({});
  const initialModelDefaultsAppliedRef = useRef(false);
  const [spatialBoxes, setSpatialBoxesState] = useState([]);
  const setSpatialBoxes = useCallback((nextBoxes) => {
    setSpatialBoxesState((previous) => capSpatialBoxes(
      typeof nextBoxes === "function" ? nextBoxes(previous) : nextBoxes
    ));
  }, []);
  const [fillTarget, setFillTarget] = useState(null);
  const [activeBoxId, setActiveBoxId] = useState(null);

  const isMossLayoutModel = () =>
    Boolean(modelInfo && getModelBase(modelInfo, model) === "moss");
  const isIdeogramLayoutModel = () =>
    Boolean(modelInfo && getModelBase(modelInfo, model) === "ideogram");

  const handleCommitSpatialBoxes = useCallback((nextBoxes) => {
    const boxes = capSpatialBoxes(nextBoxes);
    setSpatialBoxes(boxes);
    // MOSS composes its layout on the backend from spatial_boxes.
    // Ideogram 4.6 keeps plain-text prompts clean while drawing boxes (backend
    // compiles the full Ideogram 4.6 JSON at generation time, even without Magic
    // Prompt), and updates the JSON live if the user already clicked Compose or
    // pasted an Ideogram JSON prompt.
    if (modelInfo?.supports_bounding_box && getModelBase(modelInfo, model) !== "moss") {
      if (getModelBase(modelInfo, model) === "ideogram") {
        setPrompt((prevPrompt) =>
          isIdeogramJsonPrompt(prevPrompt)
            ? composeIdeogramBoxesIntoPrompt(prevPrompt, boxes, { width, height })
            : prevPrompt
        );
      } else {
        setPrompt((prevPrompt) => composeBoxesIntoPrompt(prevPrompt, boxes, refImages.length > 0));
      }
    }
  }, [model, modelInfo?.supports_bounding_box, refImages.length, width, height]);

  const handleClearSpatialBoxes = useCallback(() => {
    setSpatialBoxes([]);
    setActiveBoxId(null);
    if (modelInfo?.supports_bounding_box && getModelBase(modelInfo, model) !== "moss") {
      if (getModelBase(modelInfo, model) === "ideogram") {
        setPrompt((prevPrompt) =>
          isIdeogramJsonPrompt(prevPrompt)
            ? composeIdeogramBoxesIntoPrompt(prevPrompt, [], { width, height })
            : prevPrompt
        );
      } else {
        setPrompt((prevPrompt) => composeBoxesIntoPrompt(prevPrompt, [], refImages.length > 0));
      }
    }
  }, [model, modelInfo?.supports_bounding_box, refImages.length, width, height]);

  function handleAddSpatialBox(bbox) {
    if (spatialBoxes.length >= MAX_SPATIAL_BOXES) return;
    const newIdx = spatialBoxes.length + 1;
    const newUid = `box_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const newId = `object_${newIdx}`;
    const newBox = {
      uid: newUid,
      id: newId,
      bbox: bbox || [250, 250, 750, 750],
      desc: "",
      kind: "object",
      action: refImages.length > 0 ? "add" : "object",
      lang: "En",
    };
    const nextBoxes = [...spatialBoxes, newBox];
    setSpatialBoxes(nextBoxes);
    setActiveBoxId(newUid);
    if (modelInfo?.supports_bounding_box && getModelBase(modelInfo, model) !== "moss") {
      if (isIdeogramLayoutModel()) {
        setPrompt((prevPrompt) =>
          isIdeogramJsonPrompt(prevPrompt)
            ? composeIdeogramBoxesIntoPrompt(prevPrompt, nextBoxes, { width, height })
            : prevPrompt
        );
      } else {
        setPrompt((prevPrompt) => composeBoxesIntoPrompt(prevPrompt, nextBoxes, refImages.length > 0));
      }
    }
  }

  function handleComposeBoxesIntoPrompt() {
    if (!spatialBoxes.length) return;
    if (isIdeogramLayoutModel()) {
      setPrompt((prevPrompt) => composeIdeogramBoxesIntoPrompt(prevPrompt, spatialBoxes, { width, height }));
    } else {
      setPrompt((prevPrompt) => composeBoxesIntoPrompt(prevPrompt, spatialBoxes, refImages.length > 0));
    }
  }

  const handlePromptChange = useCallback((e) => {
    const nextVal = e.target.value;
    setPrompt(nextVal);
    if (!modelInfo?.supports_bounding_box) return;
    // MOSS: boxes live only in state (backend builds the layout JSON), so a
    // prose edit must never parse tokens back out of the text nor wipe the
    // drawn boxes. This is what made "moving a box wipes the text" and the
    // reuse-then-click path drop every box.
    if (isMossLayoutModel()) return;

    if (!nextVal.trim()) {
      if (spatialBoxes.length > 0) {
        setSpatialBoxes([]);
        setActiveBoxId(null);
      }
      return;
    }

    const parsed = parseBoxesFromPromptText(nextVal, { width, height });
    if (parsed && parsed.length > 0) {
      const isDifferent =
        parsed.length !== spatialBoxes.length ||
        parsed.some((pb, idx) => {
          const sb = spatialBoxes[idx];
          if (!sb) return true;
          return (
            pb.id !== sb.id ||
            pb.desc !== sb.desc ||
            pb.kind !== sb.kind ||
            pb.action !== sb.action ||
            pb.bbox[0] !== sb.bbox[0] ||
            pb.bbox[1] !== sb.bbox[1] ||
            pb.bbox[2] !== sb.bbox[2] ||
            pb.bbox[3] !== sb.bbox[3]
          );
        });

      if (isDifferent) {
        const merged = parsed.map((pb, idx) => {
          const match = spatialBoxes.find((b) => b.id === pb.id) || spatialBoxes[idx];
          return {
            ...pb,
            uid: match?.uid || pb.uid,
          };
        });
        setSpatialBoxes(merged);
        if (!merged.some((b) => b.uid === activeBoxId || b.id === activeBoxId)) {
          setActiveBoxId(merged[0]?.uid || merged[0]?.id || null);
        }
      }
    } else if (spatialBoxes.length > 0 && !nextVal.includes("[") && prompt.includes("[")) {
      setSpatialBoxes([]);
      setActiveBoxId(null);
    }
  }, [model, modelInfo?.supports_bounding_box, prompt, spatialBoxes, activeBoxId, width, height]);

  useEffect(() => () => {
    enhanceAbortRef.current?.abort();
    enhanceRequestRef.current += 1;
  }, []);

  useEffect(() => {
    if (!showPromptTools) return;
    const onPointerDown = (event) => {
      if (!promptToolsRef.current?.contains(event.target)) {
        setShowPromptTools(false);
      }
    };
    const onKeyDown = (event) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      setShowPromptTools(false);
      promptToolsTriggerRef.current?.focus();
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showPromptTools]);



  const hydrateRequest = useCallback((request) => {
    const previousBase = getModelBase(modelInfo, model);
    if (previousBase) {
      loraMemoryRef.current = rememberLoras(loraMemoryRef.current, previousBase, loras);
    }
    const source = normalizeRequest(request);
    const requestedModel = source.model;
    const matched = resolveRequestModel(source, models);
    const target = matched || (!requestedModel ? models.find((item) => item.id === model) : null);
    const targetInfo = target || modelInfo;
    const supportsReference = Boolean(targetInfo?.supports_ref || targetInfo?.supports_multi_reference);
    const cappedMaxReferences = Math.max(1, Number(targetInfo?.max_reference_images) || 1);
    const rawMaxReferences = Math.max(cappedMaxReferences, Number(targetInfo?.raw_max_reference_images) || cappedMaxReferences);
    const hydratedRefs = supportsReference ? referenceItems(source) : [];
    const shouldUnlockRefs = rawMaxReferences > cappedMaxReferences && (Boolean(source.unlock_reference_cap) || hydratedRefs.length > cappedMaxReferences);
    const targetMaxReferences = shouldUnlockRefs ? rawMaxReferences : cappedMaxReferences;
    const nextSampler = source.sampler && targetInfo?.samplers?.includes(source.sampler)
      ? source.sampler
      : targetInfo?.default_sampler || targetInfo?.samplers?.[0] || "";

    // A MOSS sidecar prompt is the final layout JSON the engine consumed,
    // not prose. Reusing those params must put the caption back in the
    // textarea, not the JSON blob: the boxes ride in spatial_boxes and the
    // backend rebuilds the layout from this caption plus those boxes.
    // Otherwise the whole old layout enters compose as the new caption (the
    // "reuse then click then generate ignores the boxes" report).
    const hydratedBase = getModelBase(targetInfo, matched?.id || requestedModel || model);
    if (hydratedBase === "moss" && source.prompt && source.prompt.trim().startsWith("{")) {
      let caption = null;
      try {
        caption = JSON.parse(source.prompt.trim())?.summary?.caption ?? null;
      } catch {
        /* partial JSON while typing: keep the raw text */
      }
      setPrompt(caption || source.prompt);
    } else {
      setPrompt(source.prompt);
    }
    setWidth(Number(source.width) || 1024);
    setHeight(Number(source.height) || 1024);
    if (request?.steps == null) setAutoSteps(autoStepsForModel(targetInfo, hydratedRefs));
    else setUserSteps(Number(source.steps) || targetInfo?.default_steps || 4);
    setGuidance(source.guidance == null ? targetInfo?.default_guidance ?? 1 : Number(source.guidance));
    setSeed(source.seed ?? "");
    setBatch(Math.max(1, Number(source.batch) || 1));
    setNegativePrompt(source.negative_prompt || "");
    setSampler(nextSampler);
    const validMossModes = ["auto", "stock", "dmd4", "dmd8"];
    setMossDistill(validMossModes.includes(source.moss_distill) ? source.moss_distill : "auto");
    setCacheInterval(Math.max(1, Number(source.cache_interval) || 1));
    setClipSkip(Math.max(1, Math.min(12, Number(source.clip_skip ?? source.clipSkip ?? targetInfo?.default_clip_skip ?? 2))));
    setLorasSafe((currentLoras) => reuseLoras(source.loras, currentLoras));
    setOutputFormat(source.output_format || "png");
    setTransparentPng(Boolean(targetInfo?.supports_transparent && source.transparent));
    setNumLayers(
      source.num_layers != null
        ? String(source.num_layers)
        : (source.requested_num_layers != null ? String(source.requested_num_layers) : ""),
    );
    setMossfetVae(Boolean(targetInfo?.supports_mossfet_vae && source.mossfet_vae));
    setUnlockReferenceCap(Boolean(shouldUnlockRefs));
    setStealthMode(Boolean(source.stealth));
    setFastVae(targetInfo?.supports_fast_vae
      ? (source.fast_vae == null ? Boolean(targetInfo?.default_fast_vae ?? true) : Boolean(source.fast_vae))
      : false);
    magicPromptTouchedRef.current = true;
    setMagicPrompt(Boolean(targetInfo?.supports_magic_prompt && source.magic_prompt));
    setMaxPixels(
      source.max_pixels != null && (!targetInfo?.max_pixels || source.max_pixels <= targetInfo.max_pixels)
        ? Number(source.max_pixels)
        : targetInfo?.max_pixels || null,
    );
    setRefStrength(source.reference_strength == null ? 0.6 : Number(source.reference_strength));
    setRefImages(supportsReference ? referenceItems(source).slice(0, targetMaxReferences) : []);
    if (Boolean(targetInfo?.supports_controlnet) && source.controlnet_image) {
      setControlImage({
        id: randomId(),
        path: source.controlnet_image,
        preview: referencePreview(source.controlnet_image),
        name: String(source.controlnet_image).split("/").pop(),
      });
      setControlnetStrength(source.controlnet_strength == null ? 1.0 : Number(source.controlnet_strength));
    } else {
      setControlImage(null);
    }
    if (target) setModel(target.id);
    if (source.id) setCurrentResult(source);
    if (Array.isArray(source.spatial_boxes)) {
      const sanitized = source.spatial_boxes.map((b, idx) => ({
        ...b,
        id: b.id
          || extractNounId(b.desc, b.kind === "text" ? "text" : "object", idx + 1, b.lang || "En")
          || `object_${idx + 1}`,
        uid: b.uid || `box_${Date.now()}_${idx}_${Math.random().toString(36).slice(2, 6)}`,
      }));
      setSpatialBoxes(sanitized);
      if (sanitized.length > 0) setActiveBoxId(sanitized[0].uid || sanitized[0].id);
    } else if (Array.isArray(source.bounding_boxes)) {
      const restored = source.bounding_boxes.map((b, idx) => ({
        uid: `box_${Date.now()}_${idx}_${Math.random().toString(36).slice(2, 6)}`,
        id: `object_${idx + 1}`,
        bbox: b,
        desc: "",
        kind: "object",
        action: "object",
        lang: "En",
      }));
      setSpatialBoxes(restored);
      if (restored.length > 0) setActiveBoxId(restored[0].uid || restored[0].id);
    } else {
      // No stored boxes: recover them from the prompt itself so "Reuse params"
      // redraws the studio canvas for older generations whose sidecar predates
      // spatial_boxes (BFL JSON, MOSS layout JSON, or legacy bracket pairs).
      const parsedBoxes = targetInfo?.supports_bounding_box
        ? parseBoxesFromPromptText(source.prompt || "", { width: source.width, height: source.height })
        : null;
      if (parsedBoxes && parsedBoxes.length > 0) {
        const parsed = parsedBoxes.map((b) => ({
          ...b,
          uid: b.uid || `box_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        }));
        setSpatialBoxes(parsed);
        setActiveBoxId(parsed[0].uid || parsed[0].id);
      } else {
        setSpatialBoxes([]);
        setActiveBoxId(null);
      }
    }
    if (requestedModel && !matched) {
      setError(t("generate.error.modelNotInRegistry", { model: requestedModel }));
    }
    return matched;
  }, [loras, model, modelInfo, models, setError, setModel, setAutoSteps, setUserSteps, t]);

  useEffect(() => {
    if (!initialParams || !models.length) return;
    const key = initialParams.key ?? initialParams.id ?? initialParams;
    if (hydrationKeyRef.current === key) return;
    hydrationKeyRef.current = key;
    hydrateRequest(initialParams);
  }, [hydrateRequest, initialParams, models.length]);

  useEffect(() => {
    if (!models.length || !pendingRequestRef.current) return;
    const request = pendingRequestRef.current;
    pendingRequestRef.current = null;
    hydrateRequest(request);
  }, [hydrateRequest, models.length]);

  // Apply saved global defaults to a freshly-mounted (empty) form once.
  const defaultsApplied = useRef(false);
  useEffect(() => {
    if (defaultsApplied.current || initialParams) return;
    if (!appSettings) return;
    defaultsApplied.current = true;
    setOutputFormat(appSettings.default_output_format || "png");
    setStealthMode(Boolean(appSettings.default_stealth));
    setFastVae(appSettings.default_fast_vae != null ? Boolean(appSettings.default_fast_vae) : true);
    if (appSettings.default_sampler) setSampler(appSettings.default_sampler);
  }, [appSettings, initialParams]);

  useEffect(() => {
    if (initialModelDefaultsAppliedRef.current || initialParams || !modelInfo?.id || pendingRequestRef.current) return;
    initialModelDefaultsAppliedRef.current = true;
    const preset = modelInfo.presets?.[0];
    if (modelInfo.has_custom_steps) setUserSteps(Number(modelInfo.default_steps));
    else setAutoSteps(autoStepsForModel(modelInfo, refImages));
    setGuidance(Number(modelInfo.default_guidance ?? 1));
    setCacheInterval(Number(modelInfo.default_cache_interval ?? 1));
    setClipSkip(Number(modelInfo.default_clip_skip ?? 2));
    setFastVae(modelInfo.supports_fast_vae ? Boolean(modelInfo.default_fast_vae ?? true) : false);
    const presetSampler = preset?.sampler;
    setSampler(
      modelInfo.samplers?.length
        ? presetSampler && modelInfo.samplers.includes(presetSampler)
          ? presetSampler
          : modelInfo.default_sampler && modelInfo.samplers.includes(modelInfo.default_sampler)
            ? modelInfo.default_sampler
            : modelInfo.samplers[0]
        : "",
    );
    if (modelInfo.supports_loras && Array.isArray(modelInfo.default_loras) && modelInfo.default_loras.length) {
      setLorasSafe(modelInfo.default_loras);
    }
    let nextWidth = Number(modelInfo.default_width) || Number(preset?.width) || width;
    let nextHeight = Number(modelInfo.default_height) || Number(preset?.height) || height;
    if (modelInfo.max_pixels && nextWidth * nextHeight > modelInfo.max_pixels) {
      const scale = Math.sqrt(modelInfo.max_pixels / (nextWidth * nextHeight));
      nextWidth = Math.max(256, Math.round((nextWidth * scale) / 16) * 16);
      nextHeight = Math.max(256, Math.round((nextHeight * scale) / 16) * 16);
    }
    setWidth(nextWidth);
    setHeight(nextHeight);
    setMaxPixels(modelInfo.max_pixels ?? null);
  }, [height, initialParams, modelInfo, refImages, setAutoSteps, setUserSteps, width]);

  useEffect(() => {
    if (!stepsIsAuto || !modelInfo?.conditional_default_steps) return;
    const nextSteps = autoStepsForModel(modelInfo, refImages);
    if (Number(steps) !== nextSteps) setSteps(nextSteps);
  }, [modelInfo, refImages, setSteps, steps, stepsIsAuto]);

  // Synchronize when model defaults or global settings are saved in Parameters tab
  useEffect(() => {
    const handleDefaultsUpdate = (event) => {
      if (event?.detail?.reason === "download-complete") return;
      if (!modelInfo?.id || pendingRequestRef.current) return;
      const customOverrides = appSettings?.model_defaults?.[modelInfo.id];
      const targetW = Number(customOverrides?.width ?? modelInfo.default_width);
      const targetH = Number(customOverrides?.height ?? modelInfo.default_height);
      if (targetW && targetH) {
        setWidth(targetW);
        setHeight(targetH);
      }
      if (customOverrides?.steps != null) setUserSteps(Number(customOverrides.steps));
      if (customOverrides?.guidance != null) setGuidance(Number(customOverrides.guidance));
      if (customOverrides?.cache_interval != null) setCacheInterval(Number(customOverrides.cache_interval));
      if (customOverrides?.sampler) setSampler(customOverrides.sampler);
    };
    window.addEventListener("mlx:settings-changed", handleDefaultsUpdate);
    window.addEventListener("mlx:models-changed", handleDefaultsUpdate);
    return () => {
      window.removeEventListener("mlx:settings-changed", handleDefaultsUpdate);
      window.removeEventListener("mlx:models-changed", handleDefaultsUpdate);
    };
  }, [modelInfo?.id, modelInfo?.default_width, modelInfo?.default_height, appSettings, setUserSteps]);

  // Reactive Guard: Ensure active LoRAs are strictly compatible with the current model
  useEffect(() => {
    if (!loraRegistry || !loraRegistry.length) return;
    const currentBase = getModelBase(modelInfo, model);
    const supportsLoras = Boolean(modelInfo?.supports_loras);

    setLorasSafe((currentLoras) => {
      if (!supportsLoras || !currentBase) {
        return currentLoras.length > 0 ? [] : currentLoras;
      }
      const filtered = currentLoras.filter((l) => {
        const entry = findLoraEntry(l, loraRegistry);
        const lBase = l.base_model || entry?.base_model;
        if (!lBase) return true;
        return lBase === currentBase;
      });
      return filtered.length !== currentLoras.length ? filtered : currentLoras;
    });
  }, [model, modelInfo, loraRegistry]);

  // A Krea 2 state saved before the frozen recipe can still carry the old
  // 4-step distill LoRA alongside the 3-step one. They are the same kind of
  // adapter; keep the 3-step recipe and drop the legacy 4-step entry.
  useEffect(() => {
    if (modelInfo?.id !== "krea2-turbo" || !Array.isArray(modelInfo.default_loras)) return;
    setLorasSafe((current) => {
      const pathOf = (lora) => String(lora?.path || "");
      const has3 = current.some((lora) => pathOf(lora).includes("krea2_turbo_3step"));
      const has4 = current.some((lora) => pathOf(lora).includes("krea2_turbo_4step"));
      if (!has3 || !has4) return current;
      return current.filter((lora) => !pathOf(lora).includes("krea2_turbo_4step"));
    });
  }, [modelInfo?.id, modelInfo?.default_loras, loras]);

  function toggleTriggerWord(word) {
    if (!word) return;
    const regex = new RegExp(`(^|\\s|,)${escapeRegExp(word)}($|\\s|,)`, "i");
    if (regex.test(prompt)) {
      const updated = prompt
        .replace(regex, " ")
        .replace(/,\s*,/g, ",")
        .replace(/\s{2,}/g, " ")
        .trim();
      setPrompt(updated);
    } else {
      const trimmed = prompt.trim();
      const updated = trimmed
        ? `${trimmed.replace(/,+$/, "")}, ${word}`
        : word;
      setPrompt(updated);
    }
  }

  const switchModel = useCallback((id) => {
    const nextModel = models.find((item) => item.id === id);
    if (!nextModel) {
      setError(t("generate.error.modelNotInRegistry", { model: id }));
      return;
    }
    const previousBase = getModelBase(modelInfo, model);
    if (previousBase) {
      loraMemoryRef.current = rememberLoras(loraMemoryRef.current, previousBase, loras);
    }
    setModel(id);
    onModelChange?.(nextModel.label, nextModel.installed !== false);
    const firstPreset = nextModel.presets?.[0];
    const nextSteps = autoStepsForModel(nextModel, refImages);
    if (nextModel.has_custom_steps) setUserSteps(Number(nextModel.default_steps ?? nextSteps));
    else setAutoSteps(nextSteps);
    setMaxPixels(nextModel.max_pixels ?? null);
    // Saved per-model defaults must win when the user has not overridden the size.
    // "Untouched" means the current size still equals the previous model's default:
    // comparing against it is what lets a user keep a deliberately chosen custom
    // size across a model switch while a fresh pick of the new model gets its own
    // saved width/height. The guard used to test `!width || !height`, but both
    // states start at 1024, so the saved defaults were never applied.
    const defW = Number(nextModel.default_width) || Number(firstPreset?.width) || 1024;
    const defH = Number(nextModel.default_height) || Number(firstPreset?.height) || 1024;
    const prevModel = models.find((item) => item.id === model);
    const prevPreset = prevModel?.presets?.[0];
    const prevDefW = Number(prevModel?.default_width) || Number(prevPreset?.width);
    const prevDefH = Number(prevModel?.default_height) || Number(prevPreset?.height);
    const hasCustomDims = Boolean(nextModel.has_custom_dimensions || appSettings?.model_defaults?.[id]?.width);
    const dimsUntouched =
      hasCustomDims || !width || !height || (Number(width) === prevDefW && Number(height) === prevDefH);
    if (dimsUntouched) {
      setWidth(defW);
      setHeight(defH);
    } else if (nextModel.max_pixels && width * height > nextModel.max_pixels) {
      const scale = Math.sqrt(nextModel.max_pixels / (width * height));
      setWidth(Math.max(256, Math.round((width * scale) / 16) * 16));
      setHeight(Math.max(256, Math.round((height * scale) / 16) * 16));
    }
    if (nextModel.default_guidance != null) setGuidance(nextModel.default_guidance);
    if (nextModel.default_cache_interval != null) setCacheInterval(nextModel.default_cache_interval);
    if (nextModel.default_clip_skip != null) setClipSkip(nextModel.default_clip_skip);
    if (nextModel.default_fast_vae != null) setFastVae(Boolean(nextModel.default_fast_vae));
    else if (!nextModel.supports_fast_vae) setFastVae(false);
    if (!nextModel.supports_mossfet_vae) setMossfetVae(false);
    if (nextModel.samplers?.length) {
      setSampler(nextModel.default_sampler && nextModel.samplers.includes(nextModel.default_sampler)
        ? nextModel.default_sampler
        : firstPreset?.sampler && nextModel.samplers.includes(firstPreset.sampler)
          ? firstPreset.sampler
          : nextModel.samplers[0]);
    } else {
      setSampler("");
    }
    const targetBase = getModelBase(nextModel, id);
    if (!nextModel.supports_loras || !targetBase) {
      setLorasSafe([]);
    } else {
      const remembered = recallLoras(loraMemoryRef.current, targetBase);
      if (remembered) {
        setLorasSafe(remembered);
      } else if (Array.isArray(nextModel.default_loras) && nextModel.default_loras.length) {
        setLorasSafe(nextModel.default_loras);
      } else {
        setLorasSafe((current) => current.filter((lora) => {
          const entry = findLoraEntry(lora, loraRegistry);
          return (entry?.base_model || lora.base_model) === targetBase;
        }));
      }
    }
    if (!nextModel.supports_ref && !nextModel.supports_multi_reference) {
      setRefImages((current) => {
        current.forEach((img) => {
          if (img?.preview?.startsWith("blob:")) URL.revokeObjectURL(img.preview);
        });
        return [];
      });
    } else if (!nextModel.supports_multi_reference) {
      setRefImages((current) => {
        current.slice(1).forEach((img) => {
          if (img?.preview?.startsWith("blob:")) URL.revokeObjectURL(img.preview);
        });
        return current.slice(0, 1);
      });
    }
    setEnhanceFeedback(null);
  }, [height, loraRegistry, loras, model, modelInfo, models, onModelChange, refImages, setAutoSteps, setUserSteps, setError, setModel, t, width]);

  useEffect(() => {
    function handleLoadPrompt(event) {
      const request = event.detail;
      if (!request) return;
      if (!models.length) {
        pendingRequestRef.current = request;
        return;
      }
      hydrateRequest(request);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
    window.addEventListener("mlx:load-prompt", handleLoadPrompt);
    return () => window.removeEventListener("mlx:load-prompt", handleLoadPrompt);
  }, [hydrateRequest, models.length]);

  useEffect(() => {
    if (getModelBase(modelInfo, model) !== "krea2") return;
    setLorasSafe(kreaDistillUpdater(steps, loraRegistry));
  }, [loraRegistry, model, modelInfo, steps]);

  useEffect(() => {
    if ((modelInfo?.id || model) !== "qwen-image-2.1") return;
    setLorasSafe(qwenDistillUpdater(steps, loraRegistry));
  }, [loraRegistry, model, modelInfo, steps]);

  useEffect(() => {
    if (getModelBase(modelInfo, model) !== "qwen") return;
    if (isQwenEditModel(modelInfo, model)) return;
    if (!loras.some((l) => isQwenDistillLora(l) && !l.autoDistill)) return;
    if (steps !== 2) setUserSteps(2);
    if (guidance !== 1) setGuidance(1);
    setLorasSafe((prev) => prev.map((l) => (isQwenDistillLora(l) ? { ...l, autoDistill: true } : l)));
  }, [guidance, loras, model, modelInfo, setUserSteps, steps]);

  useEffect(() => {
    const base = getModelBase(modelInfo, model);
    if (!base || !modelInfo?.supports_loras) return;
    loraMemoryRef.current = rememberLoras(loraMemoryRef.current, base, loras);
  }, [loras, model, modelInfo]);

  // A MOSS step-distillation adapter (8-step DMD/dataspace) only reproduces its
  // reference output on its own CFG-free schedule at 8 steps. When one is active
  // rewrite steps/guidance so the form, the progress readout and the engine agree.
  useEffect(() => {
    if (getModelBase(modelInfo, model) !== "moss") return;
    if (!loras.some(isMossDistillLora)) return;
    if (steps !== 8) setSteps(8);
    if (guidance !== 1) setGuidance(1);
  }, [guidance, loras, model, modelInfo, setUserSteps, steps]);
  // Forced MOSS distillation: the segmented control mirrors what the engine
  // will actually run (a DMD adapter samples CFG-free on its own code count),
  // and resets to Auto whenever the model is not MOSS-SFT.
  useEffect(() => {
    const supportsMossDistill = modelInfo?.id === "moss-image-sft" || modelInfo?.id === "kromoss";
    if (!modelInfo || getModelBase(modelInfo, model) !== "moss" || !supportsMossDistill) {
      if (mossDistill !== "auto") setMossDistill("auto");
    } else if (modelInfo.id === "kromoss" && mossDistill === "dmd4") {
      setMossDistill("auto");
    }
  }, [model, modelInfo, mossDistill]);
  // No step/guidance snapping: an explicit mode wins whatever the slider says.
  // The engine clamps the run to the adapter's own code count (moss_engine
  // min(steps, codes)), Stock keeps the requested trajectory untouched.

  // A guidance-distilled model clamps the step count in the engine (Juggernaut
  // XL Lightning to 12); mirror it here so the slider, the progress readout and
  // the run agree, including for a hydrated request or a persisted
  // model_defaults.steps that asked for more.
  const baseStepsCap = Number(modelInfo?.max_steps) > 0 ? Number(modelInfo.max_steps) : null;
  const extendedStepsCap = Number(modelInfo?.extended_max_steps) > 0
    ? Number(modelInfo.extended_max_steps)
    : Number(modelInfo?.steps_policy?.hard_max_steps) > 0
      ? Number(modelInfo.steps_policy.hard_max_steps)
      : baseStepsCap;
  const stepsCap = allowExtendedSteps && extendedStepsCap ? extendedStepsCap : baseStepsCap;
  useEffect(() => {
    if (stepsCap && Number(steps) > stepsCap) setSteps(stepsCap);
  }, [steps, stepsCap, setSteps]);

  function fmt(s) {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return m > 0
      ? t("params.duration.minutesSeconds", { m, s: sec })
      : t("params.duration.secondsOnly", { s: sec });
  }

  const supportsMultiRef = Boolean(modelInfo.supports_multi_reference);
  const cappedMaxRefImages = Math.max(1, Number(modelInfo.max_reference_images) || 1);
  const rawMaxRefImages = Math.max(cappedMaxRefImages, Number(modelInfo.raw_max_reference_images) || cappedMaxRefImages);
  const canUnlockRefCap = rawMaxRefImages > cappedMaxRefImages;
  const maxRefImages = canUnlockRefCap && unlockReferenceCap ? rawMaxRefImages : cappedMaxRefImages;
  const supportsRef = supportsMultiRef || Boolean(modelInfo.supports_ref);
  const supportsControlnet = Boolean(modelInfo.supports_controlnet);
  // The browser card's reference tooltip needs the current model's limit, which
  // lives here with the model state. Reported up so App can hand it down. This
  // effect MUST sit below the definition above: its dependency array evaluates
  // during render, and placing it earlier throws a TDZ ReferenceError that
  // takes down the whole tab behind the recovery boundary.
  useEffect(() => {
    onReferenceLimit?.(maxRefImages);
  }, [maxRefImages, onReferenceLimit]);
  const enhancerAvailable = modelInfo.supports_prompt_enhancer !== false;
  const modelConfirmationRequired = modelNeedsConfirmation(modelInfo);
  const currentParams = () => {
    const rawBoxes = modelInfo?.supports_bounding_box ? parseBoundingBoxes(prompt) : [];
    const activeSpatialBoxes = modelInfo?.supports_bounding_box && spatialBoxes.length > 0 ? spatialBoxes : undefined;
    const effectiveBoxes = activeSpatialBoxes ? activeSpatialBoxes.map((b) => b.bbox) : (rawBoxes.length > 0 ? rawBoxes : undefined);
    const hasActiveControlImage = supportsControlnet && Boolean(controlImage);
    return JSON.stringify({
      prompt,
      model,
      width: Number(width),
      height: Number(height),
      steps: explicitStepsPayload(steps, stepsIsAuto),
      allow_extended_steps: allowExtendedSteps || undefined,
      guidance: modelInfo.supports_guidance ? Number(guidance) : null,
      seed: seed === "" ? null : Number(seed),
      quantization: 4,
      batch: Number(batch),
      negative_prompt: modelInfo.supports_negative ? negativePrompt : "",
      sampler: modelInfo.samplers?.length ? sampler : undefined,
      moss_distill:
        getModelBase(modelInfo, model) === "moss" && (modelInfo.id === "moss-image-sft" || modelInfo.id === "kromoss")
          ? (modelInfo.id === "kromoss" && mossDistill === "dmd4" ? "auto" : mossDistill)
          : "auto",
      cache_interval: modelInfo.engine === "sdxl" ? Number(cacheInterval) : 1,
      clip_skip: modelInfo.engine === "sdxl" ? Number(clipSkip) : undefined,
      loras: (modelInfo.supports_loras ? generationLoraPayload([...effectiveLoras].sort((x, y) => x.path.localeCompare(y.path))) : []).slice(0, 16),
      reference_images: supportsRef && !hasActiveControlImage ? refImages.map((img) => img.path) : [],
      reference_strength: supportsRef && refImages.length > 0 && !supportsMultiRef && !hasActiveControlImage ? Number(refStrength) : undefined,
      controlnet_image: hasActiveControlImage ? controlImage.path : undefined,
      controlnet_strength: hasActiveControlImage ? Number(controlnetStrength) : undefined,
      unlock_reference_cap: canUnlockRefCap && unlockReferenceCap ? true : undefined,
      output_format: modelInfo.supports_transparent && transparentPng ? "png" : outputFormat,
      transparent: Boolean(modelInfo.supports_transparent && transparentPng),
      num_layers: modelInfo?.task === "layer-decompose" && numLayers !== "" ? Number(numLayers) : undefined,
      stealth: stealthMode,
      allow_downloads: allowDownloads || downloadConsentRef.current,
      fast_vae: modelInfo.supports_fast_vae ? fastVae : false,
      mossfet_vae: modelInfo.supports_mossfet_vae ? Boolean(mossfetVae) : false,
      magic_prompt: modelInfo.supports_magic_prompt ? magicPrompt : false,
      max_pixels: maxPixels && maxPixels < (modelInfo.max_pixels ?? Infinity) ? Number(maxPixels) : null,
      bounding_boxes: effectiveBoxes,
      spatial_boxes: spatialBoxesPayload(activeSpatialBoxes),
      mask: modelInfo?.supports_painted_mask && paintedMaskData && refImages.length > 0 ? paintedMaskData : undefined,
    });
  };

  async function runEnhancePrompt() {
    if (!prompt.trim() || enhancing) return;
    if (utf8ByteLength(prompt) > MAX_ENHANCER_PROMPT_BYTES) {
      setError(t("generate.error.enhancerPromptTooLong", {
        max: MAX_ENHANCER_PROMPT_BYTES,
      }));
      return;
    }
    // Snapshot the pre-enhancement prompt. The enhancer overwrites the box in place, so
    // once it has run there is no way back to what the user typed -- which is why the
    // output has to be good before it lands. Kept so it can always be put back.
    const originalPrompt = prompt;
    if (!enhancerAvailable) {
      setError(t("generate.error.enhancerUnavailable"));
      return;
    }
    const requestId = ++enhanceRequestRef.current;
    const controller = new AbortController();
    enhanceAbortRef.current = controller;
    setEnhancing(true);
    setEnhanceFeedback(null);
    setEnhanceSuggestion(null);
    setError(null);
    try {
      const res = await api("/api/prompt/enhance", {
        method: "POST",
        signal: controller.signal,
        body: JSON.stringify({
          prompt,
          model: enhancerEngineFor(modelInfo, model),
          loras: generationLoraPayload(effectiveLoras),
          format: enhanceJson ? "json" : "text",
          allow_downloads: allowDownloads || downloadConsentRef.current,
          width: Number(width),
          height: Number(height),
        }),
      });
      setAllowDownloads(false);
      if (requestId !== enhanceRequestRef.current) return;
      if (res?.cancelled) {
        setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.cancelled") });
      } else if (res?.reason === "colour_bindings_changed") {
        setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.colourBindingsChanged") });
      } else if (res?.rejected) {
        // The backend refused its own output -- it returned its instructions, or JSON
        // it could not parse. Falling through to the generic "no prompt" error would
        // hide the reason; shipping `res.enhanced` would be empty anyway. The prompt
        // box is deliberately left as the user wrote it.
        setEnhanceFeedback({
          type: "error",
          text: t("generate.enhanceFeedback.rejected", {
            message: res.message || res.reason || "",
          }),
        });
      } else if (res?.enhanced) {
        if (promptRef.current?.value !== originalPrompt) {
          setEnhanceSuggestion(res.enhanced);
          setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.suggestionReady") });
        } else {
          setPreEnhancePrompt(originalPrompt);
          setPrompt(res.enhanced);
          setEnhanceFeedback({
            type: res.parse_error ? "info" : "success",
            text: res.parse_error
              ? t("generate.enhanceFeedback.proseFallback")
              : t("generate.enhanceFeedback.enhancedFor", { engine: res.engine || modelInfo.label }),
          });
        }
      } else {
        throw new Error(t("generate.error.enhancerNoPrompt"));
      }
    } catch (err) {
      if (requestId !== enhanceRequestRef.current || err?.name === "AbortError") return;
      const rawMessage = String(err.message || err);
      const message = t("generate.error.enhancerFailed", {
        message: rawMessage.length > 300 ? `${rawMessage.slice(0, 300)}…` : rawMessage,
      });
      setError(message);
      setEnhanceFeedback({ type: "error", text: message });
    } finally {
      if (requestId === enhanceRequestRef.current) {
        if (enhanceAbortRef.current === controller) enhanceAbortRef.current = null;
        setEnhancing(false);
      }
    }
  }

  function handleEnhancePrompt() {
    if (!prompt.trim() || enhancing) return;
    if (!enhancerAvailable) {
      setError(t("generate.error.enhancerUnavailable"));
      return;
    }
    if (busy) {
      setShowEnhanceWarning(true);
      return;
    }
    runEnhancePrompt();
  }

  function revertEnhancedPrompt() {
    if (preEnhancePrompt == null) return;
    setPrompt(preEnhancePrompt);
    setPreEnhancePrompt(null);
    setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.reverted") });
  }

  function applyEnhancementSuggestion() {
    if (enhanceSuggestion == null) return;
    setPreEnhancePrompt(promptRef.current?.value ?? prompt);
    setPrompt(enhanceSuggestion);
    setEnhanceSuggestion(null);
    setEnhanceFeedback({
      type: "success",
      text: t("generate.enhanceFeedback.enhancedFor", { engine: modelInfo.label }),
    });
  }

  function dismissEnhancementSuggestion() {
    setEnhanceSuggestion(null);
    setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.suggestionDismissed") });
  }

  function cancelEnhancePrompt() {
    enhanceRequestRef.current += 1;
    enhanceAbortRef.current?.abort();
    enhanceAbortRef.current = null;
    setEnhancing(false);
    setEnhanceFeedback({ type: "info", text: t("generate.enhanceFeedback.cancelled") });
  }

  function removeRefImage(index) {
    const remapped = remapImageTokensAfterRemoval(prompt, index);
    setPrompt(remapped.prompt);
    if (remapped.removedCount > 0) {
      setError(t("generate.error.removedReferenceTokens", { count: remapped.removedCount }));
    }
    setRefImages((prev) => {
      const target = prev[index];
      if (target?.preview && target.preview.startsWith("blob:")) {
        URL.revokeObjectURL(target.preview);
      }
      const next = prev.filter((_, i) => i !== index);
      if (next.length === 0) {
        setPaintedMaskData(null);
        setIsPaintingMask(false);
      }
      return next;
    });
  }

  // Returns true when the item was taken (added, already present, or handed
  // to the over-limit dialog) and false when the current model rejects
  // references -- the caller (pending-reference effect) keeps the item
  // pending in that case so a later model switch can still pick it up.
  function addRefImage(item) {
    if (!supportsRef) {
      setError(t("generate.error.refNotSupported", { model: modelInfo.label }));
      return false;
    }
    if (refImages.some((image) => image.path === item.path)) {
      // Silent return here made the "Add" button look dead when the same
      // gallery image was sent twice (e.g. double click on "Use as
      // reference"): surface it instead of doing nothing.
      setError(t("generate.error.refDuplicate"));
      return true; // already in the row: nothing to keep pending
    }
    if (refImages.length >= maxRefImages) {
      // Full: ask instead of erroring. Yes replaces the last slot with the
      // new image, No leaves everything as it was. Both buttons (canvas and
      // browser card) arrive here, so the choice is identical everywhere.
      setRefLimitItem(item);
      return true;
    }
    setRefImages((previous) => {
      if (previous.length >= maxRefImages) return previous;
      if (previous.some((image) => image.path === item.path)) return previous;
      return [...previous, item];
    });
    return true;
  }

  function confirmRefLimitReplace() {
    if (refLimitItem == null) return;
    setRefImages((previous) => {
      const evicted = previous[previous.length - 1];
      if (evicted?.preview && evicted.preview.startsWith("blob:")) {
        URL.revokeObjectURL(evicted.preview);
      }
      if (previous.some((image) => image.path === refLimitItem.path)) return previous;
      return [...previous.slice(0, Math.max(0, maxRefImages - 1)), refLimitItem];
    });
    setRefLimitItem(null);
  }

  const isImageFile = (f) =>
    Boolean((f.type && f.type.startsWith("image/")) || /\.(heic|heif|png|jpe?g|webp)$/i.test(f.name || ""));

  async function uploadImageFiles(files) {
    if (!supportsRef) {
      setError(t("generate.error.refNotSupported", { model: modelInfo.label }));
      return;
    }
    const list = Array.from(files).filter(isImageFile);
    if (!list.length) return;
    const remainingSlots = Math.max(0, maxRefImages - refImages.length);
    if (remainingSlots === 0) {
      setError(t("generate.error.referencesSkipped", { count: list.length, max: maxRefImages }));
      return;
    }
    const toUpload = list.slice(0, remainingSlots);
    for (const file of toUpload) {
      const form = new FormData();
      form.append("file", file);
      try {
        const res = await api("/api/uploads", { method: "POST", body: form });
        const isHeic = /\.(heic|heif)$/i.test(file.name || "");
        // Use res.url (served as PNG by backend) for HEIC and when available so all browsers render it
        const previewUrl = res.url ? withMediaToken(`${API_BASE}${res.url}`) : isHeic ? "" : URL.createObjectURL(file);
        setRefImages((previous) => {
          if (previous.length >= maxRefImages) {
            setError(t(
              maxRefImages === 1 ? "generate.error.maxReferencesOne" : "generate.error.maxReferencesMany",
              { max: maxRefImages }
            ));
            return previous;
          }
          return [
            ...previous,
            {
              id: randomId(),
              path: res.path,
              preview: previewUrl,
              name: file.name,
            },
          ];
        });
      } catch (err) {
        setError(t("generate.error.refUploadFailed", { message: err.message || err }));
      }
    }
    const skippedCount = list.length - toUpload.length;
    if (skippedCount > 0) {
      setError(t("generate.error.referencesSkipped", { count: skippedCount, max: maxRefImages }));
    }
  }

  async function pickRefImages(e) {
    if (e.target.files?.length) {
      await uploadImageFiles(e.target.files);
      e.target.value = "";
    }
  }

  async function uploadControlImageFile(file) {
    if (!supportsControlnet || !isImageFile(file)) return;
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await api("/api/uploads", { method: "POST", body: form });
      const isHeic = /\.(heic|heif)$/i.test(file.name || "");
      const previewUrl = res.url ? withMediaToken(`${API_BASE}${res.url}`) : isHeic ? "" : URL.createObjectURL(file);
      setControlImage({
        id: randomId(),
        path: res.path,
        preview: previewUrl,
        name: file.name,
      });
      // A control image replaces the reference image on this model.
      setRefImages([]);
    } catch (err) {
      setError(t("generate.error.refUploadFailed", { message: err.message || err }));
    }
  }

  async function pickControlImage(e) {
    const file = e.target.files?.[0];
    if (file) await uploadControlImageFile(file);
    e.target.value = "";
  }

  function firstDragValue(dt, type) {
    try {
      return (dt?.getData?.(type) || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean)[0] || "";
    } catch {
      return "";
    }
  }

  /** Attach an image that is already in our own gallery -- no upload, no copy. */
  function attachGalleryImage(imageId) {
    const clean = String(imageId || "").trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(clean)) return false;
    if (!supportsRef) {
      setError(t("generate.error.refNotSupported", { model: modelInfo.label }));
      return false;
    }
    if (refImages.length >= maxRefImages) {
      setError(t(
        maxRefImages === 1 ? "generate.error.maxReferencesOne" : "generate.error.maxReferencesMany",
        { max: maxRefImages }
      ));
      return false;
    }
    // A bare filename: the backend resolves it against the gallery directory, so this
    // works without knowing where the data directory lives.
    const name = `${clean}.png`;
    setRefImages((previous) => [
      ...previous,
      {
        id: randomId(),
        path: name,
        preview: imageUrl(clean),
        name,
      },
    ]);
    return true;
  }

  // The native shell owns a real NSView drop destination, because WKWebView's HTML5
  // drag-and-drop is unreliable for files. When a drop lands there the shell calls
  // this global with absolute paths; there is no way to reach React state from
  // outside, so it has to be a function we own.
  const importDroppedPathRef = useRef(null);
  importDroppedPathRef.current = importDroppedPath;
  useEffect(() => {
    const acceptDragOver = (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    };
    const onNativeDrop = (paths) => {
      const list = Array.isArray(paths) ? paths : [paths];
      list.filter(Boolean).forEach((value) => importDroppedPathRef.current?.(value));
    };
    window.__mlxDropPaths = onNativeDrop;
    // A drop is only accepted where dragover is cancelled, and any element between
    // here and the textarea can silently reject it and fall back to inserting text.
    document.addEventListener("dragover", acceptDragOver);
    return () => {
      document.removeEventListener("dragover", acceptDragOver);
      if (window.__mlxDropPaths === onNativeDrop) delete window.__mlxDropPaths;
    };
  }, []);

  async function importDroppedPath(path, replace = false) {
    // A real local file path from Finder. WKWebView cannot hand the page a File, so
    // this is the channel that case arrives on.
    const trimmed = decodeURIComponent(String(path || "").trim().replace(/^file:\/\//, ""));
    if (!trimmed.startsWith("/")) return false;
    try {
      const res = await api("/api/import-path", { method: "POST", body: JSON.stringify({ path: trimmed, replace }) });
      if (trimmed.toLowerCase().endsWith(".safetensors")) {
        setError("");
        return true;
      }
      if (res?.name) {
        const previewUrl = res.url ? withMediaToken(`${API_BASE}${res.url}`) : "";
        setRefImages((previous) => {
          if (previous.length >= maxRefImages) {
            setError(t(
              maxRefImages === 1 ? "generate.error.maxReferencesOne" : "generate.error.maxReferencesMany",
              { max: maxRefImages }
            ));
            return previous;
          }
          return [...previous, { id: randomId(), path: res.path, preview: previewUrl, name: res.name }];
        });
        return true;
      }
      return false;
    } catch (err) {
      // Same replacement contract as the LoRA upload flow: never overwrite a
      // registered LoRA without the owner's explicit confirmation.
      if (err?.detail?.code === "lora_replace_required") {
        const name = trimmed.split("/").pop().replace(/\.safetensors$/i, "");
        if (window.confirm(t("generate.lora.replaceConfirm", { name }))) {
          return importDroppedPath(path, true);
        }
        return false;
      }
      setError(t("generate.error.importFailed", { path: trimmed, message: err.message || err }));
      return false;
    }
  }

  async function handleDrop(e) {
    e.preventDefault();
    setDragOver(false);
    const dt = e.dataTransfer;
    const files = Array.from(dt?.files || []);
    if (files.length) {
      const loraFile = files.find((f) => f.name.endsWith(".safetensors"));
      if (loraFile) {
        await uploadLoraFile(loraFile);
        return;
      }
      const imgFiles = files.filter(isImageFile);
      if (imgFiles.length > 0) {
        await uploadImageFiles(imgFiles);
      }
      return;
    }

    // No File objects. In a real browser this branch never runs; in WKWebView it is
    // the only way anything arrives, and it arrives as a string. Try, in order:
    //   1. our own image id, set by the gallery's drag handler
    //   2. one of our own /api/images/<id>/file URLs
    //   3. a local filesystem path (Finder)
    //   4. give up with a clear message rather than silently pasting a URL
    const internalId = firstDragValue(dt, "application/x-mlx-image-id");
    if (internalId && attachGalleryImage(internalId)) return;

    const raw = firstDragValue(dt, "text/uri-list") || firstDragValue(dt, "text/plain");
    const decoded = decodeURIComponent(raw.replace(/^file:\/\//, ""));
    const own = decoded.match(/\/api\/images\/([A-Za-z0-9][A-Za-z0-9_-]{0,127})\/file/);
    if (own && attachGalleryImage(own[1])) return;

    if (decoded.startsWith("/") && (await importDroppedPath(decoded))) return;

    if (decoded) {
      setError(
        decoded.startsWith("http")
          ? t("generate.error.dropWebUrl", { url: decoded.slice(0, 80) })
          : t("generate.error.dropNothingUsable"),
      );
    }
  }

  function insertIntoPrompt(text) {
    const el = promptRef.current;
    if (!el) {
      setPrompt((prev) => (prev ? `${prev.trim()} ${text}` : text));
      return;
    }
    const start = el.selectionStart ?? el.value.length;
    const end = el.selectionEnd ?? el.value.length;
    const before = el.value.substring(0, start);
    const after = el.value.substring(end);
    const padBefore = before.length > 0 && !before.endsWith(" ") ? " " : "";
    const padAfter = after.length > 0 && !after.startsWith(" ") ? " " : "";
    const newPrompt = `${before}${padBefore}${text}${padAfter}${after}`;
    setPrompt(newPrompt);
    setTimeout(() => {
      el.focus();
      const newPos = start + padBefore.length + text.length;
      el.setSelectionRange(newPos, newPos);
    }, 0);
  }

  const detectedColors = useMemo(() => {
    const matches = prompt.match(/#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b/g);
    return matches ? [...new Set(matches.map((c) => c.toUpperCase()))] : [];
  }, [prompt]);

  function removeColorFromPrompt(hex) {
    const regex = new RegExp(`\\s*${hex}\\b`, "gi");
    setPrompt((prev) => prev.replace(regex, "").replace(/\s{2,}/g, " ").trim());
  }

  function getContrastColor(hex) {
    const clean = hex.replace("#", "");
    const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
    const r = parseInt(full.substring(0, 2), 16) || 0;
    const g = parseInt(full.substring(2, 4), 16) || 0;
    const b = parseInt(full.substring(4, 6), 16) || 0;
    const yiq = (r * 299 + g * 587 + b * 114) / 1000;
    return yiq >= 128 ? "#111" : "#fff";
  }

  function modelLaunchBlocked() {
    if (!modelConfirmationRequired) return false;
    const message = modelInfo.confirmation_message
      || t("generate.confirm.experimentalModel", { model: modelInfo.label });
    return !window.confirm(message);
  }

  const showLoraBadges = model === "ideogram-4.6-dev-fp8";
  const selectedLoraNames = loras.map((entry) => findLoraEntry(entry, loraRegistry)?.name || entry.name).filter(Boolean);
  const loraNamesToCheck = modelInfo?.supports_loras
    ? [...new Set([
      ...selectedLoraNames,
      ...(showLoraBadges ? loraRegistry.filter((entry) => entry.base_model === "ideogram").map((entry) => entry.name) : []),
    ])].sort()
    : [];
  const loraCheckKey = JSON.stringify(loraNamesToCheck);
  const loraVerdicts = loraCheck?.model === model && loraCheck.registry === loraRegistry
    ? loraCheck.verdicts
    : null;
  const loraIncompatible = Object.fromEntries(selectedLoraNames.flatMap((name) => {
    const verdict = loraVerdicts?.get(name);
    return verdict?.compatible === false ? [[name, verdict.message]] : [];
  }));

  // A LoRA that does not fit the model is refused here rather than discovered by the
  // loader ninety seconds in, with a message about "44 of the 144 layers". Setting an
  // error and returning false is the same shape as modelLaunchBlocked, so every caller
  // gets the refusal for free instead of only the form submit checking.
  function loraLaunchBlocked() {
    const names = Object.keys(loraIncompatible);
    if (!names.length) return false;
    setError(t("generate.error.loraIncompatible", {
      count: names.length,
      names: names.join(", "),
    }));
    return true;
  }

  useEffect(() => {
    const names = JSON.parse(loraCheckKey);
    if (!names.length) return;
    let cancelled = false;
    (async () => {
      const entries = await Promise.all(
        names.map(async (name) => {
          try {
            return [name, await loraCompatibility(name, model)];
          } catch {
            // An unreachable check must not block a generation that may well be fine;
            // the loader remains the authority and will say so if it is not.
            return [name, null];
          }
        }),
      );
      if (!cancelled) setLoraCheck({ model, registry: loraRegistry, verdicts: new Map(entries) });
    })();
    return () => { cancelled = true; };
  }, [loraCheckKey, loraRegistry, model]);

  async function attachStepsAck(payload) {
    if (!payload.allow_extended_steps || payload.steps == null) return payload;
    const pre = await api("/api/generate/steps/preflight", {
      method: "POST",
      body: JSON.stringify({
        model: payload.model,
        steps: payload.steps,
        width: payload.width,
        height: payload.height,
        batch: payload.batch || 1,
      }),
    });
    if (pre?.requires_ack && pre.ack_token) {
      return { ...payload, steps_ack: pre.ack_token };
    }
    return payload;
  }

  function generationErrorText(err) {
    const detail = err?.detail;
    if (detail?.code === "model_integrity_repair_required") {
      return apiErrorMessage(detail, t);
    }
    if (detail?.code === "steps_requires_ack") {
      setAllowExtendedSteps(true);
      return t("generate.error.stepsAckRequired", {
        safe: detail.safe_max_steps,
      });
    }
    if (detail?.code === "steps_above_hard_max") return detail.message;
    if (detail?.code === "batch_above_budget") return detail.message;
    return String(err.message || err);
  }

  function setGenerationError(err) {
    setError(generationErrorText(err), err?.detail);
  }

  async function postGenerate(isQueued = false) {
    if (!model || modelsLoading || modelsError) {
      if (!modelsNeedApiKey) {
        setError(modelsError ? modelsError.message || String(modelsError) : t("generate.error.selectModelFirst"));
      }
      return;
    }
    const paramsStr = currentParams();
    let parsedPrompt = prompt;
    try {
      const parsed = JSON.parse(paramsStr);
      if (parsed.prompt) parsedPrompt = parsed.prompt;
    } catch {
      // Deliberate, not a swallowed failure: the params blob is optional, and text
      // that is not JSON is a prompt, which is exactly what we fall back to.
      parsedPrompt = prompt;
    }

    const payload = await attachStepsAck(JSON.parse(paramsStr));
    validateSeed(payload.seed);
    const res = await api("/api/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    setAllowDownloads(false);
    const { job_id } = res;
    if (!isQueued) {
      const displayPrompt = parsedPrompt.trim()
        || (spatialBoxes.length > 0
          ? spatialBoxes.map((b) => b.desc || b.id).join(", ")
          : (modelInfo?.task === "layer-decompose" ? (modelInfo?.label || model) : prompt));
      activateJob(job_id, displayPrompt, model);
    }
    return job_id;
  }

  function validateSeed(value) {
    const empty = value == null || String(value).trim() === "";
    const number = Number(value);
    if (!empty && (!Number.isSafeInteger(number) || number < 0 || number > MAX_SAFE_SEED)) {
      const message = t("generate.error.seedInvalid");
      setSeedValidationError(message);
      throw new Error(message);
    }
    setSeedValidationError("");
  }

  async function runGenerationPost(action) {
    if (generationPostInFlightRef.current) return;
    generationPostInFlightRef.current = true;
    setGenerationPostInFlight(true);
    try {
      return await action();
    } finally {
      generationPostInFlightRef.current = false;
      setGenerationPostInFlight(false);
    }
  }

  async function handleVariation(meta) {
    if (!meta) return;
    if (generationPostInFlightRef.current) return;
    if (loraLaunchBlocked()) return;
    if (modelLaunchBlocked()) return;
    try {
      await runGenerationPost(async () => {
        const newSeed = getNextSeed(meta.seed ?? seed);
        setSeed(newSeed);
        const variationPrompt = meta.prompt || prompt;
        const varBoxes = modelInfo?.supports_bounding_box ? parseBoundingBoxes(variationPrompt) : [];
        const payload = {
          ...JSON.parse(currentParams()),
          prompt: variationPrompt,
          seed: newSeed,
          bounding_boxes: varBoxes.length > 0 ? varBoxes : undefined,
        };
        validateSeed(payload.seed);
        setSubmittedParams(JSON.stringify(payload));
        const res = await api("/api/generate", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        setAllowDownloads(false);
        const { job_id } = res;
        activateJob(job_id, payload.prompt, payload.model || model);
      });
    } catch (err) {
      setGenerationError(err);
    }
  }

  async function submit(e) {
    e.preventDefault();
    setError(null);
    if (generationPostInFlightRef.current) return;
    if (busy) {
      if (dirty) setShowSwitchDialog(true);
      return;
    }
    if (loraLaunchBlocked()) return;
    if (modelLaunchBlocked()) return;
    try {
      setSubmittedParams(currentParams());
      await runGenerationPost(() => postGenerate(false));
    } catch (err) {
      setGenerationError(err);
    }
  }

  async function queueNext() {
    setShowSwitchDialog(false);
    if (generationPostInFlightRef.current) return;
    if (loraLaunchBlocked()) return;
    if (modelLaunchBlocked()) return;
    setSubmittedParams(currentParams());
    try {
      await runGenerationPost(() => postGenerate(true));
    } catch (err) {
      setGenerationError(err);
    }
  }

  async function stopAndSwitch() {
    if (generationPostInFlightRef.current) return;
    setShowSwitchDialog(false);
    try {
      await runGenerationPost(async () => {
        try {
          await cancelJob();
        } catch (err) {
          // The dialog is closing either way, but the user was told their job is stopping.
          // If it is not, say so rather than switching silently to an engine that is still
          // saturating the GPU.
          setSwitchError(err?.message || String(err));
          console.error("[DiffusionBear] cancel before switch failed:", err);
          return;
        }
        setSubmittedParams(currentParams());
        await postGenerate(false);
      });
    } catch (err) {
      setGenerationError(err);
    }
  }

  function switchToLoraModel(baseModel, loraEntry) {
    const targetModel = models.find((m) => m.supports_loras && getModelBase(m, m.id) === baseModel);
    if (targetModel) {
      switchModel(targetModel.id);
      if (loraEntry?.path) {
        setTimeout(() => {
          setLorasSafe([{ path: loraEntry.path, scale: loraEntry.scale ?? 1.0, name: loraEntry.name, base_model: loraEntry.base_model }]);
        }, 50);
      }
    }
  }

  const rmbgStatus = useRmbgStatus();
  const isRmbgRunning = Boolean(rmbgStatus?.running);
  const busy = jobId !== null;
  const integrityRepairRequired = errorDetail?.code === "model_integrity_repair_required";
  const engineLoading =
    busy && ["downloading", "loading_model", "compiling", "preparing"].includes(jobPhase);
  const engineBase = getModelBase(modelInfo, model);
  const compatibleLoras = engineBase && modelInfo.supports_loras
    ? loraRegistry.filter((r) => r.base_model === engineBase)
    : [];
  const dirty =
    busy &&
    submittedParams !== null &&
    currentParams() !== submittedParams;
  const bannerError = modelsNeedApiKey ? null : error;
  const showIntegrityBanner = !modelsNeedApiKey && hasIntegrityIssue && !integrityRepairRequired;
  const integrityMessageKey =
    integrityStatus === "legacy_incompatible"
      ? "generate.integrity.errorLegacy"
      : integrityStatus === "incomplete"
        ? "generate.integrity.errorIncomplete"
        : "generate.integrity.errorMismatch";
  const integrityMessageParams = {
    model: modelInfo?.label || modelInfo?.id || model,
    missing: modelInfo?.missing_count ?? 0,
    mismatched: modelInfo?.mismatched_count ?? 0,
  };
  const bannerErrorMessage = integrityRepairRequired
    ? hasIntegrityIssue && integrityStatus !== "legacy_incompatible"
      ? t(integrityMessageKey, integrityMessageParams)
      : apiErrorMessage(errorDetail, t)
    : bannerError;

  useEffect(() => {
    if (jobId && ["queued", "generating"].includes(status) && submittedParams == null) {
      setSubmittedParams(currentParams());
    }
  }, [jobId, status, submittedParams, setSubmittedParams, currentParams]);

  return (
    <div className="studio-layout">
      <div className="studio-form-pane">
        <form
          className={`generate-form${dragOver ? " drag-active" : ""}`}
          onSubmit={submit}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
        >
          {/* Errors live at the TOP of the form, not the bottom.

              They used to render as a quiet 0.85rem paragraph after <GenerationStack />,
              i.e. below the prompt, the canvas controls and the advanced panels. By the
              time a generation failed you had to scroll to the end of a long form to find
              out why -- and a raw MLX message like "[METAL] Command buffer execution
              failed: Insufficient Memory (00000008:kiOGPU...)" reads as a stray log line
              rather than as the reason nothing happened.

              Sticky, because the failure almost always arrives after a long wait during
              which the user has scrolled away from the top of the form. */}
          {cancelledBatchSummary?.saved > 0 && (
            <p className="hint generation-cancel-notice" role="status">
              {t("generate.cancelledWithSaved", cancelledBatchSummary)}
            </p>
          )}
          {(modelsNeedApiKey || bannerError || showIntegrityBanner) && (
            <div ref={errorBannerRef} className="error-banner" role="alert" aria-live="assertive">
              <div className="error-banner-head">
                <svg className="error-banner-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                <strong className="error-banner-title">
                  {modelsNeedApiKey
                    ? t("settings.api.authRequiredTitle")
                    : bannerError ? t("generate.error.title") : t("generate.integrity.errorTitle")}
                </strong>
                {bannerError && (
                  <button
                    type="button"
                    className="error-banner-dismiss"
                    onClick={() => setError(null)}
                    title={t("app.dismiss")}
                    aria-label={t("app.dismiss")}
                  >
                    ✕
                  </button>
                )}
              </div>
              {modelsNeedApiKey && <p className="error-banner-body">{t("settings.api.openToUnlock")}</p>}
              {bannerError && (
                <p className="error-banner-body">{bannerErrorMessage}</p>
              )}
              {integrityRepairRequired && (
                <div className="error-banner-actions">
                  <button
                    type="button"
                    className="btn-mini"
                    onClick={() => {
                      window.dispatchEvent(new CustomEvent(
                        "db-menu-action",
                        { detail: modelRepairNavigationDetail(errorDetail.model_id || modelInfo?.id || model) },
                      ));
                    }}
                  >
                    {t("generate.integrity.openRepair")}
                  </button>
                </div>
              )}
              {bannerError && String(bannerError).includes("Magic Prompt Q4") && (
                <div className="error-banner-actions">
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={busy}
                    onClick={async () => {
                      try {
                        await api("/api/models/ideogram-4.6-magic-prompt/download", { method: "POST" });
                        setError(null);
                      } catch (dlErr) {
                        setError(dlErr?.message || String(dlErr));
                      }
                    }}
                  >
                    {t("generate.error.downloadMagicPrompt")}
                  </button>
                </div>
              )}
              {bannerError && errorDetail?.code === "download_required" && (
                <div className="error-banner-actions">
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={busy}
                    onClick={async () => {
                      downloadConsentRef.current = true;
                      setAllowDownloads(true);
                      try {
                        await submit({ preventDefault() {} });
                      } finally {
                        downloadConsentRef.current = false;
                      }
                    }}
                  >
                    {t("generate.downloadRequired.retry")}
                  </button>
                </div>
              )}
              {bannerError && errorDetail?.code === "layout_mismatch" && (
                <div className="error-banner-actions">
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={repairing?.modelId === (errorDetail.model_id || model) || Boolean(integrity?.running)}
                    onClick={async () => {
                      setRepairFeedback("");
                      const res = await repairModel(errorDetail.model_id || model, "full");
                      if (res?.task_id) {
                        setRepairFeedback(t("models.integrity.fullStarted", { model: modelInfo?.label || model }));
                      }
                      refreshModels?.();
                    }}
                  >
                    {t("models.integrity.fullRedownload")}
                  </button>
                  {repairFeedback && <span className="hint">{repairFeedback}</span>}
                </div>
              )}
              {showIntegrityBanner && !integrityRepairRequired && (
                <p className="error-banner-body">
                  {t(integrityMessageKey, integrityMessageParams)}
                </p>
              )}
              {showIntegrityBanner && modelInfo?.is_builtin && (
                <div className="error-banner-actions">
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={repairing?.modelId === modelInfo.id || Boolean(integrity?.running)}
                    onClick={async () => {
                      setRepairFeedback("");
                      const res = await repairModel(modelInfo.id, "partial");
                      if (res?.status === "already_ok") {
                        setRepairFeedback(t("models.integrity.alreadyOk", { model: modelInfo.label }));
                      } else if (res?.task_id) {
                        setRepairFeedback(t("models.integrity.repairStarted", { model: modelInfo.label }));
                      }
                      refreshModels?.();
                    }}
                  >
                    {modelInfo.repair_bytes > 0
                      ? t("models.integrity.repairDelta", { size: formatBytes(modelInfo.repair_bytes) })
                      : t("models.integrity.repair")}
                  </button>
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={repairing?.modelId === modelInfo.id || Boolean(integrity?.running)}
                    onClick={async () => {
                      setRepairFeedback("");
                      const res = await repairModel(modelInfo.id, "full");
                      if (res?.task_id) {
                        setRepairFeedback(t("models.integrity.fullStarted", { model: modelInfo.label }));
                      }
                      refreshModels?.();
                    }}
                  >
                    {t("models.integrity.fullRedownload")}
                  </button>
                  <button
                    type="button"
                    className="btn-mini"
                    disabled={Boolean(integrity?.running)}
                    onClick={async () => {
                      setRepairFeedback("");
                      await verifyOne(modelInfo.id);
                      refreshModels?.();
                    }}
                  >
                    {integrity?.running ? t("models.integrity.verifying") : t("models.integrity.verifyOne")}
                  </button>
                  {repairFeedback && <span className="hint">{repairFeedback}</span>}
                </div>
              )}
            </div>
          )}

          <div className="prompt-toolbar">
            <div className="prompt-toolbar-left">
              {activeTriggerWords.length > 0 && (
                <div className="trigger-chips-bar">
                  <span className="trigger-chips-label">{t("generate.triggers.label")}</span>
                  <div className="trigger-chips-list">
                    {activeTriggerWords.map((tw) => {
                      const inPrompt = new RegExp(`(^|\\s|,)${escapeRegExp(tw)}($|\\s|,)`, "i").test(prompt);
                      return (
                        <button
                          key={tw}
                          type="button"
                          className={`trigger-chip${inPrompt ? " active" : ""}`}
                          onClick={() => toggleTriggerWord(tw)}
                          title={t(inPrompt ? "generate.triggers.titleRemove" : "generate.triggers.titleAdd")}
                        >
                          {inPrompt ? `✓ ${tw}` : `+ ${tw}`}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
              {refImages.length > 0 && (
                <div className="ref-quick-chips">
                  <span className="ref-chips-label">{t("generate.refTags.label")}</span>
                  {refImages.map((_, i) => (
                    <button
                      key={i}
                      type="button"
                      className="ref-tag-chip"
                      onClick={() => insertIntoPrompt(`Image ${i + 1}`)}
                      title={t("generate.refTags.titleInsert", { n: i + 1 })}
                    >
                      {t("generate.refTags.add", { n: i + 1 })}
                    </button>
                  ))}
                </div>
              )}
              {modelInfo?.supports_bounding_box && (
                <div className="spatial-box-bar ref-quick-chips">
                  <span className="spatial-box-label ref-chips-label">{t("generate.spatialBox.label") || "Spatial Box"}</span>
                  <button
                    type="button"
                    className="spatial-box-chip ref-tag-chip"
                    onClick={() => handleAddSpatialBox([250, 250, 750, 750])}
                    title={t("generate.spatialBox.titleAdd") || "Center [250, 250, 750, 750]"}
                    aria-label="[+] Box"
                  >
                    [+] Box
                  </button>
                  {SPATIAL_BOX_PRESETS.map((p) => (
                    <button
                      key={p.key}
                      type="button"
                      className="spatial-box-chip ref-tag-chip"
                      onClick={() => {
                        try {
                          const coords = JSON.parse(p.coords);
                          handleAddSpatialBox(coords);
                        } catch {
                          insertIntoPrompt(`${p.coords} `);
                        }
                      }}
                      title={`${t(`generate.spatialBox.presets.${p.key}`) || p.label} ${p.coords}`}
                      aria-label={`${t(`generate.spatialBox.presets.${p.key}`) || p.label} ${p.coords}`}
                    >
                      {t(`generate.spatialBox.presets.${p.key}`) || p.label} {p.coords}
                    </button>
                  ))}
                  {spatialBoxes.length > 0 && (
                    <>
                      <button
                        type="button"
                        className="spatial-box-chip ref-tag-chip compose-boxes-btn"
                        onClick={handleComposeBoxesIntoPrompt}
                        title={t("generate.spatialBox.composeTitle") || "Compose Studio Canvas boxes into prompt text"}
                        aria-label={t("generate.spatialBox.composeTitle") || "Compose Studio Canvas boxes into prompt text"}
                      >
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ verticalAlign: "-1px", marginRight: "4px" }}><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/></svg>
                        {t("generate.spatialBox.composeBtn") || "Compose"}
                      </button>
                      <button
                        type="button"
                        className="spatial-box-chip ref-tag-chip clear-boxes-btn explicit"
                        onClick={handleClearSpatialBoxes}
                        title={t("generate.spatialBox.clearAll") || "Clear all spatial boxes"}
                        aria-label={t("generate.spatialBox.clearAll") || "Clear all spatial boxes"}
                      >
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ verticalAlign: "-1px", marginRight: "4px" }}><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                        {t("generate.spatialBox.clearAllBtn", { count: spatialBoxes.length })}
                      </button>
                    </>
                  )}
                </div>
              )}
            </div>
            <div className="prompt-toolbar-right">
              <button
                type="button"
                className="color-tool-btn"
                onClick={handleEnhancePrompt}
                disabled={enhancing || !prompt.trim() || !enhancerAvailable}
                title={t(enhancerAvailable
                  ? "generate.enhance.titleAvailable"
                  : "generate.error.enhancerUnavailable")}
              >
                {enhancing ? (
                  <svg className="spin-icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="12"/>
                  </svg>
                ) : (
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>
                  </svg>
                )}
                {t(enhancing ? "generate.enhance.btnBusy" : "generate.enhance.btnIdle", { model: enhancerModelTag })}
              </button>
              {enhancing && (
                <button
                  type="button"
                  className="color-tool-btn enhance-cancel-btn"
                  onClick={cancelEnhancePrompt}
                  title={t("generate.enhance.cancelTitle")}
                >
                  <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <line x1="18" y1="6" x2="6" y2="18"/>
                    <line x1="6" y1="6" x2="18" y2="18"/>
                  </svg>
                  {t("generate.enhance.cancelBtn")}
                </button>
              )}
              <div className="prompt-tools-wrap" ref={promptToolsRef}>
                <button
                  ref={promptToolsTriggerRef}
                  type="button"
                  className={`color-tool-btn${showPromptTools || enhanceJson ? " active" : ""}`}
                  onClick={() => setShowPromptTools((prev) => !prev)}
                  aria-expanded={showPromptTools}
                  aria-label={enhanceJson
                    ? `${t("generate.promptTools.label")} — ${t("generate.enhance.jsonBtn")}`
                    : t("generate.promptTools.label")}
                >
                  {t("generate.promptTools.label")}
                </button>
                {showPromptTools && (
                  <div className="prompt-tools-menu">
                    {modelInfo?.task !== "layer-decompose" && (
                      <button
                        type="button"
                        className={`color-tool-btn${enhanceJson ? " active" : ""}`}
                        onClick={toggleEnhanceJson}
                        title={t("generate.enhance.jsonTitle")}
                      >
                        {t("generate.enhance.jsonBtn")}
                      </button>
                    )}
                    <button
                      type="button"
                      className={`color-tool-btn${showColorPicker ? " active" : ""}`}
                      onClick={() => {
                        setShowColorPicker((prev) => !prev);
                        setShowPromptTools(false);
                        promptToolsTriggerRef.current?.focus();
                      }}
                      title={t("generate.color.title")}
                    >
                      <span
                        className="color-swatch-disc"
                        style={{ backgroundColor: customHex }}
                        aria-hidden="true"
                      />
                      {t("generate.color.btn", { hex: customHex.slice(1) })}
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>

          {showColorPicker && (
            <div className="color-popover">
              <div className="color-popover-header">
                 <span className="color-popover-title">
                   {t("generate.color.popoverTitle", { model: modelInfo.label })}
                 </span>

                <button
                  type="button"
                  className="btn-mini"
                  onClick={() => setShowColorPicker(false)}
                  aria-label={t("app.close") || "Close"}
                >
                  <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <line x1="18" y1="6" x2="6" y2="18"/>
                    <line x1="6" y1="6" x2="18" y2="18"/>
                  </svg>
                </button>
              </div>
              <div className="color-swatch-grid">
                {HEX_PALETTE.map((c) => (
                  <button
                    key={c.hex}
                    type="button"
                    className="color-swatch-btn"
                    style={{ backgroundColor: c.hex, color: getContrastColor(c.hex) }}
                    onClick={() => insertIntoPrompt(c.hex)}
                    title={t("generate.color.swatchTitle", { name: t(c.key), hex: c.hex })}
                  >
                    {t(c.key)}
                  </button>
                ))}
              </div>
              <div className="custom-color-row">
                <input
                  type="color"
                  value={customHex}
                  onChange={(e) => setCustomHex(e.target.value.toUpperCase())}
                  title={t("generate.color.pickCustom")}
                />
                <input
                  type="text"
                  value={customHex}
                  onChange={(e) => setCustomHex(e.target.value.toUpperCase())}
                  placeholder={t("generate.color.hexPlaceholder")}
                  maxLength={7}
                  className="hex-input"
                />
                <button
                  type="button"
                  className="btn-mini btn-color-insert"
                  onClick={() => insertIntoPrompt(customHex)}
                >
                  {t("generate.color.insert", { hex: customHex.replace("#", "") })}
                </button>
              </div>
            </div>
          )}

          <textarea
            ref={promptRef}
            value={prompt}
            onChange={handlePromptChange}
            onPaste={(event) => {
              const item = Array.from(event.clipboardData?.items || []).find(
                (clipboardItem) => clipboardItem.kind === "file" && clipboardItem.type.startsWith("image/")
              );
              if (!item) return;
              const image = item.getAsFile();
              if (!image) return;
              event.preventDefault();
              if (!supportsRef) {
                setError(t("generate.error.refNotSupported", { model: modelInfo.label }));
                return;
              }
              const extension = image.type === "image/jpeg" ? "jpg"
                : image.type === "image/webp" ? "webp"
                  : "png";
              uploadImageFiles([
                new File([image], `pasted-${Date.now()}.${extension}`, { type: image.type }),
              ]);
            }}
            // The prompt box is the deepest drop target, and a drop is only accepted
            // if `dragover` is cancelled *there*. Cancelling it on the form alone was
            // not enough: WebKit treated the textarea as an editable and inserted the
            // dragged URL as literal text instead of firing a drop event at all.
            onDragOver={(e) => {
              e.preventDefault();
              if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
            }}
            onDrop={(e) => e.preventDefault()}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault();
                const submitter = e.currentTarget.form?.querySelector(".generate-btn[type='submit']");
                if (submitter && !submitter.disabled) submitter.form.requestSubmit(submitter);
              }
            }}
            placeholder={
              modelInfo?.task === "layer-decompose"
                ? t("params.layerPrompt.placeholder")
                : spatialBoxes.length > 0
                  ? (t("generate.prompt.placeholderSpatialBoxes") || "Optional: Global prompt (Studio Canvas boxes will be auto-composed)...")
                  : t("generate.prompt.placeholder")
            }
            // 12 rows: the prompt is the primary input of the form and the
            // spatial layout with auto-composed boxes needs the height.
            rows={12}
            required={spatialBoxes.length === 0 && modelInfo?.task !== "layer-decompose"}
          />

          {/* Box ↔ prompt association without a second text layer: one colored
              chip per box (same palette as its canvas outline), click focuses
              the box in the studio canvas. */}
          {spatialBoxes.length > 0 && (
            <div className="prompt-box-legend" role="list" aria-label={t("generate.prompt.boxLegend") || "Box colors"}>
              {spatialBoxes.map((b, i) => (
                <button
                  key={b.uid || b.id || i}
                  type="button"
                  role="listitem"
                  className="prompt-box-chip"
                  style={{ "--hl-color": boxColor(i) }}
                  onClick={() => setActiveBoxId(b.uid || b.id)}
                  title={b.desc || ""}
                >
                  <span className="prompt-box-chip-swatch" aria-hidden="true" />
                  #{i + 1} {b.id}
                </button>
              ))}
            </div>
          )}

          {detectedColors.length > 0 && (
            <div className="active-hex-bar">
              <span className="active-hex-label">{t("generate.hexBar.label")}</span>
              <div className="active-hex-list">
                {detectedColors.map((hex) => (
                   <button
                     key={hex}
                     type="button"
                     className="active-hex-badge"
                     style={{ backgroundColor: hex, color: getContrastColor(hex) }}
                     title={t("generate.hexBar.removeTitle", { hex })}
                     aria-label={t("generate.hexBar.removeTitle", { hex })}
                     onClick={() => removeColorFromPrompt(hex)}
                   >
                     {hex} <span className="badge-remove">✕</span>
                   </button>

                ))}
              </div>
            </div>
          )}
          <div className="preset-row model-card">
            <div className="model-select-group">
              <ModelSelect
                ariaLabel={t("generate.model.ariaLabel")}
                models={models.filter((m) => !m.is_utility)}
                value={model}
                onChange={switchModel}
                loading={modelsLoading}
                isReady={isModelRunnable}
              />
              {canGenerate && (
                <span className="model-status-pill ready">
                  <span className="status-dot" aria-hidden="true" />
                  {t("app.ready") || "Ready"}
                </span>
              )}
              <RamFitBadge model={modelInfo} ramGb={ramGb} />
              {(modelInfo?.has_custom_dimensions || Boolean(appSettings?.model_defaults?.[modelInfo?.id]?.width || appSettings?.model_defaults?.[modelInfo?.id]?.steps)) && (
                <span className="model-custom-pill" title={t("settings.defaults.customBadge") || "Custom"}>
                  {t("settings.defaults.customBadge") || "Custom"}
                </span>
              )}
                {modelsError && !modelsNeedApiKey && (
                  <p className="error" role="alert">
                    {modelsError.message || String(modelsError)}{" "}
                    <button type="button" className="btn-mini" onClick={refreshModels}>
                      {t("app.retry")}
                    </button>
                  </p>
                )}
               {modelInfo?.civitai_version_id && (

                <a
                  href={civitaiModelUrl(modelInfo.civitai_model_id, modelInfo.civitai_version_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="civitai-badge model-civitai-badge"
                  title={t("generate.civitai.title", {
                    modelId: modelInfo.civitai_model_id || "",
                    versionId: modelInfo.civitai_version_id,
                  })}
                >
                  {t("generate.civitai.badge", { versionId: modelInfo.civitai_version_id })}
                </a>
              )}
            </div>
            {!canGenerate && !isActiveModelDownload(downloads?.byModelId.get(modelInfo.id)) && (
              <ModelInstaller
                modelInfo={modelInfo}
                onInstalled={refreshModels}
              />
            )}
          </div>
          <PersistentDownloadProgress models={models} />
          <SizeSelector
            width={width}
            setWidth={setWidth}
            height={height}
            setHeight={setHeight}
            maxPixels={maxPixels}
            modelInfo={modelInfo}
          />

          <GenerationParams
            modelInfo={modelInfo}
            width={width}
            setWidth={setWidth}
            height={height}
            setHeight={setHeight}
            steps={steps}
            setSteps={setUserSteps}
            allowExtendedSteps={allowExtendedSteps}
            setAllowExtendedSteps={setAllowExtendedSteps}
            guidance={guidance}
            setGuidance={setGuidance}
            seed={seed}
            setSeed={setSeed}
            seedError={seedValidationError}
            batch={batch}
            setBatch={setBatch}
            negativePrompt={negativePrompt}
            setNegativePrompt={setNegativePrompt}
            sampler={sampler}
            setSampler={setSampler}
            mossDistill={mossDistill}
            setMossDistill={setMossDistill}
            cacheInterval={cacheInterval}
            setCacheInterval={setCacheInterval}
            clipSkip={clipSkip}
            setClipSkip={setClipSkip}
             supportsRef={supportsRef}
             supportsMultiRef={supportsMultiRef}
             maxReferenceImages={maxRefImages}
             refImages={refImages}

            refStrength={refStrength}
            setRefStrength={setRefStrength}
            pickRefImages={pickRefImages}
            removeRefImage={removeRefImage}
            insertIntoPrompt={insertIntoPrompt}
            supportsControlnet={supportsControlnet}
            controlImage={controlImage}
            setControlImage={setControlImage}
            pickControlImage={pickControlImage}
            controlnetStrength={controlnetStrength}
            setControlnetStrength={setControlnetStrength}
            maxPixels={maxPixels}
            setMaxPixels={setMaxPixels}
            isPaintingMask={isPaintingMask}
            onTogglePaintMask={() => setIsPaintingMask((prev) => !prev)}
            hasMask={Boolean(paintedMaskData)}
            onClearMask={() => setPaintedMaskData(null)}
            allowDownloads={allowDownloads}
            setAllowDownloads={setAllowDownloads}
            magicPrompt={magicPrompt}
            setMagicPrompt={handleMagicPromptToggle}
            litecaEnabled={litecaEnabled}
            ramGb={ramGb}
            transparentPng={transparentPng}
            setTransparentPng={setTransparentPng}
            numLayers={numLayers}
            setNumLayers={setNumLayers}
            mossfetVae={mossfetVae}
            setMossfetVae={setMossfetVae}
            unlockReferenceCap={unlockReferenceCap}
            setUnlockReferenceCap={setUnlockReferenceCap}
            canUnlockRefCap={canUnlockRefCap}
            rawMaxRefImages={rawMaxRefImages}
            cappedMaxRefImages={cappedMaxRefImages}
          />
      {modelInfo.supports_loras && modelInfo.lora_format ? (
        <details
          className={`advanced-settings lora-disclosure${effectiveLoras.length ? " has-active" : ""}`}
          open={effectiveLoras.length > 0}
        >
          <summary className="advanced-settings-summary">
            <span className="advanced-settings-chevron" aria-hidden="true" />
            {t("lora.disclosureLabel")}
            {effectiveLoras.length > 0 && (
              <span className="lora-disclosure-count">{effectiveLoras.length}</span>
            )}
          </summary>
          <div className="advanced-settings-body lora-disclosure-body">
            {Object.keys(loraIncompatible).length > 0 && (
              <div className="lora-compat-warning" role="alert">
                <strong className="lora-compat-title">
                  {t(Object.keys(loraIncompatible).length === 1
                    ? "generate.error.loraIncompatibleTitleOne"
                    : "generate.error.loraIncompatibleTitleMany", {
                    count: Object.keys(loraIncompatible).length,
                  })}
                </strong>
                <ul className="lora-compat-list">
                  {Object.entries(loraIncompatible).map(([name, message]) => (
                    <li key={name}>
                      <span className="lora-compat-name">{name}</span>
                      <span className="lora-compat-detail">{message}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
        <LoraManagerDrawer
          loras={effectiveLoras}
          setLoras={setLoras}
            loraRegistry={loraRegistry}
            setLoraRegistry={setLoraRegistry}
            onRegistryRefresh={refreshLoraRegistry}
           modelInfo={modelInfo}

          engineBase={engineBase}
          compatibleLoras={compatibleLoras}
          showCompatibility={showLoraBadges}
          verdicts={loraVerdicts}
          onSwitchToLoraModel={switchToLoraModel}
          onFeedback={(fb) => {
            if (fb?.type === "error") setError(fb.text);
          }}
        >
          <details className="lora-add">
            <summary>{t("generate.lora.summary")}</summary>
            <UniversalDownloader
               engineBase={engineBase}
               onLoraDownloaded={refreshLoraRegistry}

              onSwitchModel={(base) => switchToLoraModel(base)}
            />
            <div className="lora-divider"><span>{t("generate.lora.orRegisterLocal")}</span></div>
            <div className="lora-add-row">
              <input
                placeholder={t("generate.lora.namePlaceholder")}
                value={newLora.name}
                onChange={(e) => setNewLora({ ...newLora, name: e.target.value })}
              />
              <div className="path-picker-row lora-path-picker">
                <input
                  placeholder={t("generate.lora.pathPlaceholder")}
                  value={newLora.path}
                  onChange={(e) => setNewLora({ ...newLora, path: e.target.value })}
                />
                <button
                  type="button"
                  className="btn-mini path-picker-btn"
                  onClick={handleBrowseLora}
                  title={t("app.browse")}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                  </svg>
                  {t("app.browse")}
                </button>
              </div>
              <button type="button" onClick={saveNewLora} disabled={savingLora}>
                {t(savingLora ? "generate.lora.saveBtnBusy" : "generate.lora.saveBtnIdle")}
              </button>
            </div>
            <div className="lora-add-row">
              <label className="file-label">
                {t("generate.lora.uploadLabel")}
                <input
                  type="file"
                  accept=".safetensors"
                  onChange={(e) => uploadLoraFile(e.target.files[0])}
                  disabled={savingLora}
                />
              </label>
            </div>
            {uploadProgress && <p className="hint">{uploadProgress}</p>}
            <p className="hint">
              {t("generate.lora.formatHint", { format: modelInfo.lora_format })}
            </p>
          </details>
        </LoraManagerDrawer>
          </div>
        </details>
      ) : (
        <p className="hint">{t("generate.lora.unavailableHint", { model: modelInfo.label })}</p>
      )}

      <div className="generate-btn-row generate-btn-row-primary">
        <button
          type="submit"
          className={`generate-btn ${paintedMaskData && refImages.length > 0 ? "is-masked-armed" : ""}${!busy && !canGenerate ? " is-blocked" : ""}`}
          disabled={generationPostInFlight || modelsLoading || Boolean(modelsError) || !model || (busy && !dirty) || !canGenerate}
          title={
            !canGenerate
              ? t("generate.btn.downloadFirstTitle")
              : paintedMaskData && refImages.length > 0
                ? t("generate.btn.generateMasked")
                : busy
                  ? undefined
                  : t("generate.btn.shortcutTitle")
          }
        >
          {!busy && !canGenerate && !modelsLoading
            ? t("generate.btn.downloadFirstTitle")
            : isRmbgRunning && !busy
            ? t("generate.btn.queueWithNewParams")
            : busy
              ? dirty
                ? t("generate.btn.queueWithNewParams")
                : status === "queued"
                ? t("generate.btn.queued")
                : jobPhase === "downloading"
                  ? t("generate.btn.downloadingModel")
                  : jobPhase === "loading_model"
                    ? t("generate.btn.loadingMemory")
                    : jobPhase === "compiling"
                      ? t("generate.btn.compilingShaders")
                      : jobPhase === "saving"
                        ? t("generate.btn.finalizingImage")
                        : t("generate.btn.generating")
            : paintedMaskData && refImages.length > 0
              ? (
                <span className="generate-btn-masked-content">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className="generate-btn-mask-icon">
                    <path d="M18.375 2.625a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4Z"/>
                  </svg>
                  <span>{t("generate.btn.generateMasked")}</span>
                  <span className="generate-btn-masked-badge">Inpaint</span>
                </span>
              )
              : t("generate.btn.generate")}
        </button>
        {busy && (
          <button
            type="button"
            className="cancel-action-btn"
            title={t("generate.btn.cancelTitle")}
            onClick={async () => {
              await cancelJob();
            }}
          >
            {t("generate.btn.cancel")}
          </button>
        )}
      </div>

      {busy && progress && progress.steps > 0 && (
        <div className="progress-box">
          <p className="hint">
            {progress.batch > 1 && (
              <>{t("generate.progress.batchSaved", {
                index: progress.saved_index ?? Math.floor(progress.step / progress.steps) + 1,
                batch: progress.batch,
              })} </>
            )}
            {t("generate.progress.stepElapsed", { step: progress.step, steps: progress.steps })}{" "}
            {fmt(progress.elapsed)}
            {progress.eta_seconds != null && (
              <>{t("generate.progress.eta", { eta: fmt(progress.eta_seconds) })}</>
            )}
          </p>
        </div>
      )}
      {/* ResultCanvas's CanvasProgressOverlay is always mounted alongside the form and
          already displays live phase/step status & jobPhaseDetail during active generation;
          suppress the duplicate form-bottom stage hint unless queued so the same stage
          line is not shown twice on screen at once. */}
      {busy && !progress && status === "queued" && (
        <p className="hint">
          {jobPhaseDetail ||
            (jobPhase === "downloading"
              ? t("generate.progress.phaseDownloading")
              : jobPhase === "loading_model"
                ? t("generate.progress.phaseLoadingMemory")
                : jobPhase === "compiling"
                  ? t("generate.progress.phaseCompiling")
                  : t("generate.progress.phasePreparing"))}
        </p>
      )}
      <GenerationStack />
       {enhanceFeedback && (
         <p
           className={`civitai-feedback ${enhanceFeedback.type}`}
           role={enhanceFeedback.type === "error" ? "alert" : "status"}
         >
           {enhanceFeedback.text}
         </p>
       )}
       {enhanceSuggestion != null && (
         <div className="civitai-feedback info enhance-suggestion" role="status">
           <span>{t("generate.enhanceFeedback.suggestionReady")}</span>
           <button type="button" className="btn-mini" onClick={applyEnhancementSuggestion}>
             {t("generate.enhanceFeedback.applySuggestion")}
           </button>
           <button type="button" className="btn-mini" onClick={dismissEnhancementSuggestion}>
             {t("generate.enhanceFeedback.dismissSuggestion")}
           </button>
         </div>
       )}
       {preEnhancePrompt != null && preEnhancePrompt !== prompt && (
         <div className="enhance-revert">
           <span className="enhance-revert-label">
             {t("generate.enhanceFeedback.originalLabel")}
           </span>
           <span className="enhance-revert-original">{preEnhancePrompt}</span>
           <button
             type="button"
             className="action-btn"
             onClick={revertEnhancedPrompt}
           >
             {t("generate.enhanceFeedback.revert")}
           </button>
         </div>
       )}

       </form>

      </div>

      <Dialog
        open={showSwitchDialog}
        onClose={() => setShowSwitchDialog(false)}
        bodyClassName="modal-body switch-dialog"
        ariaLabelledBy="switch-dialog-title"
        ariaDescribedBy="switch-dialog-description"
      >
        {switchError && (
          <p className="error" role="alert">
            {switchError}
          </p>
        )}
        <h3 id="switch-dialog-title">{t("generate.switchDialog.title")}</h3>
        <p id="switch-dialog-description">
          {t("generate.switchDialog.body")}
        </p>
        <div className="detail-actions">
          <button type="button" onClick={queueNext}>{t("generate.switchDialog.queueBtn")}</button>
          <button type="button" onClick={stopAndSwitch}>{t("generate.switchDialog.switchBtn")}</button>
          <button type="button" onClick={() => setShowSwitchDialog(false)}>
            {t("generate.switchDialog.cancelBtn")}
          </button>
        </div>
      </Dialog>

      <Dialog
        open={refLimitItem != null}
        onClose={() => setRefLimitItem(null)}
        bodyClassName="modal-body switch-dialog"
        ariaLabelledBy="ref-limit-title"
        ariaDescribedBy="ref-limit-description"
      >
        <h3 id="ref-limit-title">{t("generate.refLimit.title", { max: maxRefImages })}</h3>
        <p id="ref-limit-description">
          {t("generate.refLimit.body", { max: maxRefImages })}
        </p>
        <div className="detail-actions">
          <button type="button" onClick={confirmRefLimitReplace}>{t("generate.refLimit.yesBtn")}</button>
          <button type="button" onClick={() => setRefLimitItem(null)}>
            {t("generate.refLimit.noBtn")}
          </button>
        </div>
      </Dialog>

      <Dialog
        open={showEnhanceWarning}
        onClose={() => setShowEnhanceWarning(false)}
        bodyClassName="modal-body switch-dialog"
        ariaLabelledBy="enhance-warning-title"
        ariaDescribedBy="enhance-warning-description"
      >
        <h3 id="enhance-warning-title">
          {t(engineLoading ? "generate.enhanceWarning.titleLoading" : "generate.enhanceWarning.titleGenerating")}
        </h3>
        <p id="enhance-warning-description">
          {t(engineLoading
            ? "generate.enhanceWarning.leadLoading"
            : "generate.enhanceWarning.leadGenerating")}{" "}
          {t("generate.enhanceWarning.body")}
        </p>
        <div className="detail-actions">
          <button
            type="button"
            onClick={() => {
              setShowEnhanceWarning(false);
              runEnhancePrompt();
            }}
          >
            {t("generate.enhanceWarning.confirmBtn")}
          </button>
          <button type="button" onClick={() => setShowEnhanceWarning(false)}>
            {t("generate.enhanceWarning.cancelBtn")}
          </button>
        </div>
      </Dialog>

      <div className="studio-canvas-pane">
        <ResultCanvas
          emptyState={showWelcome ? (
            <FirstRunWelcome
              models={models}
              ramGb={ramGb}
              onInstalled={async (id) => {
                await refreshModels();
                switchModel(id);
              }}
            />
          ) : null}
          currentImage={currentResult}
          onSetCurrentImage={setCurrentResult}
          busy={busy}
          progress={progress}
          phase={jobPhase}
          phaseDetail={jobPhaseDetail}
          batchImages={batchResults}
          generatingPrompt={busy
            ? (generatingPrompt
              || (prompt.length > 160 ? `${prompt.slice(0, 160)}…` : prompt))
            : null}
           canSetReference={supportsRef}
           maxReferenceImages={maxRefImages}
           onSetReferenceImage={(ref) => {
             addRefImage({
               id: randomId(),
               path: ref.path,
               preview: ref.preview,
               name: ref.path.split("/").pop(),
             });
           }}
           onReuse={hydrateRequest}
           onVariation={handleVariation}
           onFillImage={(img) => setFillTarget(img)}
           onDeleteImage={(deletedId) => {
             setBatchResults?.((prev) => (Array.isArray(prev) ? prev.filter((img) => img.id !== deletedId) : []));
             onImageDeleted?.(deletedId);
           }}
           supportsBoundingBox={Boolean(modelInfo?.supports_bounding_box)}
           supportsPaintedMask={Boolean(modelInfo?.supports_painted_mask)}
           spatialBoxes={spatialBoxes}
           onSetSpatialBoxes={setSpatialBoxes}
           activeBoxId={activeBoxId}
           onSetActiveBoxId={setActiveBoxId}
           onCommitBoxes={handleCommitSpatialBoxes}
           referenceImageUrl={refImages?.[0]?.preview || (refImages?.[0]?.path ? referencePreview(refImages[0].path) : null)}
           onUploadRefFiles={uploadImageFiles}
           onClearReference={() => removeRefImage(0)}
           aspectRatioWidth={Number(width) || 768}
           aspectRatioHeight={Number(height) || 512}
           isPaintingMask={isPaintingMask}
           onSetIsPaintingMask={setIsPaintingMask}
           paintedMaskData={paintedMaskData}
           onSetPaintedMaskData={setPaintedMaskData}
        />
        {/* Portaled like the gallery instance: inline in this form, the fixed dialog
            sits in the form's stacking context and the sticky main Generate button
            (z-index 40) bleeds through and can be clicked instead of "Fill this area". */}
        {fillTarget && createPortal(
          <FillBrush
            image={fillTarget}
            imageUrl={fillTarget.preview || `${API_BASE}/api/images/${fillTarget.id}/file`}
            onClose={() => setFillTarget(null)}
            onComplete={(result) => {
              setBatchResults?.((prev) => (Array.isArray(prev) ? [result, ...prev] : [result]));
              onGenerated?.(result);
            }}
          />,
          document.body,
        )}
      </div>
    </div>
  );
}
