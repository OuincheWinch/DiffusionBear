import { useSyncExternalStore } from "react";
import { api } from "../api.js";

const listeners = new Set();
const activeStatuses = new Set(["pending", "downloading", "copying"]);
const retainedFailures = new Map();
let installedModelIds = new Set();
let seenFailedTaskIds = new Set();
let snapshot = null;
let seenDone = new Set();
let inFlight = null;
let timer = null;

export function isActiveModelDownload(task) {
  return activeStatuses.has(task?.status);
}

export function getModelDownloads() {
  return snapshot;
}

function publish(next) {
  snapshot = next;
  for (const listener of listeners) listener();
}

export function syncInstalledModelDownloads(models) {
  installedModelIds = new Set(
    models.filter((m) => m?.installed === true && !m.krea_needs_upgrade).map((m) => m.id),
  );
  if (!snapshot) return;
  let byModelId;
  for (const id of installedModelIds) {
    retainedFailures.delete(id);
    if (snapshot.byModelId.get(id)?.status === "error") {
      byModelId ??= new Map(snapshot.byModelId);
      byModelId.delete(id);
    }
  }
  if (byModelId) publish({ ...snapshot, byModelId });
}

function poll() {
  if (inFlight) return inFlight;
  clearTimeout(timer);
  inFlight = api("/api/models/downloads").then((tasks) => {
    if (!Array.isArray(tasks)) return;
    const active = [];
    const byModelId = new Map();
    const done = new Set();
    // The API returns newest first; an active task supersedes an older result.
    for (const task of tasks) {
      const previous = byModelId.get(task.model_id);
      if (!previous || (isActiveModelDownload(task) && !isActiveModelDownload(previous))) {
        byModelId.set(task.model_id, task);
      }
      if (isActiveModelDownload(task)) active.push(task);
      if (task.status === "done") done.add(task.id);
    }
    for (const [id, task] of byModelId) {
      const retained = retainedFailures.get(id);
      if (retained && task.started_at < retained.started_at && !isActiveModelDownload(task)) {
        byModelId.set(id, retained);
        continue;
      }
      if (task.status !== "error" || installedModelIds.has(id)) {
        retainedFailures.delete(id);
      } else if (!seenFailedTaskIds.has(task.id) || retained?.id === task.id) {
        retainedFailures.set(id, task);
      }
      if (task.status === "error" && retainedFailures.get(id)?.id !== task.id) {
        byModelId.delete(id);
      }
    }
    for (const [id, failure] of retainedFailures) {
      if (!byModelId.has(id)) byModelId.set(id, failure);
    }
    // Dismissed failures can still appear in the API until their tasks expire.
    seenFailedTaskIds = new Set(tasks.filter((task) => task.status === "error").map((task) => task.id));
    const hasNewDone = [...done].some((id) => !seenDone.has(id));
    seenDone = done;
    publish({ active, byModelId });
    if (hasNewDone) {
      globalThis.window?.dispatchEvent(new CustomEvent("mlx:models-changed", { detail: { reason: "download-complete" } }));
    }
  }).catch(() => {
    // Keep the last successful snapshot on a transient request failure.
  }).finally(() => {
    inFlight = null;
    if (listeners.size) timer = setTimeout(poll, snapshot?.active.length ? 1000 : 3500);
  });
  return inFlight;
}

export async function refreshModelDownloads() {
  // Do not reuse a poll that could have started before the mutation completed.
  if (inFlight) await inFlight;
  return poll();
}

export function subscribeModelDownloads(listener) {
  listeners.add(listener);
  if (listeners.size === 1) poll();
  return () => {
    listeners.delete(listener);
    if (!listeners.size) clearTimeout(timer);
  };
}

export function useModelDownloads() {
  return useSyncExternalStore(subscribeModelDownloads, getModelDownloads, () => null);
}
