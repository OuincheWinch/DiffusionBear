import { useEffect, useState } from "react";
import { api } from "../api";

const _listeners = new Set();
let _sharedStatus = null;
let _pollTimer = null;

function _emit(status) {
  _sharedStatus = status;
  for (const fn of _listeners) {
    fn(status);
  }
}

async function _pollOnce() {
  try {
    const res = await api("/api/images/vectorize/status");
    _emit(res);
    if (!res?.running && _pollTimer !== null) {
      clearInterval(_pollTimer);
      _pollTimer = null;
    }
  } catch {
    // Ignore transient network errors while subprocess starts
  }
}

export function notifyVectorizeStarted() {
  _emit({
    running: true,
    phase: "preparing",
    detail: "Starting Unlimited-SVG...",
    step: 0,
    steps: 0,
    elapsed: 0,
  });
  if (_pollTimer === null) {
    _pollTimer = setInterval(_pollOnce, 800);
  }
}

export function notifyVectorizeFinished() {
  if (_pollTimer !== null) {
    clearInterval(_pollTimer);
    _pollTimer = null;
  }
  _emit({ running: false, phase: null, detail: null, step: 0, steps: 0, elapsed: 0 });
}

export async function stopVectorize() {
  try {
    await api("/api/images/vectorize/cancel", { method: "POST" });
  } finally {
    notifyVectorizeFinished();
  }
}

export function useVectorizeStatus() {
  const [status, setStatus] = useState(() => _sharedStatus);
  useEffect(() => {
    const fn = (s) => setStatus(s);
    _listeners.add(fn);
    return () => _listeners.delete(fn);
  }, []);
  return status;
}
