export function summarizeCancelledBatch(job, observedSavedCount = 0) {
  const partialCount = Array.isArray(job?.partial_results) ? job.partial_results.length : 0;
  const observedCount = Math.max(0, Math.floor(Number(observedSavedCount) || 0));
  const reportedSavedCount = Number(
    job?.last_saved?.index
    ?? job?.progress?.saved_index
    ?? (job?.progress?.saved_id ? 1 : 0),
  );
  const saved = Math.max(
    partialCount,
    observedCount,
    Number.isFinite(reportedSavedCount) ? Math.floor(reportedSavedCount) : 0,
  );
  if (saved === 0) return null;

  const requestedBatch = Number(job?.request?.batch ?? job?.progress?.batch ?? job?.last_saved?.batch);
  const total = Number.isFinite(requestedBatch) && requestedBatch > 0
    ? Math.floor(requestedBatch)
    : saved;

  return { saved, requeue: Math.max(0, total - saved) };
}
