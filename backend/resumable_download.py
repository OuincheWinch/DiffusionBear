import errno
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse
from uuid import uuid4

from huggingface_hub import get_hf_file_metadata, hf_hub_url
from huggingface_hub._local_folder import read_download_metadata
from huggingface_hub.file_download import http_get, repo_folder_name
from huggingface_hub.utils import WeakFileLock, build_hf_headers, get_session

STAGING_ROOT_NAME = ".download-staging"
_LFS_ETAG_PATTERN = re.compile(r"[0-9a-f]{64}")
_CHECKSUM_CHUNK_SIZE = 8 * 1024 * 1024
_DISK_RESERVE_BYTES = 256 * 1024 * 1024

# Parallel HTTP range download. Xet stays disabled (HF_HUB_DISABLE_XET=1 in main.py:
# it deadlocked, see d4a73900), and a single CDN connection measures 0.6-0.9 MB/s
# where parallel range requests saturate the link, so large LFS files are fetched
# in 32 MiB blocks over several connections instead.
_PARALLEL_MIN_SIZE = 64 * 1024 * 1024
PARALLEL_BLOCK_SIZE = 32 * 1024 * 1024
_PARALLEL_RETRIES = 5
_PARALLEL_READ_CHUNK = 1024 * 1024


def parallel_connections() -> int:
    try:
        n = int(os.environ.get("DIFFUSIONBEAR_HF_DOWNLOAD_CONNECTIONS", "8") or "8")
    except ValueError:
        n = 8
    return max(1, min(16, n))


class _RangeUnsupported(Exception):
    """The server answered 200 or ignored the Range header: parallel cannot proceed."""


class _SignedUrlExpired(Exception):
    """A worker hit 401/403/410: the shared signed CDN URL needs re-resolution."""


def _chunks_state_path(staging: Path, etag: str) -> Path:
    return staging / f"{etag}.chunks"


def _read_chunks_state(path: Path) -> set[int]:
    try:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return {int(i) for i in data}
    except (OSError, ValueError, TypeError):
        pass

    return set()


def _write_chunks_state(path: Path, done: set[int]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sorted(done)))
    os.replace(tmp, path)


def _asset_dir() -> Path:
    import generator

    return Path(generator.ASSET_DIR)


def staging_dir(repo: str) -> Path:
    return _asset_dir() / STAGING_ROOT_NAME / repo.replace("/", "--")


def staged_bytes(staging: Path) -> int:
    total = 0
    try:
        entries = Path(staging).iterdir()
        for path in entries:
            if path.suffix not in {".partial", ".ready"} or not path.is_file():
                continue
            try:
                stat = path.stat()
                if path.suffix == ".partial":
                    # Parallel partials are preallocated sparse files: credit the
                    # allocated blocks, not the logical length, or the model-wide
                    # disk check would treat unwritten holes as downloaded bytes.
                    blocks = getattr(stat, "st_blocks", None)
                    total += min(blocks * 512, stat.st_size) if blocks is not None else stat.st_size
                else:
                    total += stat.st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


def _cache_blob_path(repo: str, etag: str) -> Path:
    from huggingface_hub import constants

    return (
        Path(constants.HF_HUB_CACHE)
        / repo_folder_name(repo_id=repo, repo_type="model")
        / "blobs"
        / etag
    )


def _progress_context(tqdm_class, *, size, initial, displayed_filename):
    """One tqdm instance shared by every worker thread, or a null shim.

    update() is always called under the progress lock in _http_get_parallel, because
    tqdm instances are not thread-safe.
    """
    import contextlib

    if tqdm_class is None:
        @contextlib.contextmanager
        def _null():
            class _P:
                def update(self, _n):
                    return None

            yield _P()

        return _null()
    desc = displayed_filename or "download"
    if len(desc) > 40:
        desc = f"(\u2026){desc[-40:]}"
    return tqdm_class(
        desc=desc,
        total=size,
        initial=initial,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    )


def _http_get_parallel(
    *,
    hf_url: str,
    location: str,
    path: Path,
    size: int,
    headers: dict,
    token: str | None,
    connections: int,
    tqdm_class,
    cancel_event,
    on_resume_bytes: Callable[[int], None],
    displayed_filename: str,
    chunks_path: Path,
) -> None:
    """Download `size` bytes to `path` in 32 MiB blocks over `connections` threads.

    Block completion is persisted in `chunks_path` after every block (atomic
    tmp + os.replace), so an interrupted download restarts only the missing blocks.
    Raises _RangeUnsupported when the server does not honour Range requests.
    """
    block = PARALLEL_BLOCK_SIZE
    n_blocks = (size + block - 1) // block
    done = _read_chunks_state(chunks_path)
    legacy_bytes = path.stat().st_size if path.is_file() else 0
    if legacy_bytes == size and not chunks_path.exists():
        # An exact-length partial with no state file is an abandoned parallel
        # preallocation, not a byte prefix: its holes are zeros, so nothing is done.
        # (A genuine single-connection partial only reaches full length in the narrow
        # window between the last write and the rename, and re-downloading is correct
        # there too -- marking everything done would fail the checksum over holes.)
        legacy_bytes = 0
    if legacy_bytes and not done:
        # Legacy .partial from the single-connection era: every block entirely
        # inside [0, legacy_bytes) is genuinely on disk. The straddling block is
        # re-downloaded whole, which matches the old byte-prefix resume semantics.
        full_blocks = legacy_bytes // block
        done = {i for i in range(n_blocks) if i < full_blocks}
        if done:
            _write_chunks_state(chunks_path, done)

    def _block_length(index: int) -> int:
        start = index * block
        return min(block, size - start)

    done = {i for i in done if 0 <= i < n_blocks}
    done_bytes = sum(_block_length(i) for i in done)
    on_resume_bytes(done_bytes)

    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        # Preallocate: blocks write at their own offset with pwrite, so the file must
        # be full length before the workers start.
        os.ftruncate(fd, size)

        state = {
            "location": location,
            "reresolutions": 0,
            "error": None,
            "range_unsupported": False,
        }
        state_lock = threading.Lock()
        progress_lock = threading.Lock()
        remaining = deque(i for i in range(n_blocks) if i not in done)
        session = get_session()
        timeout = session.timeout if hasattr(session, "timeout") else None
        try:
            import httpx2 as _httpx  # vendored pinned huggingface_hub uses httpx2

            explicit_timeout = _httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0)
        except Exception:
            try:
                import httpx as _httpx

                explicit_timeout = _httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0)
            except Exception:
                explicit_timeout = timeout or 60.0

        def reresolve_location(failed_url: str) -> None:
            # Signed CDN URLs expire mid-download, possibly more than once on slow
            # links. Re-resolve only when the failed URL is still the shared one: if
            # another thread already refreshed it, the caller simply retries with the
            # new location. Capped at 10 per file so a permanently rejected URL fails
            # loudly instead of looping. Caller must hold state_lock.
            if state["location"] != failed_url:
                return
            state["reresolutions"] += 1
            if state["reresolutions"] > 10:
                raise OSError(
                    "signed CDN URL re-resolved 10 times and still rejected "
                    f"(HTTP 401/403/410) for {displayed_filename or hf_url}"
                )
            metadata = get_hf_file_metadata(hf_url, token=token, retry_on_errors=True)
            state["location"] = str(getattr(metadata, "location", "") or state["location"])

        def download_block(index: int, progress) -> None:
            start = index * block
            end = start + _block_length(index) - 1
            length = end - start + 1
            last_exc: Exception | None = None
            attempt = 0
            while True:
                if cancel_event.is_set():
                    import civitai_service

                    raise civitai_service.DownloadCancelled("Download cancelled by user")
                with state_lock:
                    url = state["location"]
                request_headers = dict(headers)
                request_headers["Range"] = f"bytes={start}-{end}"
                # Bytes counted toward progress in the current attempt. A failed
                # attempt re-downloads the block from scratch, so its partial bytes
                # must be subtracted again or the total overshoots `size` (>100% UI).
                attempt_bytes = 0

                def rollback() -> None:
                    if not attempt_bytes:
                        return
                    try:
                        with progress_lock:
                            progress.update(-attempt_bytes)
                    except Exception:  # noqa: BLE001 - best-effort UI accuracy (e.g. cancel-raising tqdm)
                        pass

                try:
                    with session.stream(
                        "GET",
                        url,
                        headers=request_headers,
                        timeout=explicit_timeout,
                        follow_redirects=True,
                    ) as response:
                        if response.status_code in (401, 403, 410):
                            raise _SignedUrlExpired(url)
                        if response.status_code == 200:
                            raise _RangeUnsupported("server ignored the Range header")
                        if response.status_code != 206:
                            raise OSError(f"unexpected HTTP {response.status_code} on range request")
                        content_range = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range.strip())
                        if match is None or int(match.group(1)) != start or int(match.group(2)) != end:
                            raise OSError(f"incoherent Content-Range: {content_range!r}")
                        written = 0
                        for chunk in response.iter_bytes(_PARALLEL_READ_CHUNK):
                            if cancel_event.is_set():
                                import civitai_service

                                raise civitai_service.DownloadCancelled("Download cancelled by user")
                            if not chunk:
                                continue
                            view = memoryview(chunk)
                            while view:
                                # pwrite is not required to write the whole buffer:
                                # a short write (disk full, signal) must not be
                                # counted as written, or the block would be marked
                                # complete with a hole in it.
                                written_now = os.pwrite(fd, view, start + written)
                                if written_now <= 0:
                                    raise OSError(f"pwrite wrote {written_now} bytes on block {index}")
                                view = view[written_now:]
                                written += written_now
                            with progress_lock:
                                progress.update(len(chunk))
                            attempt_bytes += len(chunk)
                        if written != length:
                            raise OSError(f"short read on block {index}: {written}/{length}")
                        return
                except _RangeUnsupported:
                    rollback()
                    raise
                except _SignedUrlExpired as exc:
                    rollback()
                    # Re-resolution (or picking up the URL another thread refreshed)
                    # is not a network failure of the block: it stays outside the
                    # _PARALLEL_RETRIES budget.
                    with state_lock:
                        reresolve_location(exc.args[0])
                    continue
                except Exception as exc:  # noqa: BLE001 - retried below, surfaced after retries
                    rollback()
                    import civitai_service

                    if isinstance(exc, civitai_service.DownloadCancelled):
                        raise
                    last_exc = exc
                    attempt += 1
                    if attempt < _PARALLEL_RETRIES:
                        time.sleep(min(2 ** (attempt - 1), 8))
                    else:
                        break
            raise last_exc if last_exc is not None else OSError(f"block {index} failed")

        with _progress_context(
            tqdm_class,
            size=size,
            initial=done_bytes,
            displayed_filename=displayed_filename,
        ) as progress:

            def worker() -> None:
                while True:
                    if cancel_event.is_set():
                        return
                    with state_lock:
                        if state["error"] is not None or state["range_unsupported"]:
                            return
                        if not remaining:
                            return
                        index = remaining.popleft()
                    try:
                        download_block(index, progress)
                    except _RangeUnsupported:
                        with state_lock:
                            state["range_unsupported"] = True
                        return
                    except Exception as exc:  # noqa: BLE001 - reported to the caller thread
                        import civitai_service

                        if isinstance(exc, civitai_service.DownloadCancelled):
                            return
                        with state_lock:
                            if state["error"] is None:
                                state["error"] = exc
                        return
                    with state_lock:
                        done.add(index)
                        try:
                            _write_chunks_state(chunks_path, done)
                        except OSError as exc:
                            if state["error"] is None:
                                state["error"] = exc
                            return

            threads = [
                threading.Thread(target=worker, name=f"hf-range-{n}", daemon=True)
                for n in range(min(connections, max(1, len(remaining))))
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        if state["range_unsupported"]:
            raise _RangeUnsupported("server ignored the Range header")
        if state["error"] is not None:
            raise state["error"]
        if cancel_event.is_set():
            import civitai_service

            raise civitai_service.DownloadCancelled("Download cancelled by user")
        if len(done) != n_blocks:
            raise OSError(f"parallel download incomplete: {len(done)}/{n_blocks} blocks")
    finally:
        os.close(fd)


def prefetch_lfs_file(
    *,
    repo: str,
    filename: str,
    revision: str,
    token: str | None,
    staging: Path,
    local_dir: Path | None,
    tqdm_class,
    cancel_event,
    on_resume_bytes: Callable[[int], None],
    heartbeat: Callable[[str], None],
) -> tuple[Path, str] | None:
    hf_url = hf_hub_url(repo, filename, revision=revision)
    metadata = get_hf_file_metadata(
        hf_url,
        token=token,
        retry_on_errors=True,
    )
    etag = str(getattr(metadata, "etag", "") or "").strip('"').lower()
    size = getattr(metadata, "size", None)
    if _LFS_ETAG_PATTERN.fullmatch(etag) is None or size is None:
        return None
    size = int(size)

    staging = Path(staging)
    staging.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    with WeakFileLock(staging / f"{etag}.lock"):
        if local_dir is None:
            blob = _cache_blob_path(repo, etag)
            if blob.is_file() and blob.stat().st_size == size:
                return None
        else:
            local_dir = Path(local_dir)
            destination = local_dir / filename
            if destination.is_file() and destination.stat().st_size == size:
                local_metadata = read_download_metadata(local_dir, filename)
                if local_metadata is not None and local_metadata.etag == etag:
                    return None

        ready = staging / f"{etag}.ready"
        if ready.is_file() and ready.stat().st_size == size:
            on_resume_bytes(size)
            return ready, etag

        part = staging / f"{etag}.partial"
        resume = part.stat().st_size if part.is_file() else 0
        if resume > size:
            part.unlink()
            resume = 0

        headers = build_hf_headers(token=token)
        if urlparse(metadata.location).netloc != urlparse(hf_url).netloc:
            headers.pop("authorization", None)

        chunks_path = _chunks_state_path(staging, etag)
        connections = parallel_connections()
        use_parallel = connections > 1 and size >= _PARALLEL_MIN_SIZE
        if use_parallel:
            # Chunked resume computes its own resume bytes from the state file.
            pass
        else:
            if chunks_path.exists():
                # Migrating from a parallel attempt to the single-connection path: the
                # .partial is preallocated to full size with holes wherever a block is
                # missing, so byte-prefix resume is only sound up to the contiguous
                # run of completed blocks. Truncate there and drop the state file.
                done_blocks = _read_chunks_state(chunks_path)
                contiguous = 0
                while contiguous in done_blocks:
                    contiguous += 1
                prefix_bytes = min(contiguous * PARALLEL_BLOCK_SIZE, size)
                if part.is_file() and part.stat().st_size > prefix_bytes:
                    with part.open("r+b") as stream:
                        stream.truncate(prefix_bytes)
                resume = prefix_bytes if part.is_file() else 0
                chunks_path.unlink(missing_ok=True)

        # Account by allocated blocks, not logical size: a preallocated parallel
        # .partial is sparse, and its holes still have to be backed by real disk as
        # the blocks download. Counting st_size would let a retry start with far
        # less free space than the remaining payload needs.
        allocated = 0
        if part.is_file():
            try:
                blocks = getattr(part.stat(), "st_blocks", None)
                # st_blocks is 0 for a fully sparse preallocation, which is exactly
                # the case that must not fall back to the logical size.
                allocated = min(blocks * 512, size) if blocks is not None else resume
            except OSError:
                allocated = resume
        required = size - allocated + _DISK_RESERVE_BYTES
        if shutil.disk_usage(staging).free < required:
            raise OSError(errno.ENOSPC, "No space left on device")

        if use_parallel:
            try:
                _http_get_parallel(
                    hf_url=hf_url,
                    location=metadata.location,
                    path=part,
                    size=size,
                    headers=headers,
                    token=token,
                    connections=connections,
                    tqdm_class=tqdm_class,
                    cancel_event=cancel_event,
                    on_resume_bytes=on_resume_bytes,
                    displayed_filename=filename,
                    chunks_path=chunks_path,
                )
            except _RangeUnsupported:
                # The server does not honour Range: start over on one connection.
                part.unlink(missing_ok=True)
                chunks_path.unlink(missing_ok=True)
                use_parallel = False
                resume = 0

        if not use_parallel:
            on_resume_bytes(resume)
            with part.open("r+b" if part.exists() else "wb") as stream:
                stream.seek(0, os.SEEK_END)
                http_get(
                    metadata.location,
                    stream,
                    resume_size=resume,
                    headers=headers,
                    expected_size=size,
                    displayed_filename=filename,
                    tqdm_class=tqdm_class,
                )

        digest = hashlib.sha256()
        last_heartbeat = time.monotonic()
        with part.open("rb") as stream:
            while chunk := stream.read(_CHECKSUM_CHUNK_SIZE):
                if cancel_event.is_set():
                    import civitai_service

                    raise civitai_service.DownloadCancelled("Download cancelled by user")
                digest.update(chunk)
                now = time.monotonic()
                if now - last_heartbeat >= 1:
                    heartbeat(f"Verifying {filename}…")
                    last_heartbeat = now

        chunks_state = _chunks_state_path(staging, etag)
        if digest.hexdigest() != etag:
            part.unlink(missing_ok=True)
            chunks_state.unlink(missing_ok=True)
            raise ValueError(f"{filename} failed its checksum; Retry will download it again.")

        os.replace(part, ready)
        chunks_state.unlink(missing_ok=True)
        return ready, etag


def _copy_to_temp_and_replace(
    source: Path,
    destination: Path,
    keep_source: bool,
) -> None:
    try:
        for stale in destination.parent.glob(f".{destination.name}.*.tmp"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass
    temp = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, destination)
        if not keep_source:
            source.unlink()
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _move_staged_file(
    ready: Path,
    destination: Path,
    *,
    keep_source: bool = False,
) -> None:
    if keep_source:
        _copy_to_temp_and_replace(ready, destination, keep_source=True)
        return
    try:
        os.replace(ready, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        _copy_to_temp_and_replace(ready, destination, keep_source=False)


def place_staged_file(
    ready: Path,
    *,
    repo: str,
    filename: str,
    revision: str,
    etag: str,
    local_dir: Path | None,
    keep_ready: bool = False,
) -> Path:
    ready = Path(ready)
    if local_dir is not None:
        local_dir = Path(local_dir)
        destination = local_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        _move_staged_file(ready, destination, keep_source=keep_ready)
        from huggingface_hub._local_folder import write_download_metadata

        write_download_metadata(local_dir, filename, revision, etag)
        return destination

    blob = _cache_blob_path(repo, etag)
    blob.parent.mkdir(parents=True, exist_ok=True)
    ready_size = ready.stat().st_size
    if blob.is_file() and blob.stat().st_size == ready_size:
        if not keep_ready:
            ready.unlink(missing_ok=True)
    else:
        _move_staged_file(ready, blob, keep_source=keep_ready)
    return blob


def restage_placed_files(
    placed: list[tuple[Path, str]],
    staging: Path | None,
) -> None:
    if staging is None:
        return
    staging = Path(staging)
    try:
        staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        return

    seen_etags = set()
    for final_path, etag in placed:
        if etag in seen_etags:
            continue
        ready = staging / f"{etag}.ready"
        try:
            if ready.exists():
                seen_etags.add(etag)
                continue
            source = Path(final_path)
            if not source.is_file():
                continue
            _move_staged_file(source, ready)
            seen_etags.add(etag)
        except Exception:
            continue


def sweep_stale_staging(max_age_days: int = 14) -> None:
    root = _asset_dir() / STAGING_ROOT_NAME
    if not root.is_dir():
        return
    cutoff = time.time() - max_age_days * 24 * 60 * 60
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        newest_mtime = child.stat().st_mtime
        for item in child.rglob("*"):
            try:
                newest_mtime = max(newest_mtime, item.stat().st_mtime)
            except OSError:
                continue
        if newest_mtime < cutoff:
            shutil.rmtree(child, ignore_errors=True)
