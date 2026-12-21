# SPDX-License-Identifier: Apache-2.0

"""POSIX shared-memory helpers for colocated weight synchronization.

In colocated Actor + Inference setups (especially on Ascend NPU where HCCL
disallows two processes bound to the same physical device inside one process
group), Actor ranks export their FSDP-gathered parameters into node-local
shared memory (``/dev/shm`` by default) before offloading Actor weights, and
colocated inference workers map those local buffers and broadcast coalesced
buckets over an inference-only XCCL group.
"""

from __future__ import annotations

import json
import mmap
import os
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any

import torch

from areal.infra.platforms import current_platform

_DEFAULT_ALIGNMENT = 64


def align_offset(offset: int, alignment: int = _DEFAULT_ALIGNMENT) -> int:
    """Round ``offset`` up to a multiple of ``alignment`` (power of two)."""
    if alignment <= 1:
        return offset
    mask = alignment - 1
    return (offset + mask) & ~mask


def sanitize_device_id(device_id: str) -> str:
    """Make a physical device identifier safe for filenames."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(device_id).strip()) or "0"


def get_physical_device_id(local_rank: int) -> str:
    """Resolve the physical accelerator ID for ``local_rank`` in this process."""
    env_var = getattr(current_platform, "device_control_env_var", "")
    visible = os.environ.get(env_var, "") if env_var else ""
    if visible:
        devices = [d.strip() for d in visible.split(",") if d.strip()]
        if 0 <= local_rank < len(devices):
            return sanitize_device_id(devices[local_rank])
    return sanitize_device_id(str(local_rank))


def resolve_colocate_shm_root() -> str:
    """Return the node-local shared-memory root directory."""
    env_root = os.environ.get("AREAL_COLOCATE_SHM_DIR")
    if env_root:
        return env_root
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return tempfile.gettempdir()


def cleanup_colocate_shm_dir(sync_dir: str | None) -> None:
    """Best-effort cleanup of a colocated weight-sync shared-memory directory."""
    if not sync_dir:
        return
    try:
        shutil.rmtree(sync_dir, ignore_errors=True)
    except OSError:
        pass


def plan_balanced_param_owners(
    param_nbytes: list[int],
    world_size: int,
) -> list[int]:
    """Deterministically assign each parameter index to an owner rank.

    Uses greedy min-load assignment (largest-first tie-broken by original index
    would require sorting; here we assign largest parameters first so multi-GB
    embedding / lm_head tensors land on distinct ranks while preserving stable
    per-rank ordering).
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not param_nbytes:
        return []

    owners = [0] * len(param_nbytes)
    rank_loads = [0] * world_size
    # Sort indices by descending size (stable on index) so giant tensors such
    # as embed_tokens and lm_head are placed on separate ranks first.
    order = sorted(range(len(param_nbytes)), key=lambda i: (-param_nbytes[i], i))
    for idx in order:
        best_rank = min(range(world_size), key=lambda r: (rank_loads[r], r))
        owners[idx] = best_rank
        rank_loads[best_rank] += int(param_nbytes[idx])
    return owners


@dataclass(frozen=True)
class PackedChunk:
    """Contiguous byte span inside one shared-memory file covering >=1 params."""

    file_idx: int
    start_offset: int
    end_offset: int
    entries: list[dict[str, Any]]

    @property
    def nbytes(self) -> int:
        return self.end_offset - self.start_offset


def plan_packed_chunks(
    entries: list[dict[str, Any]],
    max_chunk_bytes: int,
) -> list[PackedChunk]:
    """Group parameter metadata entries into contiguous broadcast chunks.

    Each entry must contain ``file_idx``, ``offset``, and ``nbytes``. Entries
    from the same file are coalesced into contiguous byte spans up to
    ``max_chunk_bytes``. A single parameter larger than ``max_chunk_bytes`` is
    emitted as its own 1-entry chunk so large tensors (e.g. ``embed_tokens``)
    never stall or fail.
    """
    if max_chunk_bytes <= 0:
        raise ValueError(f"max_chunk_bytes must be positive, got {max_chunk_bytes}")
    if not entries:
        return []

    chunks: list[PackedChunk] = []
    cur_file_idx: int | None = None
    cur_start = 0
    cur_end = 0
    cur_entries: list[dict[str, Any]] = []

    def _flush() -> None:
        nonlocal cur_file_idx, cur_start, cur_end, cur_entries
        if cur_entries and cur_file_idx is not None:
            chunks.append(
                PackedChunk(
                    file_idx=cur_file_idx,
                    start_offset=cur_start,
                    end_offset=cur_end,
                    entries=cur_entries,
                )
            )
        cur_file_idx = None
        cur_start = 0
        cur_end = 0
        cur_entries = []

    for entry in entries:
        file_idx = int(entry.get("file_idx", 0))
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        end = offset + nbytes

        if cur_entries:
            same_file = file_idx == cur_file_idx
            new_span = end - cur_start
            if not same_file or new_span > max_chunk_bytes:
                _flush()

        if not cur_entries:
            cur_file_idx = file_idx
            cur_start = offset
            cur_end = end
            cur_entries = [entry]
            if cur_end - cur_start >= max_chunk_bytes:
                _flush()
        else:
            cur_end = max(cur_end, end)
            cur_entries.append(entry)

    _flush()
    return chunks


class ColocateShmWriter:
    """Packs one Actor rank's owned tensors into a node-local mmap file.

    When ``max_stage_bytes > 0``, non-CPU tensors are coalesced into a reusable
    device staging buffer and flushed in bulk to the mmap file (either on
    explicit :meth:`flush`, when the staging buffer fills, or during
    :meth:`finalize`). This prevents per-parameter synchronous D2H stalls from
    serializing distributed all-gathers across ranks.
    """

    def __init__(
        self,
        sync_dir: str,
        device_id: str,
        total_bytes: int,
        alignment: int = _DEFAULT_ALIGNMENT,
        max_stage_bytes: int = 0,
    ) -> None:
        self.sync_dir = sync_dir
        self.device_id = sanitize_device_id(device_id)
        self.total_bytes = int(total_bytes)
        self.alignment = alignment
        self.max_stage_bytes = max(0, int(max_stage_bytes))
        self.bin_path = os.path.join(sync_dir, f"dev_{self.device_id}.bin")
        self.meta_path = os.path.join(sync_dir, f"dev_{self.device_id}.json")
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._buf: torch.Tensor | None = None
        self._dev_stage: torch.Tensor | None = None
        self._stage_shm_start = 0
        self._stage_pos = 0
        self._offset = 0
        self._entries: list[dict[str, Any]] = []
        self._closed = False

        os.makedirs(sync_dir, exist_ok=True)
        if self.total_bytes > 0:
            self._fd = os.open(
                self.bin_path,
                os.O_CREAT | os.O_TRUNC | os.O_RDWR,
                0o600,
            )
            os.ftruncate(self._fd, self.total_bytes)
            self._mm = mmap.mmap(self._fd, self.total_bytes, access=mmap.ACCESS_WRITE)
            self._buf = torch.frombuffer(self._mm, dtype=torch.uint8)

    def flush(self) -> None:
        """Flush any device-staged bytes into the shared-memory mmap in one copy."""
        if self._dev_stage is None or self._stage_pos <= 0:
            return
        if self._buf is None:
            raise RuntimeError("ColocateShmWriter has no backing SHM buffer to flush.")
        start = self._stage_shm_start
        end = start + self._stage_pos
        self._buf[start:end].copy_(
            self._dev_stage[: self._stage_pos], non_blocking=False
        )
        self._stage_pos = 0
        self._stage_shm_start = align_offset(self._offset, self.alignment)

    def write(self, name: str, tensor: torch.Tensor) -> None:
        """Copy ``tensor`` into the next aligned shared-memory slice."""
        if self._closed:
            raise RuntimeError("ColocateShmWriter is already closed.")

        src = tensor.detach().contiguous()
        dtype_str = str(src.dtype).split("torch.")[-1]
        shape = list(src.shape)
        nbytes = src.numel() * src.element_size()

        offset = align_offset(self._offset, self.alignment)
        if nbytes > 0:
            if self._buf is None or offset + nbytes > self.total_bytes:
                raise ValueError(
                    f"ColocateShmWriter overflow for {name}: "
                    f"offset={offset} + nbytes={nbytes} > total_bytes={self.total_bytes}"
                )
            src_u8 = src.reshape(-1).view(torch.uint8)
            stage_cap = (
                min(self.total_bytes, self.max_stage_bytes)
                if (self.max_stage_bytes > 0 and src.device.type != "cpu")
                else 0
            )
            if stage_cap > 0 and nbytes <= stage_cap:
                if (
                    self._dev_stage is None
                    or self._dev_stage.device != src.device
                    or self._dev_stage.numel() < stage_cap
                ):
                    self.flush()
                    self._dev_stage = torch.empty(
                        stage_cap, dtype=torch.uint8, device=src.device
                    )
                if self._stage_pos == 0:
                    self._stage_shm_start = offset
                rel = offset - self._stage_shm_start
                if rel + nbytes > self._dev_stage.numel():
                    self.flush()
                    self._stage_shm_start = offset
                    rel = 0
                self._dev_stage[rel : rel + nbytes].copy_(src_u8)
                self._stage_pos = rel + nbytes
            else:
                if self._stage_pos > 0:
                    self.flush()
                self._buf[offset : offset + nbytes].copy_(src_u8, non_blocking=False)
            self._offset = offset + nbytes

        self._entries.append(
            {
                "name": name,
                "dtype": dtype_str,
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
            }
        )

    def finalize(self) -> list[dict[str, Any]]:
        """Flush any staged data, close mmap, and atomically publish JSON index."""
        if self._closed:
            return self._entries
        self.flush()
        self._dev_stage = None
        self._release_mapping()
        tmp_path = f"{self.meta_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._entries, f, separators=(",", ":"))
        os.replace(tmp_path, self.meta_path)
        self._closed = True
        return self._entries

    def abort(self) -> None:
        """Release mapping and remove partial files on error."""
        self._dev_stage = None
        self._stage_pos = 0
        self._release_mapping()
        self._closed = True
        for path in (self.bin_path, self.meta_path):
            try:
                os.unlink(path)
            except OSError:
                pass

    def _release_mapping(self) -> None:
        self._buf = None
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None


def assign_local_shm_device_ids(
    sync_dir: str,
    my_rank: int,
    my_host: str,
    my_device_id: str,
    all_rank_locations: list[tuple[str, str]],
) -> list[str]:
    """Select which ``dev_<id>`` files in ``sync_dir`` belong to ``my_rank``.

    In standard 1:1 colocation every inference worker claims its own physical
    device file. If the node contains extra Actor device files without a
    matching inference worker on the same device, those unmatched files are
    distributed round-robin across the inference workers on this host.
    """
    if not sync_dir or not os.path.isdir(sync_dir):
        return []

    my_dev = sanitize_device_id(my_device_id)
    available_devs = sorted(
        fname[len("dev_") : -len(".json")]
        for fname in os.listdir(sync_dir)
        if fname.startswith("dev_") and fname.endswith(".json")
    )
    if not available_devs:
        return []

    host_ranks: list[int] = []
    claimed_devs: set[str] = set()
    for rank, (host, dev) in enumerate(all_rank_locations):
        if host == my_host:
            host_ranks.append(rank)
            claimed_devs.add(sanitize_device_id(dev))

    assigned: list[str] = []
    if my_dev in available_devs:
        assigned.append(my_dev)

    unmatched = [dev for dev in available_devs if dev not in claimed_devs]
    if unmatched and my_rank in host_ranks:
        host_pos = host_ranks.index(my_rank)
        for idx, dev in enumerate(unmatched):
            if idx % len(host_ranks) == host_pos:
                assigned.append(dev)
    return assigned


class ColocateShmReader:
    """Memory-maps one or more local shared-memory parameter shards."""

    def __init__(self, sync_dir: str, device_ids: list[str]) -> None:
        self.sync_dir = sync_dir
        self.device_ids = [sanitize_device_id(d) for d in device_ids]
        self._fds: list[int] = []
        self._mms: list[mmap.mmap] = []
        self._bufs: list[torch.Tensor | None] = []
        self._files_to_unlink: list[str] = []
        self.entries: list[dict[str, Any]] = []

        for file_idx, dev_id in enumerate(self.device_ids):
            meta_path = os.path.join(sync_dir, f"dev_{dev_id}.json")
            bin_path = os.path.join(sync_dir, f"dev_{dev_id}.bin")
            if not os.path.exists(meta_path):
                continue
            with open(meta_path, encoding="utf-8") as f:
                raw_entries = json.load(f)
            self._files_to_unlink.append(meta_path)

            if os.path.exists(bin_path):
                self._files_to_unlink.append(bin_path)
                file_size = os.path.getsize(bin_path)
            else:
                file_size = 0

            if file_size > 0:
                fd = os.open(bin_path, os.O_RDONLY)
                mm = mmap.mmap(fd, file_size, access=mmap.ACCESS_READ)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    buf = torch.frombuffer(mm, dtype=torch.uint8)
                self._fds.append(fd)
                self._mms.append(mm)
                self._bufs.append(buf)
            else:
                self._bufs.append(None)

            for item in raw_entries:
                tagged = dict(item)
                tagged["file_idx"] = len(self._bufs) - 1
                self.entries.append(tagged)

    def get_slice(self, file_idx: int, start_offset: int, end_offset: int) -> torch.Tensor:
        """Return a zero-copy uint8 view of ``[start_offset, end_offset)``."""
        if end_offset <= start_offset:
            return torch.empty(0, dtype=torch.uint8)
        buf = self._bufs[file_idx]
        if buf is None:
            raise RuntimeError(f"Missing backing SHM buffer for file_idx={file_idx}")
        return buf[start_offset:end_offset]

    def close(self, unlink: bool = True) -> None:
        """Close all mmaps and optionally unlink consumed SHM files."""
        self._bufs.clear()
        for mm in self._mms:
            try:
                mm.close()
            except Exception:
                pass
        self._mms.clear()
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

        if unlink:
            for path in self._files_to_unlink:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            try:
                os.rmdir(self.sync_dir)
            except OSError:
                pass
        self._files_to_unlink.clear()
