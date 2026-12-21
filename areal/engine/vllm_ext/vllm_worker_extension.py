# SPDX-License-Identifier: Apache-2.0

import gc
import socket
import time
import traceback
from contextlib import contextmanager

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.lora.lora_model import LoRAModel
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.utils import process_weights_after_loading

try:
    from vllm.config import set_current_vllm_config
except ImportError:
    # vLLM < 0.19 does not require an explicit config context for weight loading.
    @contextmanager
    def set_current_vllm_config(*_args, **_kwargs):
        yield


from areal.engine.core.distributed import init_custom_process_group
from areal.infra.platforms import current_platform
from areal.utils.colocate_shm import (
    ColocateShmReader,
    assign_local_shm_device_ids,
    get_physical_device_id,
    plan_packed_chunks,
)
from areal.utils.constants import DIST_GROUP_DEFAULT_TIMEOUT

logger = init_logger("vllm_worker_extension")


def undo_moe_postprocess_for_reload(model):
    if getattr(current_platform, "device_type", None) != "npu":
        return

    for name, p in model.named_parameters():
        if "mlp.experts.w13_weight" in name:
            p.data = p.data.transpose(1, 2).contiguous()

        elif "mlp.experts.w2_weight" in name:
            p.data = p.data.transpose(1, 2).contiguous()


def _apply_ascend_patch_once():
    try:
        from vllm_ascend.ops.fused_moe.fused_moe import AscendUnquantizedFusedMoEMethod
    except Exception:
        return

    if getattr(AscendUnquantizedFusedMoEMethod, "_areal_patched", False):
        return

    original = AscendUnquantizedFusedMoEMethod.process_weights_after_loading

    def patched(self_method, layer):
        original(self_method, layer)
        layer.w13_weight.weight_loader = layer.weight_loader
        layer.w2_weight.weight_loader = layer.weight_loader

    AscendUnquantizedFusedMoEMethod.process_weights_after_loading = patched
    AscendUnquantizedFusedMoEMethod._areal_patched = True


_apply_ascend_patch_once()


def _apply_ascend_patch_awex():
    try:
        from areal.engine.patch_awex import patch_awex

        patch_awex()
        print("patching awex success for vllm worker process.", flush=True)
    except ImportError:
        print("Failed to import awex, skip patching awex.", flush=True)


_apply_ascend_patch_awex()


class VLLMWorkerExtension:
    """
    Iherited from vllm codebase
    """

    def sync(self):
        current_platform.synchronize()
        torch.distributed.barrier()

    def areal_update_weights(self, model_path):
        logger.info(f"start update weights, {model_path}", flush=True)
        try:
            # load weight
            undo_moe_postprocess_for_reload(self.model_runner.model)
            self.model_runner.model_config.model = model_path
            model_loader = get_model_loader(self.model_runner.vllm_config.load_config)
            logger.info("Reloading weights inplace...")
            with set_current_vllm_config(self.model_runner.vllm_config):
                model_loader.load_weights(
                    self.model_runner.model,
                    model_config=self.model_runner.model_config,
                )
                if getattr(current_platform, "device_type", None) == "npu":
                    process_weights_after_loading(
                        self.model_runner.model,
                        self.model_runner.model_config,
                        self.model_runner.device,
                    )
            self.sync()

            return True, "Success"
        except Exception as e:
            error_msg = f"failed to upload weights! {e}"
            logger.error(error_msg)
            return False, error_msg

    def areal_update_weights_lora(
        self,
        lora_model_path: str,
        lora_name: str,
        lora_int_id: int,
        base_model_name: str,
    ):
        logger.info(
            f"start lora update weights, lora_model_path-{lora_model_path}, lora_name-{lora_name}, lora_int_id-{lora_int_id}, base_model_name-{base_model_name}",
            flush=True,
        )
        try:
            # load lora weight
            self.model_runner.lora_manager.remove_adapter(lora_int_id)
            lora_request = LoRARequest(
                lora_name=lora_name,
                lora_int_id=lora_int_id,
                lora_path=lora_model_path,
                base_model_name=base_model_name,
            )
            logger.info(f"Reloading lora weights with request {lora_request}")
            with set_current_vllm_config(self.model_runner.vllm_config):
                self.model_runner.add_lora(lora_request)

            self.sync()
            return True, "Success"
        except Exception as e:
            error_msg = f"failed to upload lora weights! {e}"
            logger.error(error_msg)
            return False, error_msg

    def areal_set_weight_meta(
        self,
        names: list[str],
        dtypes: list[str],
        shapes: list[list[int]],
        group_name: str,
    ):
        logger.info("start set weights meta")
        self.areal_weight_meta_names = names
        self.areal_weight_meta_dtypes = dtypes
        self.areal_weight_meta_shapes = shapes
        self.areal_weight_meta_group_name = group_name
        return True, "Success"

    def areal_set_weight_meta_lora(
        self,
        names: list[str],
        dtypes: list[str],
        shapes: list[list[int]],
        group_name: str,
        lora_name: str,
        lora_int_id: int,
        lora_target_modules: list[str] | str,
        lora_rank: int,
        lora_alpha: int,
        lora_bias: str,
        base_model_name: str,
    ):
        logger.info(
            f"start set lora weights meta for lora_name={lora_name}, lora_int_id={lora_int_id}"
        )
        self.areal_lora_weight_meta_names = names
        self.areal_lora_weight_meta_dtypes = dtypes
        self.areal_lora_weight_meta_shapes = shapes
        self.areal_weight_meta_group_name = group_name
        self.areal_lora_name = lora_name
        self.areal_lora_int_id = lora_int_id
        self.areal_lora_target_modules = lora_target_modules
        self.areal_lora_rank = lora_rank
        self.areal_lora_alpha = lora_alpha
        self.areal_lora_bias = lora_bias
        self.areal_lora_base_model_name = base_model_name
        return True, "Success"

    def areal_update_weight_xccl(self):
        logger.info("start update weights by nccl or hccl", flush=True)
        undo_moe_postprocess_for_reload(self.model_runner.model)
        names = self.areal_weight_meta_names
        dtypes = self.areal_weight_meta_dtypes
        shapes = self.areal_weight_meta_shapes
        try:
            group = self.weight_update_groups[self.areal_weight_meta_group_name]
        except KeyError:
            raise KeyError(
                f"Weight update group named `{self.areal_weight_meta_group_name}` not found"
            )
        try:
            for name, dtype, shape in zip(names, dtypes, shapes):
                target_dtype = (
                    dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
                )
                tensor = torch.empty(
                    shape, dtype=target_dtype, device=self.model_runner.device
                )
                torch.distributed.broadcast(
                    tensor,
                    src=0,
                    group=group,
                    async_op=False,
                )
                with set_current_vllm_config(self.model_runner.vllm_config):
                    self.model_runner.model.load_weights(weights=[(name, tensor)])
            if getattr(current_platform, "device_type", None) == "npu":
                with set_current_vllm_config(self.model_runner.vllm_config):
                    process_weights_after_loading(
                        self.model_runner.model,
                        self.model_runner.model_config,
                        self.model_runner.device,
                    )
            self.sync()
            return True, "Success"
        except Exception as e:
            error_msg = f"Failed to update parameter! {e}."
            logger.error(error_msg)
            return False, error_msg

    def areal_update_weights_colocate(
        self,
        sync_dir: str,
        group_name: str,
        bucket_bytes: int = 512 * 1024 * 1024,
        destroy_group: bool = True,
    ):
        """Receive weights from node-local SHM and broadcast coalesced buckets.

        Runs across an inference-only XCCL group (one rank per physical device)
        while Actor weights are offloaded and KV cache is still asleep.
        """
        tik = time.perf_counter()
        try:
            group = self.weight_update_groups[group_name]
        except KeyError:
            error_msg = f"Weight update group named `{group_name}` not found"
            logger.error(error_msg)
            return False, error_msg

        reader: ColocateShmReader | None = None
        scratch_buf: torch.Tensor | None = None
        try:
            # Custom weight-update groups created via init_custom_process_group
            # are independent of each vLLM engine's local TP default_pg, so
            # dist.get_rank(group) would map default_pg.rank() (0..tp-1) instead
            # of the worker's actual rank (0..gen_world_size-1) in `group`.
            group_rank = (
                int(group.rank()) if hasattr(group, "rank") else dist.get_rank(group)
            )
            group_world_size = (
                int(group.size())
                if hasattr(group, "size")
                else dist.get_world_size(group)
            )
            device = self.model_runner.device
            if getattr(device, "type", "cpu") != "cpu":
                current_platform.set_device(device)
            if getattr(device, "index", None) is not None:
                local_device_idx = int(device.index)
            elif getattr(device, "type", "cpu") != "cpu":
                local_device_idx = int(current_platform.current_device())
            else:
                local_device_idx = 0
            my_host = socket.gethostname()
            my_phys_dev = get_physical_device_id(local_device_idx)

            all_locations: list[tuple[str, str] | None] = [
                None for _ in range(group_world_size)
            ]
            dist.all_gather_object(
                all_locations, (my_host, my_phys_dev), group=group
            )
            resolved_locations = [
                loc for loc in all_locations if loc is not None
            ]
            assigned_devs = assign_local_shm_device_ids(
                sync_dir=sync_dir,
                my_rank=group_rank,
                my_host=my_host,
                my_device_id=my_phys_dev,
                all_rank_locations=resolved_locations,
            )
            reader = ColocateShmReader(sync_dir=sync_dir, device_ids=assigned_devs)

            all_entries: list[list[dict] | None] = [
                None for _ in range(group_world_size)
            ]
            dist.all_gather_object(all_entries, reader.entries, group=group)

            undo_moe_postprocess_for_reload(self.model_runner.model)

            per_rank_chunks = [
                plan_packed_chunks(entries or [], bucket_bytes)
                for entries in all_entries
            ]
            max_regular_bytes = max(
                (
                    chunk.nbytes
                    for chunks in per_rank_chunks
                    for chunk in chunks
                    if 0 < chunk.nbytes <= bucket_bytes
                ),
                default=0,
            )
            if max_regular_bytes > 0:
                scratch_buf = torch.empty(
                    max_regular_bytes, dtype=torch.uint8, device=device
                )

            total_params = 0
            total_chunks = 0
            for src_rank, chunks in enumerate(per_rank_chunks):
                for chunk in chunks:
                    total_chunks += 1
                    chunk_nbytes = chunk.nbytes
                    if chunk_nbytes == 0:
                        chunk_weights = [
                            (
                                entry["name"],
                                torch.empty(
                                    tuple(entry["shape"]),
                                    dtype=getattr(torch, entry["dtype"]),
                                    device=device,
                                ),
                            )
                            for entry in chunk.entries
                        ]
                        with set_current_vllm_config(self.model_runner.vllm_config):
                            self.model_runner.model.load_weights(weights=chunk_weights)
                        total_params += len(chunk_weights)
                        continue

                    if scratch_buf is not None and chunk_nbytes <= scratch_buf.numel():
                        buf = scratch_buf[:chunk_nbytes]
                        oversized_buf = None
                    else:
                        oversized_buf = torch.empty(
                            chunk_nbytes, dtype=torch.uint8, device=device
                        )
                        buf = oversized_buf

                    if group_rank == src_rank:
                        src_slice = reader.get_slice(
                            chunk.file_idx, chunk.start_offset, chunk.end_offset
                        )
                        buf.copy_(src_slice, non_blocking=False)

                    dist.broadcast(buf, src=src_rank, group=group, async_op=False)

                    chunk_weights = []
                    for entry in chunk.entries:
                        t_dtype = getattr(torch, entry["dtype"])
                        shape = tuple(entry["shape"])
                        nbytes = int(entry["nbytes"])
                        if nbytes == 0:
                            tensor = torch.empty(shape, dtype=t_dtype, device=device)
                        else:
                            rel = int(entry["offset"]) - chunk.start_offset
                            tensor = buf[rel : rel + nbytes].view(t_dtype).view(shape)
                        chunk_weights.append((entry["name"], tensor))

                    with set_current_vllm_config(self.model_runner.vllm_config):
                        self.model_runner.model.load_weights(weights=chunk_weights)
                    total_params += len(chunk_weights)
                    del chunk_weights
                    if oversized_buf is not None:
                        del buf, oversized_buf

            del scratch_buf
            scratch_buf = None

            if getattr(current_platform, "device_type", None) == "npu":
                with set_current_vllm_config(self.model_runner.vllm_config):
                    process_weights_after_loading(
                        self.model_runner.model,
                        self.model_runner.model_config,
                        self.model_runner.device,
                    )

            current_platform.synchronize()
            dist.barrier(group=group)
            if group_rank == 0:
                logger.info(
                    "Colocated XCCL broadcast updated %d params in %d chunks in %.2fs",
                    total_params,
                    total_chunks,
                    time.perf_counter() - tik,
                )
            return True, "Success"
        except Exception as e:
            error_msg = (
                f"Failed to update weights in colocate mode: {e}\n"
                f"{traceback.format_exc()}"
            )
            logger.error(error_msg)
            return False, error_msg
        finally:
            if scratch_buf is not None:
                del scratch_buf
            if reader is not None:
                reader.close(unlink=True)
            if destroy_group and group_name in self.weight_update_groups:
                pg = self.weight_update_groups.pop(group_name)
                try:
                    dist.destroy_process_group(pg)
                except Exception as exc:
                    logger.warning(
                        "Failed to destroy temporary colocate group %s: %s",
                        group_name,
                        exc,
                    )
                gc.collect()
                current_platform.clear_memory()

    def areal_update_weight_lora_xccl(self):
        # NOTE: This code relies on vLLM private APIs: _adapter_manager, _registered_adapters,
        # and _add_adapter/activate_adapter, which may change/ breakdown due to newer vllm versions.

        logger.info(
            f"start update lora weights by xccl, lora_name={self.areal_lora_name}, lora_int_id={self.areal_lora_int_id}",
            flush=True,
        )
        names = self.areal_lora_weight_meta_names
        dtypes = self.areal_lora_weight_meta_dtypes
        shapes = self.areal_lora_weight_meta_shapes
        try:
            group = self.weight_update_groups[self.areal_weight_meta_group_name]
        except KeyError:
            raise KeyError(
                f"Weight update group named `{self.areal_weight_meta_group_name}` not found"
            )
        lora_int_id = self.areal_lora_int_id

        try:
            # Check if LoRA manager and adapter exist
            if self.model_runner.lora_manager is None:
                raise RuntimeError("LoRA manager is not initialized")

            # Check if the LoRA adapter exists
            adapter_ids = self.model_runner.lora_manager.list_adapters()
            if lora_int_id not in adapter_ids:
                raise RuntimeError(
                    f"LoRA adapter {lora_int_id} not found. Available: {adapter_ids}"
                )

            # Get the currently registered LoRA model (used for diagnostics).
            lora_model = (
                self.model_runner.lora_manager._adapter_manager._registered_adapters[
                    lora_int_id
                ]
            )
            logger.info(f"Found LoRA model with {len(lora_model.loras)} LoRA modules")

            # Receive all weights via XCCL broadcast
            logger.info(f"Receiving {len(names)} LoRA parameters via XCCL")
            received_weights = {}
            for name, dtype, shape in zip(names, dtypes, shapes):
                target_dtype = (
                    dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
                )

                tensor = torch.empty(
                    shape, dtype=target_dtype, device=self.model_runner.device
                )

                torch.distributed.broadcast(
                    tensor,
                    src=0,
                    group=group,
                    async_op=False,
                )

                received_weights[name] = tensor.cpu()

            logger.info(f"Received {len(received_weights)} LoRA parameters via XCCL")

            normalized_weights = {
                k.replace("default.", ""): v for k, v in received_weights.items()
            }

            lora_partial_shard_key = (self.areal_lora_name, lora_int_id)

            group_shards = self._lora_partial_shards.setdefault(
                lora_partial_shard_key, {}
            )
            group_shards[self.areal_weight_meta_group_name] = normalized_weights
            buffered_count = len(group_shards)

            # Assumes that every registered weight update group contributes to the update cycle
            if buffered_count < len(self.weight_update_groups):
                logger.info(
                    "Buffered LoRA shard for "
                    f"{self.areal_lora_name}: group={self.areal_weight_meta_group_name}, "
                    f"buffered={buffered_count}/{len(self.weight_update_groups)} PP stages."
                )
                self.sync()
                return True, "Success"

            merged_weights: dict[str, torch.Tensor] = {}
            for shard in group_shards.values():
                merged_weights.update(shard)
            self._lora_partial_shards.pop(lora_partial_shard_key, None)

            peft_config = {
                "r": self.areal_lora_rank,
                "lora_alpha": self.areal_lora_alpha,
                "target_modules": self.areal_lora_target_modules,
                "bias": self.areal_lora_bias,
            }
            peft_helper = PEFTHelper.from_dict(peft_config)

            extra_vocab = getattr(
                self.model_runner.lora_manager.lora_config,
                "lora_extra_vocab_size",
                0,
            )
            model_vocab_size = self.model_runner.lora_manager.vocab_size + extra_vocab

            new_lora_model = LoRAModel.from_lora_tensors(
                lora_model_id=self.areal_lora_int_id,
                tensors=merged_weights,
                peft_helper=peft_helper,
                device="cpu",
                dtype=self.model_runner.lora_manager.lora_config.lora_dtype,
                model_vocab_size=model_vocab_size,
                weights_mapper=getattr(
                    self.model_runner.model, "hf_to_vllm_mapper", None
                ),
            )

            self.model_runner.lora_manager.remove_adapter(lora_int_id)

            with set_current_vllm_config(self.model_runner.vllm_config):
                self.model_runner.lora_manager._adapter_manager._add_adapter(
                    new_lora_model
                )
                self.model_runner.lora_manager._adapter_manager.activate_adapter(
                    new_lora_model.id
                )
            logger.info(
                f"Updated New LoRA model with {len(new_lora_model.loras)} LoRA modules "
                f"from {len(merged_weights)} tensors across {len(self.weight_update_groups)} groups"
            )
            if len(new_lora_model.loras) != len(lora_model.loras):
                logger.warning(
                    f"Number of modules in the new LoRA model ({len(new_lora_model.loras)}) "
                    f"does not match the old LoRA model ({len(lora_model.loras)})."
                )

            self.sync()
            return True, "Success"

        except Exception as e:
            error_msg = f"Failed to update LoRA parameter via XCCL!   {e}\n{traceback.format_exc()}"
            logger.error(error_msg)
            return False, error_msg

    def areal_init_update_weight_group(
        self,
        master_address: str,
        master_port: str,
        rank_offset: int,
        world_size: int,
        backend: str,
        group_name: str,
    ):
        if not hasattr(self, "weight_update_groups"):
            self.weight_update_groups: dict[str, dist.ProcessGroup] = {}

        # This is required for buffering weights during lora weight update, as vLLM
        # expects the partial PP shards to be buffered until all groups have sent their shards.
        _is_vllm_lora_enabled = (
            getattr(self.model_runner, "lora_manager", None) is not None
        )
        if _is_vllm_lora_enabled and not hasattr(self, "_lora_partial_shards"):
            # (lora_name, lora_int_id) -> group_name -> normalized weight dict
            self._lora_partial_shards: dict[
                tuple[str, int], dict[str, dict[str, torch.Tensor]]
            ] = {}

        try:
            group = init_custom_process_group(
                backend=backend,
                world_size=world_size,
                init_method=f"tcp://{master_address}:{master_port}",
                rank=get_world_group().rank + rank_offset,
                group_name=group_name,
                timeout=DIST_GROUP_DEFAULT_TIMEOUT,
            )
            self.weight_update_groups[group_name] = group
            return True, "Success"
        except Exception as e:
            error_msg = f"Failed to init group! {e}."
            logger.error(error_msg)
            return False, error_msg
