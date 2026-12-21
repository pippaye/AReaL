# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from http import HTTPStatus

import uvloop
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from vllm.entrypoints.openai.api_server import build_app as _original_build_app
from vllm.entrypoints.openai.api_server import run_server

try:
    from vllm.entrypoints.openai.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
except ImportError:
    from vllm.entrypoints.launchers.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )

from vllm.entrypoints.openai.completion.api_router import (
    create_completion as original_create_completion,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest

try:
    from vllm.entrypoints.openai.engine.protocol import ErrorResponse, OpenAIBaseModel
except ImportError:
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse, OpenAIBaseModel

from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.utils.argparse_utils import FlexibleArgumentParser

try:
    from vllm.entrypoints.serve.utils.api_utils import (
        cli_env_setup,
        load_aware_call,
        validate_json_request,
        with_cancellation,
    )
except ImportError:
    from vllm.entrypoints.openai.utils import validate_json_request
    from vllm.entrypoints.utils import cli_env_setup, load_aware_call, with_cancellation

from areal.rollpacker.cancellation import (
    ROLLPACKER_TIMEOUT_S,
    ScopeCancellationMiddleware,
    ScopeCancellationRegistry,
)

# AReaL's own router for custom endpoints (replaces vLLM's removed global router)
router = APIRouter()

_rollpacker_registry = ScopeCancellationRegistry()
_rollpacker_request_ids: dict[str, set[str]] = {}


logger = init_logger("areal_vllm_server")
logger.setLevel(logging.INFO)

# Global event to control generation resume/pause
_generation_run_event = asyncio.Event()
_generation_run_event.set()  # Initially not paused


def _apply_ascend_patch_awex():
    try:
        from areal.engine.patch_awex import patch_awex

        patch_awex()
        print("patching awex success for vllm server process.", flush=True)
    except ImportError:
        print("Failed to import awex, skip patching awex.", flush=True)


_apply_ascend_patch_awex()


class UpdateWeightsRequest(OpenAIBaseModel):
    # The model path with the new weights
    model_path: str
    # The format to load the weights
    load_format: str | None = "auto"
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False


class UpdateWeightsRequestLora(OpenAIBaseModel):
    # The model path with the new weights of lora adaptor
    lora_model_path: str
    # The name of lora adaptor
    lora_name: str
    # The id of the lora adaptor in vllm
    lora_int_id: int
    # The name of the base model for lora adaptors
    base_model_name: str
    # The format to load the weights
    load_format: str | None = "auto"
    # Whether to abort all requests before updating weights
    abort_all_requests: bool = False


class UpdateGroupRequest(OpenAIBaseModel):
    master_address: str
    master_port: str
    rank_offset: int
    world_size: int
    backend: str
    group_name: str


class UpdateWeightsFromXcclRequest(OpenAIBaseModel):
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    group_name: str


class UpdateWeightsFromColocateRequest(OpenAIBaseModel):
    sync_dir: str
    group_name: str
    bucket_bytes: int = 512 * 1024 * 1024
    destroy_group: bool = True


class UpdateWeightsFromXcclRequestLora(OpenAIBaseModel):
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    lora_name: str
    lora_int_id: int
    lora_target_modules: list[str] | str
    lora_rank: int
    lora_alpha: int
    lora_bias: str
    base_model_name: str
    group_name: str


def to_json_response(success, message):
    content = {"success": success, "message": message}
    if success:
        return JSONResponse(content, status_code=200)
    else:
        return JSONResponse(content, status_code=400)


def build_response(ret_list):
    success = True
    message = ""
    for rank, ret_value in enumerate(ret_list):
        if_success, msg = ret_value
        success = success if if_success else False
        if if_success:
            message += f"TP rank: {rank} success\n"
        else:
            message += f"TP rank: {rank} failed. reason: {msg}\n"
    return to_json_response(success, message)


def _infer_runtime_lora_path(serving_models, lora_name: str, lora_int_id: int) -> str:
    existing = serving_models.lora_requests.get(lora_name)
    if existing is not None and getattr(existing, "lora_path", ""):
        return existing.lora_path
    for request in serving_models.lora_requests.values():
        if getattr(request, "lora_int_id", None) == lora_int_id and getattr(
            request, "lora_path", ""
        ):
            return request.lora_path
    # Runtime XCCL updates do not come with a filesystem path. Use a stable
    # synthetic path so vLLM can still construct a LoRARequest for routing.
    return f"xccl://{lora_name}"


def _register_runtime_lora_name(
    app,
    *,
    lora_name: str,
    lora_int_id: int,
    base_model_name: str | None,
) -> None:
    serving_models = getattr(app.state, "openai_serving_models", None)
    if serving_models is None:
        logger.warning(
            "openai_serving_models missing; skip runtime LoRA registration for %s",
            lora_name,
        )
        return

    requests = serving_models.lora_requests
    runtime_lora_path = _infer_runtime_lora_path(serving_models, lora_name, lora_int_id)

    lora_request = LoRARequest(
        lora_name=lora_name,
        lora_int_id=lora_int_id,
        lora_path=runtime_lora_path,
    )
    if base_model_name is not None:
        lora_request.base_model_name = base_model_name
    # Keep previous versioned names routable for requests admitted before the
    # adapter was updated. Versions can be bounded once request draining is tracked.
    requests[lora_request.lora_name] = lora_request
    logger.info(
        "Registered runtime LoRA adapter alias '%s' for adapter id %s",
        lora_name,
        lora_int_id,
    )


@router.post("/areal_update_weights")
async def areal_update_weight(request: UpdateWeightsRequest, raw_request: Request):
    logger.info(f"API server starts areal_update_weight, {request.model_path}")
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()
    try:
        ret_list = await llm.collective_rpc(
            "areal_update_weights",
            args=(request.model_path,),
        )
    finally:
        await llm.resume_generation()
    return build_response(ret_list)


@router.post("/areal_update_weights_lora")
async def areal_update_weight_lora(
    request: UpdateWeightsRequestLora, raw_request: Request
):
    logger.info(
        f"API server starts areal_update_weight_lora, lora_model_path-{request.lora_model_path}, lora_name-{request.lora_name}, lora_int_id-{request.lora_int_id}, base_model_name-{request.base_model_name}"
    )
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()

    try:
        ret_list = await llm.collective_rpc(
            "areal_update_weights_lora",
            args=(
                request.lora_model_path,
                request.lora_name,
                request.lora_int_id,
                request.base_model_name,
            ),
        )
    finally:
        await llm.resume_generation()

    return build_response(ret_list)


@router.post("/areal_update_weights_xccl")
async def areal_update_weight_xccl(raw_request: Request):
    logger.info("API server starts areal_update_weight_xccl")
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()
    try:
        ret_list = await llm.collective_rpc("areal_update_weight_xccl")
    finally:
        await llm.resume_generation()
    return build_response(ret_list)


@router.post("/areal_update_weights_colocate")
async def areal_update_weight_colocate(
    request: UpdateWeightsFromColocateRequest, raw_request: Request
):
    """Update weights from node-local SHM over an inference-only XCCL group.

    Called while KV cache is still asleep (only ``tags=weights`` woken up), so
    it intentionally avoids calling ``pause_generation`` or ``resume_generation``.
    """
    logger.info(
        "API server starts areal_update_weight_colocate: sync_dir=%s group=%s",
        request.sync_dir,
        request.group_name,
    )
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_update_weights_colocate",
        args=(
            request.sync_dir,
            request.group_name,
            request.bucket_bytes,
            request.destroy_group,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_update_weights_lora_xccl")
async def areal_update_weight_lora_xccl(
    request: UpdateWeightsFromXcclRequestLora, raw_request: Request
):
    logger.info("API server starts areal_update_weight_lora_xccl")
    llm = raw_request.app.state.engine_client
    await llm.pause_generation(wait_for_inflight_requests=False, clear_cache=True)
    await llm.reset_mm_cache()

    try:
        ret_list = await llm.collective_rpc("areal_update_weight_lora_xccl")
        if all(success for success, _ in ret_list):
            _register_runtime_lora_name(
                raw_request.app,
                lora_name=request.lora_name,
                lora_int_id=request.lora_int_id,
                base_model_name=request.base_model_name,
            )
    finally:
        await llm.resume_generation()

    return build_response(ret_list)


@router.post("/areal_init_weights_update_group")
async def areal_init_weights_update_group(
    request: UpdateGroupRequest, raw_request: Request
):
    logger.info("API server starts areal_init_weights_update_group")
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_init_update_weight_group",
        args=(
            request.master_address,
            request.master_port,
            request.rank_offset,
            request.world_size,
            request.backend,
            request.group_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_set_update_weight_meta")
async def areal_set_weight_meta_xccl(
    request: UpdateWeightsFromXcclRequest, raw_request: Request
):
    logger.info("API server starts areal_set_update_weight_meta_xccl")
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_set_weight_meta",
        args=(
            request.names,
            request.dtypes,
            request.shapes,
            request.group_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_set_update_weight_meta_lora")
async def areal_set_weight_meta_xccl_lora(
    request: UpdateWeightsFromXcclRequestLora, raw_request: Request
):
    logger.info(
        f"API server starts areal_set_update_weight_meta_lora for {request.lora_name} with id {request.lora_int_id}"
    )
    llm = raw_request.app.state.engine_client
    ret_list = await llm.collective_rpc(
        "areal_set_weight_meta_lora",
        args=(
            request.names,
            request.dtypes,
            request.shapes,
            request.group_name,
            request.lora_name,
            request.lora_int_id,
            request.lora_target_modules,
            request.lora_rank,
            request.lora_alpha,
            request.lora_bias,
            request.base_model_name,
        ),
    )
    return build_response(ret_list)


@router.post("/areal_pause_generation")
async def areal_pause_generation(raw_request: Request):
    logger.info("API server starts areal_pause_generation and aborts all requests")
    llm = raw_request.app.state.engine_client
    # Abort all running and waiting requests
    _generation_run_event.clear()
    await llm.pause_generation(
        wait_for_inflight_requests=False,
        clear_cache=True,
    )
    await llm.reset_mm_cache()

    return to_json_response(True, "Generation paused and all requests aborted")


@router.post("/areal_continue_generation")
async def areal_continue_generation(raw_request: Request):
    logger.info("API server starts areal_continue_generation")
    llm = raw_request.app.state.engine_client
    await llm.resume_generation()
    _generation_run_event.set()
    return to_json_response(True, "Generation continued")


def _resolve_abort_targets(llm, request_id: str) -> list[str]:
    """Resolve vLLM internal request IDs matching an external X-Request-Id."""
    rid = str(request_id).strip()
    if not rid:
        return []
    targets: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        if candidate and candidate not in seen:
            seen.add(candidate)
            targets.append(candidate)

    output_processor = getattr(llm, "output_processor", None)
    if output_processor is not None:
        ext_map = getattr(output_processor, "external_req_ids", None)
        if isinstance(ext_map, dict):
            mapped = ext_map.get(rid)
            if isinstance(mapped, str):
                _add(mapped)
            elif isinstance(mapped, (list, set, tuple)):
                for item in mapped:
                    _add(str(item))
        req_states = getattr(output_processor, "request_states", None)
        if isinstance(req_states, dict):
            for key in req_states:
                key_str = str(key)
                if (
                    key_str == rid
                    or key_str.startswith(f"cmpl-{rid}-")
                    or key_str.startswith(f"chatcmpl-{rid}")
                    or f"-{rid}-" in key_str
                    or key_str.endswith(f"-{rid}")
                ):
                    _add(key_str)

    _add(rid)
    _add(f"cmpl-{rid}-0")
    _add(f"chatcmpl-{rid}")
    return targets


@router.post("/areal_abort_request/{request_id}")
async def areal_abort_request(request_id: str, raw_request: Request):
    """Non-destructively abort a single request without clearing KV prefix cache."""
    llm = raw_request.app.state.engine_client
    targets = _resolve_abort_targets(llm, request_id)
    if targets:
        try:
            await llm.abort(targets)
        except TypeError:
            for target in targets:
                await llm.abort(target)
        except Exception as exc:
            logger.debug("areal_abort_request(%s) ignored error: %s", request_id, exc)
    return JSONResponse({"status": "ok", "aborted": targets})


async def _abort_and_quiesce_scope(llm, scope: str, timeout: float) -> None:
    """Abort all requests associated with ``scope`` and wait for vLLM to drain."""
    req_ids = _rollpacker_request_ids.pop(scope, set())
    all_targets: list[str] = []
    seen: set[str] = set()
    for rid in req_ids:
        for target in _resolve_abort_targets(llm, rid):
            if target not in seen:
                seen.add(target)
                all_targets.append(target)
    if all_targets:
        try:
            await llm.abort(all_targets)
        except TypeError:
            for target in all_targets:
                await llm.abort(target)
        except Exception as exc:
            logger.debug("RollPacker scope abort(%s) ignored error: %s", scope, exc)

    output_processor = getattr(llm, "output_processor", None)
    if output_processor is not None and hasattr(
        output_processor, "has_unfinished_requests"
    ):
        import time

        deadline = time.monotonic() + max(0.1, timeout)
        while output_processor.has_unfinished_requests():
            # ScopeCancellationRegistry holds the exclusive gate with zero foreign
            # tasks here, so any remaining EngineCore requests belong to this scope.
            req_states = getattr(output_processor, "request_states", None)
            if isinstance(req_states, dict) and req_states:
                stragglers = [str(k) for k in list(req_states.keys())]
                try:
                    await llm.abort(stragglers)
                except TypeError:
                    for target in stragglers:
                        await llm.abort(target)
                except Exception as exc:
                    logger.debug(
                        "RollPacker straggler abort(%s) ignored error: %s", scope, exc
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"vLLM did not quiesce unfinished requests for scope {scope}"
                )
            await asyncio.sleep(0.02)


@router.post("/areal_rollpacker/{action}")
async def areal_rollpacker_control(action: str, raw_request: Request):
    """Fence, cancel, or confirm quiesce for a RollPacker speculative scope."""
    body = await raw_request.json()
    scope = str(body.get("scope") or "").strip()
    timeout = float(body.get("timeout", ROLLPACKER_TIMEOUT_S))
    if not scope:
        return JSONResponse({"error": "missing scope"}, status_code=400)
    if action == "close":
        return JSONResponse(_rollpacker_registry.close(scope))
    if action not in ("cancel", "finish"):
        return JSONResponse({"error": f"unknown action: {action}"}, status_code=400)
    llm = raw_request.app.state.engine_client

    async def _confirm():
        await _abort_and_quiesce_scope(llm, scope, timeout)

    result = await _rollpacker_registry.cancel(
        scope,
        timeout,
        confirm=_confirm,
        cancel_tasks=(action == "cancel"),
    )
    return JSONResponse(result)


async def _wait_if_paused():
    """Wait if generation is paused."""
    if not _generation_run_event.is_set():
        await _generation_run_event.wait()


@router.post(
    "/v1/completions",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_completion(request: CompletionRequest, raw_request: Request):
    """Wrapped completions endpoint that respects pause state."""

    await _wait_if_paused()

    # Will not use streaming response here.
    response = await original_create_completion(request, raw_request)

    return response


def _attach_rollpacker_middleware(
    app,
    registry: ScopeCancellationRegistry,
    request_ids: dict[str, set[str]],
) -> None:
    """Attach ScopeCancellationMiddleware whether or not Starlette built middleware_stack."""
    if getattr(app, "middleware_stack", None) is not None:
        app.middleware_stack = ScopeCancellationMiddleware(
            app.middleware_stack,
            registry=registry,
            request_ids=request_ids,
        )
    else:
        app.add_middleware(
            ScopeCancellationMiddleware,
            registry=registry,
            request_ids=request_ids,
        )


if __name__ == "__main__":
    # NOTE(simon):
    # This section should be in sync with vllm/entrypoints/cli/main.py for CLI
    # entrypoints.
    import vllm.entrypoints.openai.api_server as _api_server_module

    def _areal_build_app(*args, **kwargs):
        """Monkey-patched build_app: swap in AReaL's /v1/completions route + custom
        endpoints. ``**kwargs`` forwards version-specific params (model_config was
        added in vLLM 0.19) so it works on both 0.18 and 0.19."""
        app = _original_build_app(*args, **kwargs)
        # Remove vLLM's /v1/completions POST route so AReaL's takes precedence
        app.router.routes = [
            route
            for route in app.router.routes
            if not (
                hasattr(route, "path")
                and route.path == "/v1/completions"
                and hasattr(route, "methods")
                and "POST" in route.methods
            )
        ]
        # Include AReaL's router with custom endpoints + overridden /v1/completions
        app.include_router(router)
        _attach_rollpacker_middleware(
            app,
            registry=_rollpacker_registry,
            request_ids=_rollpacker_request_ids,
        )
        return app

    # Patch build_app so run_server uses our version (vLLM >= 0.30 moved
    # run_server into vllm.entrypoints.launchers.api_server.entry).
    _api_server_module.build_app = _areal_build_app
    try:
        import vllm.entrypoints.launchers.api_server.entry as _entry_module

        _entry_module.build_app = _areal_build_app
    except ImportError:
        pass

    cli_env_setup()
    parser = FlexibleArgumentParser(
        description="vLLM OpenAI-Compatible RESTful API server."
    )
    parser = make_arg_parser(parser)
    args = parser.parse_args()
    validate_parsed_serve_args(args)

    if getattr(args, "headless", False):
        from vllm.entrypoints.cli.serve import run_headless

        if getattr(args, "api_server_count", None) is None:
            args.api_server_count = 0
        run_headless(args)
    else:
        uvloop.run(run_server(args))
