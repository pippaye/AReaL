# SEER Router on Ascend NPU (TACO-verified 2-Node 32-NPU Colocation)

This guide shows how to run offline tests and reproduce the TACO-verified multi-turn coding RL 2-node (32 Ascend 910C NPUs) colocated synchronous GRPO benchmark with SEER routing enabled or disabled.

## 1. Environment & Offline Unit Tests

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -e .
pytest -q tests/test_seer_router.py tests/test_taco_agent.py tests/test_taco_concat.py tests/test_fla_patch_npu.py tests/test_npu_colocate_offload.py
```

All 5 offline test suites (31 test cases) run without NPUs or Ray and verify:
- Probe-first + online LPT admission queue and automatic `max_running_per_worker` derivation;
- Cross-DP prompt spreading, multi-turn session stickiness, and continuation bypass (`turn_index >= 1`);
- Live vLLM scheduler load snapshot (`GET /areal_scheduler_load` with fallback to `/metrics` and online EMA) and KV high-water avoidance;
- TACO multi-turn sandbox execution, `concat` export, and native FSDP2 CPU offload + SHM+XCCL weight sync on NPU.

## 2. Start a 2-Node Ray Cluster (16 NPUs per Node)

On **Head Node** (`<HEAD_IP>`):
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ray start --head --port=6379 --num-gpus=0 --resources='{"NPU": 16}'
```

On **Worker Node**:
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ray start --address=<HEAD_IP>:6379 --num-gpus=0 --resources='{"NPU": 16}'
```

Verify both nodes and 32 NPUs are visible via `ray status`.

## 3. Run Baseline vs. SEER (2N 32+32 Colocation)

Configuration: `examples/taco/taco_grpo_npu_2n_colocate.yaml` (`actor=fsdp:d8c4`, `rollout=vllm:d8p1t4`, `fork=true`, `enable_offload=true`, `rollout.seer_router.enable=false` by default). Replace `/path/to/model`, `/path/to/taco_verified.jsonl`, and `/shared/areal_runs/...` with paths on shared storage mounted on both nodes.

### Baseline (`rollout.seer_router.enable=false`)
```bash
python3 -m areal.launcher.ray examples/taco/taco_rl.py \
  --config examples/taco/taco_grpo_npu_2n_colocate.yaml \
  actor.path=/path/to/model \
  train_dataset.path=/path/to/taco_verified.jsonl \
  cluster.fileroot=/shared/areal_runs/taco_baseline \
  cluster.name_resolve.nfs_record_root=/shared/areal_runs/taco_baseline/name_resolve \
  total_train_steps=50 \
  rollout.seer_router.enable=false
```

### SEER (`rollout.seer_router.enable=true, probe_k=2`)
```bash
python3 -m areal.launcher.ray examples/taco/taco_rl.py \
  --config examples/taco/taco_grpo_npu_2n_colocate.yaml \
  actor.path=/path/to/model \
  train_dataset.path=/path/to/taco_verified.jsonl \
  cluster.fileroot=/shared/areal_runs/taco_seer \
  cluster.name_resolve.nfs_record_root=/shared/areal_runs/taco_seer/name_resolve \
  total_train_steps=50 \
  rollout.seer_router.enable=true \
  rollout.seer_router.probe_k=2
```

## 4. Key Metrics Logged per Step

- `timeperf/rollout`, `ppo_actor/seq_len/avg`: per-step rollout time and token throughput (`s / 1k tokens`)
- `SeerRouter INFO: SEER stats ...`: periodic `inflight`, `pending`, `worker_tokens`, `tok_skew`, `queued_waits`, `lpt_dispatches`, `rebalances`
- `ppo_actor/task_reward/avg`, `ppo_actor/update/version_stats/sample_staleness_theta_max`
