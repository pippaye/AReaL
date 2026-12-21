# RollPacker on Ascend NPU (2-Node 32-NPU Colocation)

This guide shows how to run offline tests and reproduce the ORZ-Math 2-node (32 Ascend 910C NPUs) colocated synchronous GRPO benchmark with RollPacker enabled or disabled.

## 1. Environment & Offline Unit Tests

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -e .
pytest -q tests/test_rollpacker.py tests/test_math_jsonl_rl.py tests/test_fla_patch_npu.py tests/test_npu_colocate_offload.py
```

All 4 offline test suites (32 test cases) run without NPUs or Ray and verify:
- `PromptStream` short/long round cadence, epoch boundary flush, transactional `reserve`/`commit`, and checkpoint recovery;
- Two-level speculative racing (`PackedGroupedRolloutWorkflow` + `rollout_packed_round`) and non-speculative long rounds (`extra_samples=0`);
- `ScopeCancellationMiddleware` / `ScopeCancellationRegistry` fencing and loser cleanup;
- Native FSDP2 CPU offload and SHM+XCCL colocated weight sync on NPU.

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

## 3. Run Baseline vs. RollPacker (2N 32+32 Colocation)

Configuration: `examples/math/orz_math_grpo_npu_2n_colocate.yaml` (`actor=fsdp:d8c4`, `rollout=vllm:d8p1t4`, `fork=true`, `enable_offload=true`, `rollpacker.enable=false` by default). Replace `/path/to/model`, `/path/to/orz_math_train.jsonl`, and `/shared/areal_runs/...` with paths on shared storage mounted on both nodes.

### Baseline (`rollpacker.enable=false`)
```bash
python3 -m areal.launcher.ray examples/math/math_jsonl_rl.py \
  --config examples/math/orz_math_grpo_npu_2n_colocate.yaml \
  actor.path=/path/to/model \
  train_dataset.path=/path/to/orz_math_train.jsonl \
  cluster.fileroot=/shared/areal_runs/orz_baseline \
  cluster.name_resolve.nfs_record_root=/shared/areal_runs/orz_baseline/name_resolve \
  total_train_steps=50 \
  rollpacker.enable=false
```

### RollPacker (`rollpacker.enable=true, extra_prompts=2, extra_samples=2`)
```bash
python3 -m areal.launcher.ray examples/math/math_jsonl_rl.py \
  --config examples/math/orz_math_grpo_npu_2n_colocate.yaml \
  actor.path=/path/to/model \
  train_dataset.path=/path/to/orz_math_train.jsonl \
  cluster.fileroot=/shared/areal_runs/orz_rollpacker \
  cluster.name_resolve.nfs_record_root=/shared/areal_runs/orz_rollpacker/name_resolve \
  total_train_steps=50 \
  rollpacker.enable=true \
  rollpacker.extra_prompts=2 \
  rollpacker.extra_samples=2
```

## 4. Key Metrics Logged per Step

- `timeperf/rollout`: per-step rollout wall time (s)
- `rollout/rollpacker_speculative`: `1.0` on short speculative rounds (`10×10 → 8×8`), `0.0` on deferred long rounds (strict `8×8`)
- `rollout/rollpacker_cleanup_s`: loser abort & quiesce time (s)
- `ppo_actor/seq_len/max`, `ppo_actor/task_reward/avg`, `ppo_actor/update/version_stats/sample_staleness_theta_max`
