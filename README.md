# TOPAS

TOPAS jointly schedules agent-prefix residency and ready-request admission under a shared GPU KV budget. Its task-level score estimates how much admitting a request shortens the longest remaining service path in its workflow.

**Paper:** Hongqiu Ni, Han Tian, Chi Zhang, Guopeng Li, and Haisheng Tan. *TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving*, AAAI-27. [arXiv:2608.25523](https://arxiv.org/abs/2608.25523)

## Implementation

The TOPAS additions and changes to the SGLang 0.5.3 Python runtime are in `sglang/python`. The [scheduler](sglang/python/sglang/srt/managers/ours_scheduler.py) integrates [task progress estimates](sglang/python/sglang/srt/managers/topas_task_progress.py) with [joint search](sglang/python/sglang/srt/managers/topas_joint_search.py). The release uses the reconstructed task-level implementation from the ablation experiments, including the finite-sample fallback for unfinished stages. The paper's original Full TOPAS measurements were obtained with an earlier implementation. Use `TOPAS_ADMISSION_MODE=task_lp` and `TOPAS_SEARCH_MODE=full` for the paper's joint policy. The request-first ablation uses `TOPAS_SEARCH_MODE=request_first`.

## Check the scheduler on CPU

From the repository root with Python 3.10 or newer:

```sh
python -m unittest discover -s tests -v
python replay/replay_trace.py --trace replay/traces/dag4_smoke.json --validate-only
python replay/replay_trace.py --trace replay/traces/dag10_smoke.json --validate-only
```

The two synthetic traces contain two tasks each. They exercise fork/join execution and cache pressure. Their arrival offsets, request token IDs, dependencies, and output lengths are preserved. Machine-specific paths in their provenance were replaced and their integrity hashes recomputed. These traces are intended for smoke tests. The latency figures in the paper summarize longer runs.

## Serve and replay a synthetic workflow

Use Linux with a CUDA environment compatible with SGLang 0.5.3. The evaluation used Qwen2.5-32B-Instruct on one A100 80 GB. Apply the overlay to the official v0.5.3 checkout and install it in an isolated environment. Its Python package pins PyTorch 2.8.0, sgl-kernel 0.3.14.post1, and FlashInfer 0.4.0rc3.

```sh
git clone --depth 1 --branch v0.5.3 https://github.com/sgl-project/sglang.git vendor/sglang
cp -R sglang/python/. vendor/sglang/python/
python -m pip install -e ./vendor/sglang/python
source replay/server_env.sh
python -m sglang.launch_server --model-path Qwen/Qwen2.5-32B-Instruct \
  --host 127.0.0.1 --port 30000 --schedule-policy topas \
  --tensor-parallel-size 1 --dtype bfloat16 --mem-fraction-static 0.9 \
  --max-total-tokens 18209 --chunked-prefill-size 8192 --page-size 1 \
  --random-seed 42 --enable-metrics
```

In a second terminal with the same environment, start from the repository root. Use an idle server for cache preparation. It places static prefixes on the host, checks that the GPU cache is empty, and resets scheduler statistics before replay.

```sh
workflow=dag4   # or dag10
trace="replay/traces/${workflow}_smoke.json"
export TOPAS_WORKFLOW_PROFILE_PATH="$(pwd)/replay/profiles/${workflow}_smoke.json"
export TOPAS_WORKFLOW_PROFILE_SHA256="$(sha256sum "$TOPAS_WORKFLOW_PROFILE_PATH" | cut -d' ' -f1)"
run_dir="runs/${workflow}-$(date +%s)"
python replay/prepare_cache.py --trace "$trace" --backend topas \
  --base-url http://127.0.0.1:30000 --output-dir "$run_dir/cache" \
  --config-manifest replay/config.json &&
python replay/replay_trace.py --trace "$trace" --policy topas \
  --backend-name topas --backend-version 0.5.3 --base-url http://127.0.0.1:30000 \
  --hook replay/topas_workflow_metadata.py --output-dir "$run_dir/replay"
```

The replay client supplies workflow topology, stage service priors, task and stage IDs, and stage-completion markers. The [research testbed](research_testbed) includes workflow definitions, profiling code and workload drivers. Its MetaGPT drivers take a SoftwareDev dataset path. The [TL metadata adapter](replay/topas_metagpt_tl_metadata.py) handles stages with multiple calls and requires a matching multi-call profile.

SGLang's Apache 2.0 license is included in [sglang/LICENSE](sglang/LICENSE). The MetaGPT prompt directories contain their upstream MIT license. The code repository and the paper have separate licensing terms.
