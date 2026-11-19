# Train a pi adapter with AsyncGRPO

The `pi-grpo` command connects the pi agent in an OpenEnv Harbor sandbox to a vLLM rollout server and a TRL AsyncGRPO trainer. OpenEnv captures the engine's prompt token IDs, sampled token IDs, behavior log probabilities, and loss masks. TRL groups eight rollouts for each task, computes advantages against its verifier scores, updates the LoRA weights, and publishes new adapter versions to the same vLLM server. [TRL Harbor training example](https://github.com/huggingface/trl/tree/b2686bf5c300756cdf878b84f83a48f794e2fb94/examples/async_grpo_harbor)

The pi preset uses rank 32, alpha 64, the seven attention and MLP projection families, BF16, a learning rate of 2e-5, temperature 0.8, and thinking off. It uses 50 agent steps and 1,800 seconds per rollout, 16 gradient accumulation steps, a 65,536-token budget per training row, and a staleness limit of 16 policy updates. The verifier prefers `correctness` and falls back to `reward`. Successful runs get up to 0.1 extra reward for using fewer tools. The efficiency curve follows the upstream example and reaches zero at 15 calls. Incomplete runs with a verifier score train on that score. Missing scores are excluded. [Harness-hub model card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted)

The release mixed 750 Scale800 Harbor tasks and 300 TermGrade tasks, then selected checkpoint 160. This integration takes an explicit task selection and interleaves the selected splits deterministically. It sets a 16,384-token completion limit and offers smaller context and token budgets for qualification. The model card reports two B200s. Confirm that the selected trainer and vLLM GPUs fit the requested BF16 workloads before moving beyond a small run.

## Prepare the task set and environment

Start from author-reviewed repository maintenance tasks in Harbor layout. Keep each task's grading tests in the verifier so the agent's workspace cannot change the grading inputs. The release used HF sandboxes and SafeAgents tool screening. Configure tool screening and sandbox access on the OpenEnv deployment that runs the agent. Keep the capture proxy and vLLM weight-update endpoints on the trusted training network. [OpenEnv Harbor environment](https://github.com/openenv/OpenEnv/tree/v0.7.0/envs/harbor_env)

Create a JSON selection using the split names and zero-based indices reported by your Harbor server.

```json
{
  "maintenance-train": [0, 3, 7],
  "regression-train": [1, 4]
}
```

Use a dedicated Python 3.12 environment. The suite's existing SFT environment uses an older TRL and Transformers stack. Check out the pinned sources beside the repository and install the same OpenEnv release on the Harbor server and in the trainer environment.

```sh
git clone https://github.com/huggingface/trl.git /path/to/trl
git -C /path/to/trl checkout b2686bf5c300756cdf878b84f83a48f794e2fb94
git clone --depth 1 --branch v0.7.0 https://github.com/openenv/OpenEnv.git /path/to/OpenEnv

python -m pip install -e /path/to/trl 'openenv[harbor]==0.7.0' \
  'vllm>=0.22,<0.26' 'transformers>=5.2' datasets peft kernels
```

Start the Harbor server with your selected datasets and sandbox credentials. For eight concurrent rollouts, configure at least nine environment sessions. For the HF sandbox backend, the upstream README documents the required Harbor archive extraction adjustment for verifier uploads. [OpenEnv setup in the TRL example](https://github.com/huggingface/trl/blob/b2686bf5c300756cdf878b84f83a48f794e2fb94/examples/async_grpo_harbor/README.md)

## Plan and train

From the suite checkout, print the plan without accessing the servers or starting CUDA.

```sh
python -m training_suite pi-grpo plan \
  --model Qwen/Qwen3.8-27B \
  --selection reviewed-tasks.json \
  --output-dir runs/pi-grpo/qualification \
  --steps 1 --microbatches 1 --concurrent 2 \
  --token-budget 8192 --max-completion-length 2048 --max-model-len 8192
```

For an E03 experiment, set `--model` to the local BF16 E03 checkpoint directory when generating the plan and launching training. The trainer and the generated vLLM command then start from the same E03 weights.

The plan includes the vLLM command and environment flags for exact token capture and runtime LoRA updates. Start it on a separately broker-reserved GPU, with the generated `vllm` command as the workload and its `/health` endpoint as the readiness check. Before starting it on this host, run `docker gpu discover` and inspect warnings and lease summaries. Use the same checkpoint for trainer and vLLM. Ollama serves the exported adapter and vLLM serves training rollouts.

Start the trainer with the same recipe arguments and the UUID of a different eligible GPU. The command acquires its own scoped reservation and marks the workload ready once the trainer has CUDA-resident weights.

```sh
python -m training_suite pi-grpo train \
  --model Qwen/Qwen3.8-27B \
  --selection reviewed-tasks.json \
  --output-dir runs/pi-grpo/qualification \
  --steps 1 --microbatches 1 --concurrent 2 \
  --token-budget 8192 --max-completion-length 2048 --max-model-len 8192 \
  --trl-source /path/to/trl --openenv-source /path/to/OpenEnv \
  --trainer-gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

The run saves the resolved recipe, periodic checkpoints, and the final PEFT adapter under the output directory. After qualification, evaluate the adapter against its own frozen parent before merging and quantizing for Ollama. Use the same tasks, model settings, and harness for both sides of the comparison.

The [E03 engineering training pilot](../.aiwg/planning/e03-engineering-training-pilot.md) defines the first live qualification, matched comparisons, and unattended-run gates.
