#!/usr/bin/env bash
# Run the grader prompt loop on one Colab runtime.
#
#   scripts/loop.sh start     create the runtime and leave a vLLM server running on it
#   scripts/loop.sh run ID    grade the search set with experiments/ID/prompt.md, record the scores
#   scripts/loop.sh stop      stop the runtime (its files are lost; results are already local)
#
# The runtime clones the pushed commit of the current branch once, so the
# evaluation code stays fixed for the whole loop. Keep MODEL and VLLM_ARGS
# the same for every experiment: scores from different servers are not comparable.
set -euo pipefail
cd "$(dirname "$0")/.."

SESSION="${SESSION:-medgemma-loop}"
MODEL="${MODEL:-unsloth/medgemma-1.5-4b-it}"
VLLM_ARGS="${VLLM_ARGS---quantization fp8}"
PORT=18000  # Colab's own server already listens on 8080
REPO=/content/repo

# Run one shell line on the runtime. --timeout 0: installs and model loading are silent for minutes.
remote() { printf '!%s\n' "$1" | colab exec -s "$SESSION" --timeout 0; }

case "${1:-}" in
start)
  branch=$(git rev-parse --abbrev-ref HEAD)
  git fetch -q origin "$branch"
  git diff --quiet "origin/$branch" HEAD -- src pyproject.toml experiments/search_set.json ||
    { echo "Push first: the runtime installs origin/$branch." >&2; exit 1; }
  colab new -s "$SESSION" --gpu "${GPU:-L4}"
  colab upload -s "$SESSION" "$0" /content/loop.sh
  remote "BRANCH=$branch MODEL=$MODEL VLLM_ARGS='$VLLM_ARGS' bash /content/loop.sh setup"
  ;;
setup)  # runs ON the runtime
  git clone --depth 1 -b "$BRANCH" https://github.com/pauljeffrey/medgemma-Jev.git "$REPO"
  # pyproject asks for Python >= 3.13; let an older Colab Python try anyway.
  pip install -q --ignore-requires-python -e "$REPO" uv
  python -c 'from medgemma_jev.meta_eval.dataset import download_dataset; download_dataset()'
  # vLLM gets its own venv: it needs numpy<2.5 and this repo needs numpy>=2.5.4.
  uv venv -q --python 3.13 /content/vllm-env
  uv pip install -q -p /content/vllm-env --no-build --torch-backend=auto "vllm==0.34.0"
  # setsid and nohup detach the server, so it outlives this script.
  # shellcheck disable=SC2086
  setsid nohup /content/vllm-env/bin/vllm serve "$MODEL" --port "$PORT" --api-key local \
    --max-model-len 6144 --max-num-seqs 8 --gpu-memory-utilization 0.92 $VLLM_ARGS \
    >/content/vllm.log 2>&1 </dev/null &
  until curl -sf "http://localhost:$PORT/health" >/dev/null; do
    kill -0 $! 2>/dev/null || { tail -50 /content/vllm.log; exit 1; }
    sleep 5
  done
  echo "vLLM ready"
  ;;
run)
  id="${2:?Usage: $0 run ID}"
  dir="experiments/$id"
  [[ "$id" =~ ^[0-9]{3}_[a-z0-9_]+$ ]] || { echo "IDs look like 001_short_name." >&2; exit 1; }
  [[ ! -e "$dir/scores.json" ]] || { echo "$id is already scored." >&2; exit 1; }
  uv run python -c "from medgemma_jev.meta_eval.solver import load_prompt; load_prompt('$id')"
  remote "mkdir -p $REPO/$dir && rm -rf /content/logs/$id"
  colab upload -s "$SESSION" "$dir/prompt.md" "$REPO/$dir/prompt.md"
  # 100 samples take about 5 minutes; a run that needs 20 is stuck.
  remote "cd $REPO && VLLM_BASE_URL=http://localhost:$PORT/v1 VLLM_API_KEY=local timeout 1200 \
    inspect eval src/medgemma_jev/meta_eval/task.py --model vllm/$MODEL -T experiment=$id \
    -T sample_set=search --max-connections 8 --log-dir /content/logs/$id --display plain"
  log=$(colab ls -s "$SESSION" "/content/logs/$id" | grep -o '[^ /]*\.eval' | head -1)
  colab download -s "$SESSION" "/content/logs/$id/$log" "$dir/run.eval"
  uv run python -m medgemma_jev.meta_eval.loop record "$id"
  ;;
stop) colab stop -s "$SESSION" ;;
*) sed -n '2,6p' "$0" >&2; exit 1 ;;
esac
