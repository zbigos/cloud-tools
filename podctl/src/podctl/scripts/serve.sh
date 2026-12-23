#!/usr/bin/env bash
# Model-serving pod entrypoint: sshd, download the model to the volume once,
# then serve it on $PODCTL_PORT with vLLM or llama-server.
#
# Phases go to $PODCTL_PHASE_FILE so the client can follow along; on failure
# the container stays up so you can ssh in and look. Configured entirely by
# PODCTL_* env vars set in serve.build_serve_spec(); podctl prepends
# PODCTL_SSH_BOOTSTRAP (the contents of ssh-bootstrap.sh) when it builds the
# entrypoint.
set -u
dl_files() {  # dl_files REPO --local-dir DIR [--revision REV]; files from $PODCTL_MODEL_FILES
  local repo="$1" dir="$3" rev="${5:-main}" f
  for f in $PODCTL_MODEL_FILES; do
    [ -f "$dir/$f" ] && continue
    echo "fetching $f"
    curl -fL --retry 3 -C - ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} \
      -o "$dir/$f.part" "${PODCTL_HF_ENDPOINT:-https://huggingface.co}/$repo/resolve/$rev/$f" || return 1
    mv "$dir/$f.part" "$dir/$f" || return 1
  done
}
LOG="${PODCTL_LOG:-/var/log/podctl-serve.log}"
PHASE_FILE="${PODCTL_PHASE_FILE:-/run/podctl-phase}"
mkdir -p "$(dirname "$LOG")" "$(dirname "$PHASE_FILE")"
exec > >(tee -a "$LOG") 2>&1
phase() { echo "$1" > "$PHASE_FILE"; echo "[podctl $(date -u +%H:%M:%S)] $1"; }
hold() { phase "$1"; exec sleep infinity; }

if [ -z "${PODCTL_SKIP_SSHD:-}" ]; then
  phase "starting sshd"
  # its own bash, so its `set -e` holds even though we're in an `||`
  bash -c "$PODCTL_SSH_BOOTSTRAP" || hold "failed: sshd"
fi

DIR="$PODCTL_MODEL_DIR"
mkdir -p "$DIR" || hold "failed: cannot create $DIR (volume mounted?)"
if [ -f "$DIR/.podctl-complete" ]; then
  phase "model already on volume: $DIR"
else
  phase "downloading $PODCTL_MODEL_REPO -> $DIR"
  if [ -n "${PODCTL_MODEL_FILES:-}" ]; then
    # selected files over plain HTTPS: works in images without python (llama.cpp's),
    # and -C - resumes a partial file on retry
    command -v curl >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq curl >/dev/null; } \
      || hold "failed: no curl"
    DL=(dl_files)
  elif command -v hf >/dev/null 2>&1; then DL=(hf download);
  elif command -v huggingface-cli >/dev/null 2>&1; then DL=(huggingface-cli download);
  else pip install -q -U "huggingface_hub[cli]" && DL=(hf download); fi
  ok=""
  for i in 1 2 3 4 5; do
    if "${DL[@]}" "$PODCTL_MODEL_REPO" --local-dir "$DIR" ${PODCTL_MODEL_REVISION:+--revision "$PODCTL_MODEL_REVISION"}; then ok=1; break; fi
    echo "download attempt $i failed; retrying in $((i*15))s"; sleep $((i*15))
  done
  [ -n "$ok" ] || hold "failed: download"
  touch "$DIR/.podctl-complete"
  phase "download complete ($(du -sh "$DIR" | cut -f1))"
fi

ENGINE="${PODCTL_ENGINE:-vllm}"
eval "ARGS=(${PODCTL_ENGINE_ARGS:-})"  # shlex.join'ed by podctl
phase "loading model ($ENGINE)"
case "$ENGINE" in
  vllm)
    vllm serve "$DIR" --served-model-name "$PODCTL_SERVED_NAME" --host 0.0.0.0 --port "${PODCTL_PORT:-8000}" \
      "${ARGS[@]}" & ;;
  llama)
    # podctl keeps the key in VLLM_API_KEY on every pod; llama-server reads LLAMA_API_KEY
    if [ -n "${VLLM_API_KEY:-}" ]; then export LLAMA_API_KEY="$VLLM_API_KEY"; fi
    LS="$(command -v llama-server || echo /app/llama-server)"
    "$LS" --alias "$PODCTL_SERVED_NAME" --host 0.0.0.0 --port "${PODCTL_PORT:-8000}" "${ARGS[@]}" & ;;
  *) hold "failed: unknown engine $ENGINE" ;;
esac
VPID=$!
# both engines answer /health with 200 only once the model is loaded
until curl -sf "http://127.0.0.1:${PODCTL_PORT:-8000}/health" >/dev/null 2>&1; do
  kill -0 $VPID 2>/dev/null || hold "failed: $ENGINE exited (see log)"
  sleep "${PODCTL_HEALTH_INTERVAL:-5}"
done
phase "ready"
wait $VPID
hold "failed: $ENGINE exited (see log)"
