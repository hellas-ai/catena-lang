#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fail() { echo "models: $*" >&2; exit 1; }
progress() { printf '[models] %s\n' "$*" >&2; }
# Only quiet, logged steps redraw a line; SSH prompts and command output stay visible.
timed_step() (
  label=$1 log=$2
  shift 2
  started=$SECONDS
  child= live= status=0
  cleanup_step() {
    if [[ -n "$child" ]]; then
      kill "$child" 2>/dev/null || :
      wait "$child" 2>/dev/null || :
    fi
  }
  trap cleanup_step EXIT
  trap 'printf "\n" >&2; exit 130' INT
  trap 'printf "\n" >&2; exit 143' TERM
  if [[ -n "$log" && -t 2 && ${TERM:-dumb} != dumb ]]; then
    live=yes
    printf '\r\033[K[models] %s (0s)' "$label" >&2
  else
    progress "$label..."
  fi
  if [[ -n "$log" ]]; then
    "$@" >>"$log" 2>&1 <&0 &
  else
    "$@" <&0 &
  fi
  child=$!
  if [[ -n "$live" ]]; then
    while kill -0 "$child" 2>/dev/null; do
      printf '\r\033[K[models] %s (%ds)' "$label" "$((SECONDS-started))" >&2
      sleep 1
    done
  fi
  wait "$child" || status=$?
  child=
  [[ -z "$live" ]] || printf '\r\033[K' >&2
  if [[ $status == 0 ]]; then
    progress "$label — done in $((SECONDS-started))s"
  else
    progress "$label — failed after $((SECONDS-started))s (exit $status)"
  fi
  exit "$status"
)
usage() {
  cat <<'HELP'
Usage:
  models.sh deploy MODEL --name NAME [--backend local|runpod] [--target cuda|hip]
            [--revision REV | --checkpoint HOST_PATH | --prepared HOST_PATH] [--replace]
  models.sh build MODEL [--target cuda|hip]
  models.sh list [--backend local|runpod]
  models.sh info NAME [--backend local|runpod]
  models.sh undeploy NAME [--backend local|runpod]
  models.sh weights prepare NAME [--backend local|runpod]
            [--revision REV | --checkpoint HOST_PATH | --prepared HOST_PATH]
  models.sh weights upload NAME --prepared LOCAL_BUNDLE [--backend runpod]
  models.sh generate NAME --prompt TEXT [--backend local|runpod] [runner options]
  models.sh forward NAME --prompt TEXT [--backend local|runpod] [runner options]

Backend defaults to local. Deploy builds/verifies and publishes artifacts.
Forward/generate use an existing deployment: no build or upload.
Runner options: --max-new-tokens, --temperature, --top-p, --seed, --device,
                --raw, --model-options JSON.
HELP
}
[[ $# -gt 0 ]] || { usage; exit 0; }
action=$1; shift
[[ "$action" != --help && "$action" != -h ]] || { usage; exit 0; }
if [[ "$action" == weights ]]; then
  [[ $# -gt 0 ]] || fail 'weights requires prepare or upload'
  action=weights-$1; shift
fi
case "$action" in deploy|undeploy|build|info|weights-prepare|weights-upload|generate|forward)
  [[ $# -gt 0 ]] || fail "$action requires a name"
  subject=$1; shift
  [[ "$subject" =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'invalid model/deployment name';;
  list) subject=;;
  *) fail "unknown command: $action";;
esac
backend=local target=cuda target_set= name= replace= source_kind= source_value= runner_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --raw) runner_args+=("$1"); shift;;
    --replace) replace=--replace; shift;;
    --backend|--target|--name|--checkpoint|--prepared|--revision|--prompt|--max-new-tokens|--temperature|--top-p|--seed|--device|--model-options)
      [[ $# -ge 2 ]] || fail "$1 needs a value"
      option=$1 value=$2; shift 2
      case "$option" in
        --backend) backend=$value;; --target) target=$value; target_set=yes;; --name) name=$value;;
        --checkpoint|--prepared|--revision)
          [[ -z "$source_kind" ]] || fail 'choose only one weight source'
          source_kind=${option#--}; source_value=$value;;
        *) runner_args+=("$option" "$value");;
      esac;;
    *) fail "unknown option: $1";;
  esac
done
[[ "$backend" == local || "$backend" == runpod ]] || fail '--backend must be local or runpod'
[[ "$target" == cuda || "$target" == hip ]] || fail '--target must be cuda or hip'
[[ "$backend" != runpod || "$target" == cuda ]] || fail 'RunPod requires CUDA'
[[ -z "$target_set" || "$action" == deploy || "$action" == build ]] || fail '--target belongs to deploy/build'
[[ "$action" == deploy || ( -z "$name" && -z "$replace" ) ]] || fail '--name/--replace require deploy'
[[ "$action" == generate || "$action" == forward || ${#runner_args[@]} == 0 ]] || fail 'execution options require forward/generate'
[[ -z "$source_kind" || "$action" == deploy || "$action" == weights-prepare || "$action" == weights-upload ]] || fail 'change weights with weights prepare'
for tool in jq flock sha256sum; do command -v "$tool" >/dev/null || fail "$tool is required"; done
pod() { "$root/scripts/runpod.sh" "$@"; }
host_code=$(cat "$root/scripts/models-host.sh")
base=$root/build/models/host
[[ "$backend" == local ]] || base=models
host() {
  if [[ "$backend" == runpod ]]; then
    pod exec -- bash -c "$host_code" models-host "$base" catena-model-runner "$@"
  elif [[ "$1" == run ]]; then
    CATENA_BIN=${CATENA_BIN:-$root/target/debug/catena} uv run --locked --project "$root/apps/model-runner" --extra execution \
      bash -c "$host_code" models-host "$base" catena-model-runner "$@"
  else
    bash -c "$host_code" models-host "$base" catena-model-runner "$@"
  fi
}
case "$action" in
  list) host list; exit;;
  info) host info "$subject"; exit;;
  undeploy) host undeploy "$subject"; exit;;
  build|deploy)
    source "$root/scripts/model-build.sh"
    if [[ "$action" == deploy ]]; then
      name=${name:-$subject}
      [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'invalid deployment name'
      progress "Deploying $subject as $name on $backend ($target)."
      identity=$(timed_step "Checking local runner version" "" uv run --locked --project "$root/apps/model-runner" catena-model-runner info)
      if [[ "$backend" == runpod ]]; then
        remote_identity=$(timed_step "Connecting to RunPod and checking runner compatibility" "" pod exec -- catena-model-runner info)
        [[ $(jq -cS . <<<"$identity") == $(jq -cS . <<<"$remote_identity") ]] || fail 'runner/image mismatch; rebuild the image'
      fi
    fi
    artifact=$(build_model "$subject" "$target")
    [[ "$action" != build ]] || { printf '%s\n' "$artifact"; exit; }
    key=${artifact##*/}
    destination=$base/artifacts/$key
    manifest=$root/models/$subject/model.json
    if [[ "$backend" == runpod ]]; then
      timed_step "Uploading generated $target module" "" pod push "$artifact/module" "$destination/module"
      timed_step "Uploading model manifest" "" pod push-file "$manifest" "$destination/model.json"
      timed_step "Uploading build metadata" "" pod push-file "$artifact/build.json" "$destination/build.json"
    else
      progress "Copying module, manifest, and build metadata to $destination..."
      mkdir -p "$destination"
      cp -r -- "$artifact/module" "$destination/"
      cp -- "$manifest" "$destination/model.json"
      cp -- "$artifact/build.json" "$destination/build.json"
    fi
    source_kind=${source_kind:-revision}; source_value=${source_value:-main}
    descriptor=$(jq -n --arg name "$name" --arg model "$subject" --arg path "$destination" \
      --arg cache "$base/cache" --arg kind "$source_kind" --arg value "$source_value" --argjson runner "$identity" \
      '{version:1,name:$name,model:$model,module:($path+"/module"),manifest:($path+"/model.json"),build:($path+"/build.json"),cache:$cache,source:{($kind):$value},runner:$runner}')
    timed_step "Publishing deployment $name" "" host publish "$name" "$descriptor" "$replace"
    progress "Deployment $name is ready on $backend. Weights and native compilation are prepared when you run it."
    progress "Run: ./scripts/models.sh generate $name --backend $backend --prompt 'Hello'"
    exit;;
esac
# Resolve on the execution host, never from a stale local copy.
host info "$subject" >/dev/null
if [[ "$action" == weights-upload ]]; then
  [[ "$backend" == runpod && "$source_kind" == prepared && -d "$source_value" ]] || fail 'upload requires --backend runpod --prepared LOCAL_BUNDLE'
  bundle=$(realpath "$source_value")
  [[ -f "$bundle/prepared.json" ]] || fail 'bundle has no prepared.json'
  key=$(sha256sum "$bundle/prepared.json"); key=${key%% *}
  destination=$base/cache/uploads/$key
  while IFS= read -r file; do
    [[ -n "$file" && "$file" != /* && "/$file/" != */../* ]] || fail 'invalid bundle path'
    expected=$(jq -er --arg file "$file" '.files[$file].sha256' "$bundle/prepared.json")
    actual=$(sha256sum -- "$bundle/$file"); actual=${actual%% *}
    [[ "$actual" == "$expected" ]] || fail "corrupt bundle file: $file"
    pod push-file "$bundle/$file" "$destination/$file"
  done < <(jq -r '.files | keys[]' "$bundle/prepared.json")
  pod push-file "$bundle/prepared.json" "$destination/prepared.json"
  source_kind=prepared source_value=$destination action=weights-prepare
fi
operation=$action
[[ "$operation" != weights-prepare ]] || operation=prepare
if [[ "$operation" == prepare && -n "$source_kind" ]]; then runner_args=("--$source_kind" "$source_value"); fi
mkdir -p "$root/build/models/$subject"
output=$(mktemp -d "$root/build/models/$subject/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
execution=$output/execution
[[ "$backend" == local ]] || execution=$base/runs/${output##*/}
start=${EPOCHREALTIME/,/.}
status=0
host run "$subject" "$operation" "$execution" "${runner_args[@]}" >"$output/runtime.log" 2>&1 || status=$?
cat "$output/runtime.log"
if [[ "$backend" == runpod ]]; then
  mkdir -p "$output/execution"
  pod pull "$execution/" "$output/execution/" >>"$output/runtime.log" 2>&1 || { [[ $status != 0 ]] || status=1; }
fi
[[ $status == 0 ]] || fail "execution failed; artifacts: $output"
[[ -f "$output/execution/result.json" ]] || fail "runner result is missing; inspect $output/runtime.log and $output/execution"
finished=${EPOCHREALTIME/,/.}
jq --arg backend "$backend" --argjson start "$start" --argjson end "$finished" \
  '.backend=$backend | .timings.run_and_retrieve_seconds=($end-$start)' "$output/execution/result.json" >"$output/result.json"
printf 'Result: %s\n' "$output/result.json" >&2
