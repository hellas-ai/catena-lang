#!/usr/bin/env bash
# Host-side Bash orchestration, invoked locally or through runpod.sh exec.
# No repository or build tools are needed here. All paths refer to this host.
set -euo pipefail
base=$1
runner=$2
action=$3
shift 3
fail() { echo "models: $*" >&2; exit 1; }
mkdir -p "$base/deployments" "$base/locks"
if [[ "$action" == list ]]; then
  shopt -s nullglob
  for file in "$base"/deployments/*.json; do jq -r '[.name,.model,.module] | @tsv' "$file"; done
  exit
fi
name=$1
shift
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'invalid deployment name'
file=$base/deployments/$name.json
exec 9>"$base/locks/deployment-$name.lock"
flock 9
if [[ "$action" == publish ]]; then
  [[ ! -e "$file" || ${2:-} == --replace ]] || fail "deployment $name exists; use --replace to redeploy"
  temporary=$(mktemp "$file.XXXXXX")
  printf '%s\n' "$1" | jq . >"$temporary"
  mv -- "$temporary" "$file"
  cat "$file"
  exit
fi
[[ -f "$file" ]] || fail "deployment $name is absent on this host; use models.sh deploy"
if [[ "$action" == undeploy ]]; then
  rm -- "$file"
  printf 'Undeployed %s. Cached modules, weights, and results retained.\n' "$name"
  exit
fi
if [[ "$action" == info ]]; then cat "$file"; exit; fi
[[ "$action" == run ]] || fail "unknown host action: $action"
operation=$1
output=$2
shift 2
expected=$(jq -cS .runner "$file")
actual=$("$runner" info | jq -cS .)
[[ "$actual" == "$expected" ]] || fail 'runner differs from deployment; rebuild image/redeploy before execution'
manifest=$(jq -er .manifest "$file")
module=$(jq -er .module "$file")
cache=$(jq -er .cache "$file")
source_json=$(jq -c .source "$file")
source_kind=$(jq -er '.source | keys[0]' "$file")
source_value=$(jq -er '.source[]' "$file")
# A prepared bundle pins both the checkpoint revision and converted files.
prepared=$(jq -r '.prepared // empty' "$file")
[[ -z "$prepared" ]] || { source_kind=prepared; source_value=$prepared; }
# Only weight preparation may explicitly replace the deployment's weight source.
if [[ "$operation" == prepare && $# -gt 0 ]]; then
  [[ $# == 2 && "$1" =~ ^--(checkpoint|prepared|revision)$ ]] || fail 'invalid weight source'
  source_kind=${1#--}; source_value=$2; shift 2
  source_json=$(jq -n --arg key "$source_kind" --arg value "$source_value" '{($key):$value}')
fi
args=("$operation" --manifest "$manifest" --cache "$cache" --output "$output" "--$source_kind" "$source_value")
[[ "$operation" == prepare ]] || args+=(--module "$module")
[[ -z ${CATENA_BIN:-} ]] || args+=(--catena "$CATENA_BIN")
mkdir -p "$output"
status=0
"$runner" "${args[@]}" "$@" >"$output/runner.log" 2>&1 || status=$?
cat "$output/runner.log"
# Pin the resolved bundle after a successful operation.
if [[ $status == 0 ]]; then
  temporary=$(mktemp "$file.XXXXXX")
  jq --slurpfile result "$output/result.json" --argjson source "$source_json" \
    '.source=$source | .prepared=$result[0].prepared | .checkpoint=$result[0].checkpoint | .weights_key=$result[0].weights_key' \
    "$file" >"$temporary"
  mv -- "$temporary" "$file"
fi
exit "$status"
