#!/usr/bin/env bash
# Run generated modules using the CLI installed in the pod image. Requires bash, git, curl, jq, rsync, SSH, flock.
# Do not trace credentials, even when invoked with bash -x/-v.
set +x +v
set -euo pipefail
umask 077

usage() {
  cat <<'HELP'
Usage: scripts/runpod.sh <command>
  up [--image IMAGE] [spec.json]  Create/resume the pod and wait for SSH
  status                      Show the selected pod
  exec -- <command> [args...]  Run a command in the remote workspace
  shell                       Open an interactive Bash session
  push <local> <remote-path>   Upload a module directory or input JSON file
  push-file <local> <remote>   Upload one explicit file, verify checksum, reuse matching file
  pull <remote-path> <local>   Download results (remote path relative to workspace)
  stop                        Stop the pod, preserving its volume
  delete --yes                Delete the pod and its volume, clearing local selection

Configuration: runpod/.env (or RUNPOD_ENV_FILE). See runpod/usage.md.
HELP
}
fail() { echo "runpod: $*" >&2; exit 2; }
case "${1:-help}" in help|-h|--help) usage; exit 0;; esac
root=$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)
cd "$root"
# Reject symlinks in every component, including parent directories. Never resolve
# an explicitly selected upload through a link into an unrelated local directory.
no_symlinks() {
  local part current=$PWD
  local parts=()
  [[ "$1" != *$'\n'* && "$1" != *$'\r'* ]] || fail 'newlines are not allowed in upload paths'
  [[ "$1" != /* ]] || current=/
  IFS=/ read -r -a parts <<< "$1"
  for part in "${parts[@]}"; do
    current="$current/$part"
    [[ ! -L "$current" ]] || fail "symlink not allowed: $current"
  done
}
private_file() {
  local mode
  [[ -f "$1" && -O "$1" ]] || fail "$2 must be a regular file owned by the current user"
  mode=$(stat -Lc '%a' -- "$1")
  (( (8#$mode & 077) == 0 )) || fail "$2 must not be accessible to group/others; use chmod 600 on that file"
}
env_file=${RUNPOD_ENV_FILE:-$root/runpod/.env}
if [[ -f "$env_file" ]]; then
  private_file "$env_file" 'RunPod configuration'
  # This is trusted local shell configuration, never a downloaded env file.
  # shellcheck source=/dev/null
  source "$env_file"
  set +x +v
elif [[ -n "${RUNPOD_ENV_FILE:-}" ]]; then
  fail "configuration file not found: $env_file"
fi
# The token is used only inside api(), not inherited by SSH/rsync subprocesses.
export -n RUNPOD_API_KEY RUNPOD_REGISTRY_AUTH_ID
for tool in git curl jq rsync ssh flock stat sha256sum; do
  command -v "$tool" >/dev/null || fail "required tool missing: $tool"
done
state=$(git rev-parse --git-path runpod)
mkdir -p "$state"
chmod 700 "$state"
# Independent worktrees have independent pod selections.
exec 9>"$state/lock"
flock -n 9 || fail "another RunPod command is active for this checkout"
if [[ ! -f "$state/workspace" ]]; then
  printf 'catena-%s\n' "$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')" > "$state/workspace"
fi
workspace="/workspace/$(cat "$state/workspace")"
api_url=https://api.runpod.io/v2
api() {
  [[ -n "${RUNPOD_API_KEY:-}" ]] || fail 'set RUNPOD_API_KEY in runpod/.env'
  [[ "$RUNPOD_API_KEY" != *$'\n'* && "$RUNPOD_API_KEY" != *$'\r'* ]] || fail 'invalid API key'
  # Keep headers and response bodies out of argv and ignore ~/.curlrc.
  local response status body
  response=$(curl -q --silent --show-error --proto '=https' --tlsv1.2 \
    --connect-timeout 15 --max-time 60 --write-out '\n%{http_code}' \
    --request "$1" --url "$api_url/$2" \
    --header @<(printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY") "${@:3}") || return $?
  status=${response##*$'\n'}
  body=${response%$'\n'*}
  if [[ "$status" != 2[0-9][0-9] ]]; then
    printf 'runpod: %s %s returned HTTP %s\n' "$1" "$2" "$status" >&2
    # Show only diagnostic strings; redact the token and request environment
    # values if the API echoes them. JSON quoting escapes terminal controls.
    printf '%s' "$body" | jq -c --slurpfile secrets <(
      printf '%s' "$RUNPOD_API_KEY" | jq -Rs .
      printf '%s' "${RUNPOD_REGISTRY_AUTH_ID:-}" | jq -Rs .
      printf '%s' "${payload:-null}" | jq '[.env // {} | .. | strings]'
    ) '
      ($secrets | flatten | map(select(length > 0)) | sort_by(length) | reverse) as $hide
      | [.title, .detail, (.errors // [] | .[])] | map(select(type == "string"))
      | map(reduce $hide[] as $secret (. ; split($secret) | join("[redacted]")))
      | select(length > 0)
    ' >&2 2>/dev/null || true
    # Only an explicit capacity rejection permits trying a different GPU.
    if [[ "$1" == POST && "$2" == pods && "$status" == 400 ]] &&
      jq -e '.detail == "There are no longer any instances available with the requested specifications. Please refresh and try again."' <<< "$body" >/dev/null 2>&1; then
      return 75
    fi
    return 22
  fi
  printf '%s' "$body"
}
create_pod() {
  local payload=$1 catalog query candidates candidate result rc
  if jq -e '.gpu.id != null or .cpu != null' <<< "$payload" >/dev/null; then
    printf '%s' "$payload" | api POST pods --header 'Content-Type: application/json' --data-binary @-
    return $?
  fi
  # Catalog filtering mirrors the placement constraints; creation remains the
  # authority because capacity can disappear between lookup and allocation.
  query=$(jq -r '
    {include: "AVAILABILITY", product: "POD", cloud: (.cloud // "SECURE"),
     count: (.gpu.count // 1), cudaVersions: (.gpu.allowedCudaVersions // [] | join(",")),
     minCudaVersion: .gpu.minCudaVersion, minVcpuCountPerGpu: .gpu.minVcpuCountPerGpu,
     minRamPerGpu: .gpu.minRamPerGpu}
    | to_entries | map(select(.value != null and .value != ""))
    | map("\(.key)=\(.value | tostring | @uri)") | join("&")
  ' <<< "$payload") || return $?
  catalog=$(api GET "catalog/gpus?$query") || return $?
  candidates=$(printf '%s' "$catalog" | jq -c --slurpfile spec <(printf '%s' "$payload") '
    ($spec[0].cloud // "SECURE" | ascii_downcase) as $cloud
    | [$spec[0].dataCenterIds // [] | .[]] as $centers
    | [.gpus[]
       | select(.manufacturer == "NVIDIA" and .[$cloud] == true)
       | select(.availability == "LOW" or .availability == "MEDIUM" or .availability == "HIGH")
       | select(($centers | length) == 0 or any(.dataCenters[]?;
           .id as $id | ($centers | index($id)) != null and .availability != "NONE"))
       | {id, price: .price[$cloud]}
       | select((.price | type) == "number" and .price > 0)]
    | sort_by(.price, .id) | .[]
  ') || return $?
  [[ -n "$candidates" ]] || fail 'no available NVIDIA GPUs match the pod specifications'
  while IFS= read -r candidate; do
    printf 'Trying GPU %s (catalog price $%s/hour)...\n' \
      "$(jq -r .id <<< "$candidate")" "$(jq -r .price <<< "$candidate")" >&2
    payload=$(jq --arg id "$(jq -r .id <<< "$candidate")" '.gpu.id = $id' <<< "$payload") || return $?
    if result=$(printf '%s' "$payload" | api POST pods --header 'Content-Type: application/json' --data-binary @-); then
      printf '%s' "$result"
      return 0
    else
      rc=$?
      # Never retry ambiguous failures: the previous request may have created a pod.
      [[ "$rc" == 75 ]] || return "$rc"
    fi
  done <<< "$candidates"
  fail 'no candidate GPU could be allocated; try again later'
}

selected() {
  [[ -s "$state/pod" ]] || fail 'no pod selected; run scripts/runpod.sh up'
  pod=$(cat "$state/pod")
  [[ "$pod" =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'invalid saved pod ID'
}
ssh_options() {
  [[ -n "${RUNPOD_SSH_KEY:-}" ]] || fail 'set RUNPOD_SSH_KEY to your private key'
  private_file "$RUNPOD_SSH_KEY" 'SSH private key'
  ssh_args=(-F /dev/null -i "$RUNPOD_SSH_KEY" -o IdentitiesOnly=yes
    -o ForwardAgent=no -o ForwardX11=no -o ClearAllForwardings=yes
    -o PermitLocalCommand=no -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no
    -o "UserKnownHostsFile=\"$state/known_hosts\"" -o GlobalKnownHostsFile=/dev/null
    -o "HostKeyAlias=runpod-${pod:-unselected}"
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
}
endpoint() {
  local info=$1
  host=$(jq -r '.ssh.direct.host // empty' <<< "$info")
  port=$(jq -r '.ssh.direct.port // empty' <<< "$info")
  [[ "$host" =~ ^[a-zA-Z0-9.:_-]+$ && "$port" =~ ^[0-9]+$ ]]
}
connect() {
  selected
  ssh_options
  local info
  info=$(api GET "pods/$pod")
  endpoint "$info" || fail 'SSH endpoint unavailable; run scripts/runpod.sh up'
}
remote() {
  local tty=()
  if [[ "${1:-}" == -t ]]; then tty=(-t); shift; fi
  # Arguments are deliberately quoted locally for remote Bash.
  # shellcheck disable=SC2029
  ssh "${ssh_args[@]}" -p "$port" "${tty[@]}" "root@$host" "bash -lc $(quote "$*")"
}
# Quote arguments for the remote Bash shell, including spaces and shell metacharacters.
quote() { printf '%q ' "$@"; }
transport() {
  # rsync parses -e itself: quotes are doubled, and backslashes are literal.
  local arg
  for arg in ssh "${ssh_args[@]}" -p "$port"; do
    printf "'%s' " "${arg//\'/\'\'}"
  done
}
relative_path() {
  [[ -n "$1" && "$1" != /* && "/$1/" != */../* ]] || fail 'remote path must be relative and cannot contain ..'
}
command=$1
shift
case "$command" in
  up)
    [[ -n "${RUNPOD_REGISTRY_AUTH_ID:-}" ]] || fail 'set RUNPOD_REGISTRY_AUTH_ID in runpod/.env'
    requested_image=${RUNPOD_IMAGE:-}
    spec=
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --image)
          [[ $# -ge 2 && -n "$2" ]] || fail '--image requires an image reference'
          requested_image=$2
          shift 2
          ;;
        -*) fail "unknown up option: $1";;
        *) [[ -z "$spec" ]] || fail 'usage: runpod up [--image IMAGE] [spec.json]'; spec=$1; shift;;
      esac
    done
    if [[ -n "$spec" && -z "$requested_image" ]]; then
      requested_image=$(jq -er '.image | select(type == "string" and length > 0)' "$spec")
    fi
    spec=${spec:-$root/runpod/pod.catena-dev.example.json}
    ssh_options
    if [[ -s "$state/pod" ]]; then
      selected
      info=$(api GET "pods/$pod")
      current_image=$(jq -r '.image // empty' <<< "$info")
      if [[ -n "$requested_image" && "$requested_image" != "$current_image" ]]; then
        fail "pod $pod uses $current_image; download results and delete it before selecting $requested_image"
      fi
      if [[ $(jq -r '.status' <<< "$info") == EXITED &&
            $(jq -r '.registry // empty' <<< "$info") != "$RUNPOD_REGISTRY_AUTH_ID" ]]; then
        payload=$(printf '%s' "$RUNPOD_REGISTRY_AUTH_ID" | jq -Rs '{registry: .}')
        printf '%s' "$payload" | api PATCH "pods/$pod" --header 'Content-Type: application/json' --data-binary @- >/dev/null
        info=$(api GET "pods/$pod")
      fi
      case $(jq -r '.status' <<< "$info") in
        EXITED) api POST "pods/$pod/action" --header 'Content-Type: application/json' --data '{"action":"start"}' >/dev/null;;
        PROVISIONING|STARTING|RUNNING) ;;
        *) fail "pod $pod cannot be resumed; check its status in the RunPod console";;
      esac
    else
      payload=$(jq --arg image "$requested_image" \
        --rawfile registry <(printf '%s' "$RUNPOD_REGISTRY_AUTH_ID") '
        del(._comment)
        | if $image != "" then .image = $image else . end
        | .registry = $registry
      ' "$spec")
      info=$(create_pod "$payload")
      pod=$(jq -er '.id | select(type == "string" and length > 0)' <<< "$info")
      printf '%s\n' "$pod" > "$state/pod"
    fi
    # Select a per-pod host-key identity now that creation/resume resolved the ID.
    selected
    ssh_options
    timeout=${RUNPOD_READY_TIMEOUT:-300}
    [[ "$timeout" =~ ^[1-9][0-9]*$ ]] || fail 'RUNPOD_READY_TIMEOUT must be a positive number of seconds'
    deadline=$((SECONDS + timeout))
    echo "Waiting for pod $pod SSH..." >&2
    while true; do
      info=$(api GET "pods/$pod")
      case $(jq -r '.status' <<< "$info") in
        ERROR|TERMINATED|EXITED) fail "pod $pod stopped before SSH became ready; check the RunPod console";;
      esac
      if endpoint "$info" && remote true >/dev/null 2>&1; then break; fi
      (( SECONDS < deadline )) || fail "SSH readiness timed out; pod $pod remains selected (status/stop available)"
      sleep 3
    done
    echo "Ready: pod $pod, image $(jq -r .image <<< "$info")"
    ;;
  status) [[ $# == 0 ]] || fail 'usage: runpod status'; selected; api GET "pods/$pod" | jq '{id, name, status, image}';;
  exec)
    [[ "${1:-}" == -- ]] || fail 'usage: runpod exec -- command [args...]'
    shift
    [[ $# -gt 0 ]] || fail 'a remote command is required'
    connect
    remote "mkdir -p $(quote "$workspace")"
    remote "cd $(quote "$workspace") && $(quote "$@")"
    ;;
  shell)
    [[ $# == 0 ]] || fail 'usage: runpod shell'
    connect
    remote "mkdir -p $(quote "$workspace")"
    remote -t "cd $(quote "$workspace") && exec bash -i"
    ;;
  push-file)
    [[ $# == 2 ]] || fail 'usage: runpod push-file <local-file> <remote-path>'
    no_symlinks "$1"
    [[ -f "$1" ]] || fail 'push-file requires a regular file'
    relative_path "$2"
    checksum=$(sha256sum -- "$1")
    checksum=${checksum%% *}
    connect
    remote "mkdir -p $(quote "$workspace/$(dirname "$2")")"
    if remote "test -f $(quote "$workspace/$2") && test \"\$(sha256sum -- $(quote "$workspace/$2") | cut -d ' ' -f1)\" = $(quote "$checksum")"; then
      echo "Cached: $2"
    else
      temporary="$workspace/$2.partial"
      rsync -pt -s --partial -e "$(transport)" -- "$1" "root@$host:$temporary"
      remote "test \"\$(sha256sum -- $(quote "$temporary") | cut -d ' ' -f1)\" = $(quote "$checksum") && mv -- $(quote "$temporary") $(quote "$workspace/$2")"
    fi
    ;;
  push|pull)
    [[ $# == 2 ]] || fail "usage: runpod $command <source> <destination>"
    if [[ "$command" == push ]]; then
      relative_path "$2"
      no_symlinks "$1"
      if [[ -d "$1" ]]; then
        no_symlinks "$1/meta.json"
        [[ -f "$1/meta.json" ]] || fail 'module directory must contain meta.json'
        source_file=$(jq -er '.source_file | select(. == "source.cu" or . == "source.hip")' "$1/meta.json") || fail 'module metadata must reference source.cu or source.hip'
        no_symlinks "$1/$source_file"
        [[ -f "$1/$source_file" ]] || fail "module source missing: $source_file"
        connect
        remote "mkdir -p $(quote "$workspace/$2")"
        printf '%s\n' meta.json "$source_file" | rsync -ptz -s --files-from=- \
          -e "$(transport)" -- "${1%/}/" "root@$host:$workspace/${2%/}/"
      else
        [[ -f "$1" && "$1" == *.json ]] || fail 'push expects a generated module directory or input JSON file'
        jq -e 'type == "array"' "$1" >/dev/null || fail 'input JSON must be an array of ABI arguments'
        connect
        remote "mkdir -p $(quote "$workspace/$(dirname "$2")")"
        rsync -ptz -s -e "$(transport)" -- "$1" "root@$host:$workspace/$2"
      fi
    else
      relative_path "$1"
      connect
      rsync -rlptz -s -e "$(transport)" -- "root@$host:$workspace/$1" "$2"
    fi
    ;;
  stop) [[ $# == 0 ]] || fail 'usage: runpod stop'; selected; api POST "pods/$pod/action" --header 'Content-Type: application/json' --data '{"action":"stop"}' >/dev/null; echo "Stopped pod $pod";;
  delete)
    [[ $# == 1 && "$1" == --yes ]] || fail 'usage: runpod delete --yes (deletes the pod volume)'
    selected
    api DELETE "pods/$pod" >/dev/null
    rm -f "$state/pod"
    echo "Deleted pod $pod"
    ;;
  *) fail "unknown command: $command";;
esac
