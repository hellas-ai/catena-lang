#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
  cat <<'HELP'
Usage: scripts/e2e-tests.sh [--runpod | --prepare-only] [--case NAME] [--target cuda|hip]
  Default: export, verified codegen, local GPU execution, compare expected outputs.
  --runpod        Execute on the already running pod selected by scripts/runpod.sh.
  --prepare-only  Export and verified codegen without GPU execution.
  --case NAME     Select one folder under tests/e2e (default: all).
  --target        GPU dialect (default: cuda); the execution host needs its toolkit.
HELP
}
fail() { echo "e2e: $*" >&2; exit 1; }
mode=local
target=cuda
selected_case=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runpod|--prepare-only)
      [[ "$mode" == local ]] || fail 'choose only one execution mode'
      mode=${1#--}; shift;;
    --case|--target)
      [[ $# -ge 2 ]] || fail "$1 needs a value"
      if [[ "$1" == --case ]]; then selected_case=$2; else target=$2; fi
      shift 2;;
    -h|--help) usage; exit 0;;
    *) fail "unknown option: $1";;
  esac
done
[[ "$target" == cuda || "$target" == hip ]] || fail 'target must be cuda or hip'
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
for tool in cargo lake jq; do command -v "$tool" >/dev/null || fail "required tool missing: $tool"; done
shopt -s nullglob
if [[ -n "$selected_case" ]]; then
  [[ "$selected_case" =~ ^[a-zA-Z0-9_-]+$ && -f "tests/e2e/$selected_case/test.json" ]] || fail 'unknown test case'
  cases=("tests/e2e/$selected_case")
else
  cases=()
  for config in tests/e2e/*/test.json; do cases+=("${config%/test.json}"); done
fi
[[ ${#cases[@]} -gt 0 ]] || fail 'no test cases found'
compiler=nvcc
[[ "$target" != hip ]] || compiler=hipcc
if [[ "$mode" == local ]]; then
  command -v "$compiler" >/dev/null || fail "$compiler unavailable; use --runpod or --prepare-only"
fi
mkdir -p build/e2e
run=$(mktemp -d "build/e2e/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Artifacts: $run"
git rev-parse HEAD > "$run/revision.txt"
git status --short > "$run/worktree.txt"
printf 'mode=%s\ntarget=%s\n' "$mode" "$target" > "$run/settings.txt"
step() {
  local log=$1; shift
  if "$@" > "$log" 2>&1; then return 0; fi
  echo "Failed; see $log" >&2
  tail -n 20 "$log" >&2
  return 1
}
if [[ "$mode" == runpod ]]; then
  step "$run/pod.json" ./scripts/runpod.sh status || exit 1
  jq -e '.status == "RUNNING"' "$run/pod.json" >/dev/null || fail 'start the selected pod with scripts/runpod.sh up'
  step "$run/remote-toolkit.log" ./scripts/runpod.sh exec -- which "$compiler" || exit 1
fi
echo 'Building CLI...'
step "$run/build.log" cargo build --locked -p catena-cli || exit 1
cli="$(cargo metadata --no-deps --format-version 1 | jq -r .target_directory)/debug/catena"
passed=0
failed=0
prepared=0
for project in "${cases[@]}"; do
  name=${project##*/}
  out="$run/$name"
  mkdir -p "$out/results"
  cp -R "$project/inputs" "$project/expected" "$out/"
  cp "$project/test.json" "$out/"
  inputs=("$out"/inputs/*.json)
  [[ ${#inputs[@]} -gt 0 ]] || fail "$name has no inputs"
  for input in "${inputs[@]}"; do
    [[ -f "$out/expected/${input##*/}" ]] || fail "$input has no matching expected output"
  done
  module=$(jq -er .module "$project/test.json")
  program=$(jq -er .program "$project/test.json")
  certificate=$(jq -er .certificate "$project/test.json")
  echo "Preparing $name..."
  if ! step "$out/export.log" "$cli" lean export "$module" --project "$project" \
      --program "$program" --certificate "$certificate" -o "$out/program.ndjson" ||
     ! step "$out/codegen.log" "$cli" codegen "$out/program.ndjson" --program "$program" \
      --certificate "$certificate" --target "$target" --output-dir "$out/module"; then
    failed=$((failed+1)); continue
  fi
  prepared=$((prepared+1))
  [[ "$mode" != prepare-only ]] || continue
  if [[ "$mode" == runpod ]]; then
    if ! step "$out/upload.log" ./scripts/runpod.sh push "$out/module" "$out/module" ||
       ! step "$out/remote-results.log" ./scripts/runpod.sh exec -- mkdir -p "$out/results"; then
      failed=$((failed+1)); continue
    fi
  fi
  for input in "${inputs[@]}"; do
    fixture=${input##*/}; fixture=${fixture%.json}
    result="$out/results/$fixture.json"
    echo "Running $name / $fixture..."
    if [[ "$mode" == runpod ]]; then
      if ! step "$out/$fixture-upload.log" ./scripts/runpod.sh push "$input" "$out/inputs/$fixture.json" ||
         ! step "$out/$fixture-run.log" ./scripts/runpod.sh exec -- catena runtime run "$out/module" \
           --inputs "$out/inputs/$fixture.json" --output "$result" ||
         ! step "$out/$fixture-download.log" ./scripts/runpod.sh pull "$result" "$result"; then
        failed=$((failed+1)); continue
      fi
    elif ! step "$out/$fixture-run.log" "$cli" runtime run "$out/module" --inputs "$input" --output "$result"; then
      failed=$((failed+1)); continue
    fi
    if step "$out/$fixture-compare.log" jq -e --slurpfile expected "$out/expected/$fixture.json" \
        -f tests/e2e/compare.jq "$result"; then
      echo "PASS $name / $fixture"
      passed=$((passed+1))
    else
      echo "FAIL $name / $fixture (expected: $out/expected/$fixture.json; actual: $result)" >&2
      failed=$((failed+1))
    fi
  done
done
if [[ "$mode" == prepare-only ]]; then
  echo "Prepared $prepared programs; $failed failures. GPU execution was not run."
else
  echo "$passed passed; $failed failures. Results: $run"
fi
[[ "$failed" == 0 ]]
