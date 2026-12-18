#!/usr/bin/env bash
# Sourced by models.sh. Builds are local and always use certificate verification.
build_model() (
  set -euo pipefail
  local model=$1 target=$2 manifest=$root/models/$1/model.json binary key artifact temporary start exported finished
  [[ -f "$manifest" ]] || fail "no model manifest: $manifest"
  if [[ -n ${CATENA_BIN:-} ]]; then
    binary=$(command -v "$CATENA_BIN")
    binary=$(realpath "$binary")
    progress "Using Catena binary: $binary"
  else
    (cd "$root" && timed_step "Building local Catena CLI" "" cargo build --locked -p catena-cli >&2)
    binary=$root/target/debug/catena
  fi
  progress "Hashing model sources and checking the verified build cache..."
  key=$({
    cd "$root"
    while IFS= read -r -d '' file; do sha256sum -- "$file"; done < <(
      find models crates/catena-lean-core/lean -name .lake -prune -o -name '*.lean' -print0 | sort -z
    )
    sha256sum -- lakefile.toml lake-manifest.json lean-toolchain "$manifest" "$binary" scripts/model-build.sh
    printf '%s\n' "$target"
  } | sha256sum)
  key=${key%% *}
  artifact=$root/build/models/cache/programs/$key
  mkdir -p "$root/build/models/cache/locks" "$(dirname "$artifact")"
  exec 8>"$root/build/models/cache/locks/$key.lock"
  timed_step "Acquiring build cache lock" "" flock 8
  if [[ ! -d "$artifact" ]]; then
    temporary=$(mktemp -d "${artifact}.partial.XXXXXX")
    # Failed builds are retained for diagnosis and never admitted to the cache.
    trap 'printf "Build failed; artifacts: %s\n" "$temporary" >&2' ERR
    progress "Build log: $temporary/build.log"
    start=${EPOCHREALTIME/,/.}
    timed_step "Compiling Lean and exporting $model program and certificate" "$temporary/build.log" \
      "$binary" lean export "$(jq -er .module "$manifest")" --project "$root" \
      --program "$(jq -er .program "$manifest")" --certificate "$(jq -er .certificate "$manifest")" \
      -o "$temporary/program.ndjson"
    exported=${EPOCHREALTIME/,/.}
    timed_step "Verifying certificate and generating $target source" "$temporary/build.log" \
      "$binary" codegen "$temporary/program.ndjson" --program "$(jq -er .program "$manifest")" \
      --certificate "$(jq -er .certificate "$manifest")" --target "$target" \
      --output-dir "$temporary/module"
    finished=${EPOCHREALTIME/,/.}
    (cd "$temporary/module" && sha256sum -- meta.json "$(jq -er .source_file meta.json)") >"$temporary/module.sha256"
    jq -n --arg key "$key" --arg target "$target" --argjson start "$start" \
      --argjson exported "$exported" --argjson finished "$finished" \
      '{key:$key,target:$target,timings:{export_seconds:($exported-$start),verify_codegen_seconds:($finished-$exported)}}' >"$temporary/build.json"
    mv -- "$temporary" "$artifact"
    trap - ERR
    progress "Verification and $target generation complete."
  else
    progress "Reusing cached verified $target module: $artifact"
  fi
  progress "Checking generated module checksums..."
  (cd "$artifact/module" && sha256sum --check --status ../module.sha256) || fail "corrupt module cache: $artifact"
  progress "Build ready: $artifact (timings: $artifact/build.json)"
  printf '%s\n' "$artifact"
)
