#!/usr/bin/env bash

resolve_model_path() {
  local candidate="$1"
  local config_path=""

  if [[ -f "$candidate/config.json" ]]; then
    printf '%s\n' "$candidate"
    return 0
  fi

  if [[ -d "$candidate/snapshots" ]]; then
    config_path="$(find "$candidate/snapshots" -mindepth 2 -maxdepth 2 -name config.json -print | sort | head -n 1)"
    if [[ -n "$config_path" ]]; then
      dirname "$config_path"
      return 0
    fi
  fi

  printf '%s\n' "$candidate"
}
