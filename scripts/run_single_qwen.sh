#!/usr/bin/env bash
# Single agent, Qwen4-35B-A3B: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/tinker_qwen4_35b_solo.json single-qwen "$@"
