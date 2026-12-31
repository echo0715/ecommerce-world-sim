#!/usr/bin/env bash
# Multi-agent (7 roles), Qwen4-35B-A3B: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/tinker_qwen4_35b_full.json multi-qwen "$@"
