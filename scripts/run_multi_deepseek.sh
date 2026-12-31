#!/usr/bin/env bash
# Multi-agent (7 roles), DeepSeek-V4.1-Flash: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/tinker_deepseek_v41_flash_1214_full.json multi-deepseek "$@"
