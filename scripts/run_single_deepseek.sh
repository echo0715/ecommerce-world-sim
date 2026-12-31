#!/usr/bin/env bash
# Single agent, DeepSeek-V4.1-Flash: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/tinker_deepseek_v41_flash_1214_solo.json single-deepseek "$@"
