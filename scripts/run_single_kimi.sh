#!/usr/bin/env bash
# Single agent, Kimi-K3.1-Pro: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/tinker_kimi_k31_pro_solo.json single-kimi "$@"
