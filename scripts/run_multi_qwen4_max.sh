#!/usr/bin/env bash
# Multi-agent (7 roles), Qwen4 Max on Alibaba Cloud Model Studio: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/alibaba_qwen4_max.json multi-qwen4-max "$@"
