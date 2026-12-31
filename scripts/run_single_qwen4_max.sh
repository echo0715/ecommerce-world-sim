#!/usr/bin/env bash
# Single agent, Qwen4 Max on Alibaba Cloud Model Studio: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/alibaba_qwen4_max_solo.json single-qwen4-max "$@"
