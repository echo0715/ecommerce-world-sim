#!/usr/bin/env bash
# Single agent, Qwen3 Next 80B on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/bedrock_qwen3_next_80b_solo.json single-aws-qwen "$@"
