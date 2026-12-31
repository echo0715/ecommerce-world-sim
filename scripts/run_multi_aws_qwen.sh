#!/usr/bin/env bash
# Multi-agent (7 roles), Qwen3 Next 80B on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/bedrock_qwen3_next_80b.json multi-aws-qwen "$@"
