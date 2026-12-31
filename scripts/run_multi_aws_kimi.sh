#!/usr/bin/env bash
# Multi-agent (7 roles), Kimi K3.1 Pro on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/bedrock_kimi_k31_pro.json multi-aws-kimi "$@"
