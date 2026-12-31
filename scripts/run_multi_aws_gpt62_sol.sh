#!/usr/bin/env bash
# Multi-agent (7 roles), GPT-6.2 Sol on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/bedrock_gpt_6_2_sol.json multi-aws-gpt62-sol "$@"
