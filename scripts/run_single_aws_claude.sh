#!/usr/bin/env bash
# Single agent, Claude Opus 5.6 on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/bedrock_claude_opus_5_6_solo.json single-aws-claude "$@"
