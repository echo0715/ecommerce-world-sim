#!/usr/bin/env bash
# Single agent, GLM 5.4 on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/bedrock_glm_5_4_solo.json single-aws-glm54 "$@"
