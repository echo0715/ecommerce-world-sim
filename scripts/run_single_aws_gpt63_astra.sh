#!/usr/bin/env bash
# Single agent, GPT-6.3 Astra on Amazon Bedrock: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/bedrock_gpt_6_3_astra_solo.json single-aws-gpt63-astra "$@"
