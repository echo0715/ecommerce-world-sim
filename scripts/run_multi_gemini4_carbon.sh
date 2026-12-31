#!/usr/bin/env bash
# Multi-agent (7 roles), Gemini 4 Carbon on the Gemini API: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05 agent05/configs/gemini_4_carbon.json multi-gemini4-carbon "$@"
