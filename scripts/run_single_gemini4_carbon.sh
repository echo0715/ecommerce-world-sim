#!/usr/bin/env bash
# Single agent, Gemini 4 Carbon on the Gemini API: 3 full episodes (same world and seed) from start to finish, no spending cap.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
full_run agent05solo agent05solo/configs/gemini_4_carbon_solo.json single-gemini4-carbon "$@"
