#!/usr/bin/env bash
# Offline check of the installation: both settings, 10 days, with the built-in echo model. No key, no cost.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
setup_env
episode agent05 --world 39 --horizon 10 --model echo --out results/check-multi
episode agent05solo --world 39 --horizon 10 --model echo --out results/check-single
echo "OK: multi-agent and single-agent both run on this machine"
