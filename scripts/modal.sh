#!/bin/bash
# Run the Modal client with this repo's credentials. Only the two Modal variables are passed on.
cd "$(dirname "$0")/.." || exit 1
set -a; . ./.env; set +a
unset HF_TOKEN
exec .venv/bin/modal "$@"
