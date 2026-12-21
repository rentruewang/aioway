# Copyright (c) AIoWay Authors - All Rights Reserved

source "$(dirname "$0")/common.sh"

run_pdm run pre-commit run pyrefly-check --all-files
