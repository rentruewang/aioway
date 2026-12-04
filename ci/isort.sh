# Copyright (c) AIoWay Authors - All Rights Reserved

source "$(dirname "$0")/common.sh"

run pdm run pre-commit run isort --all-files --show-diff-on-failure
