# Copyright (c) AIoWay Authors - All Rights Reserved

set -euxo pipefail

pdm run pre-commit run --all-files --show-diff-on-failure "$@"
