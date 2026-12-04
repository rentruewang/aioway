# Copyright (c) AIoWay Authors - All Rights Reserved

set -euxo pipefail

pdm run pre-commit run isort --all-files --show-diff-on-failure
