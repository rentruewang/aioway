# Copyright (c) AIoWay Authors - All Rights Reserved

set -euxo pipefail

pdm run pytest "$@"
