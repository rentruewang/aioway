# Copyright (c) AIoWay Authors - All Rights Reserved

set -euxo pipefail

pdm run pre-commit run pyrefly --all-files
