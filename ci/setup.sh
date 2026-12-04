# Copyright (c) AIoWay Authors - All Rights Reserved

set -euxo pipefail

CI_DIR="$(dirname "$0")"

if [ "${GITHUB_ACTIONS:-}" = true ]; then
    sudo -E bash "$CI_DIR/cleanup-github.sh"
fi

case "$(uname -s)" in
    Linux) sudo -E bash "$CI_DIR/install-linux.sh" ;;
    Darwin) bash "$CI_DIR/install-mac.sh" ;;
    *) echo "Unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
