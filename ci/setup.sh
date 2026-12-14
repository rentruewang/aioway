# Copyright (c) AIoWay Authors - All Rights Reserved

source "$(dirname "$0")/common.sh"

if [ "${GITHUB_ACTIONS:-}" = true ]; then
    run sudo -E bash "$CI_DIR/cleanup-github.sh"
fi

case "$(uname -s)" in
    Linux) run sudo -E bash "$CI_DIR/install-linux.sh" ;;
    Darwin) run bash "$CI_DIR/install-mac.sh" ;;
    *) echo "Unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
