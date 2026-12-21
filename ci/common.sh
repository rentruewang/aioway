# Copyright (c) AIoWay Authors - All Rights Reserved

set -euo pipefail

CI_DIR="$(dirname "${BASH_SOURCE[0]}")"

echo_run() {
    echo "\$ $*"
    local status=0
    "$@" || status=$?
    echo
    return "$status"
}

group_actions() {
    echo "::group::$*"
    local status=0
    "$@" 2>&1 || status=$?
    echo "::endgroup::"
    return "$status"
}

run() {
    if [ "${GITHUB_ACTIONS:-}" = true ]; then
        group_actions "$@"
    else
        echo_run "$@"
    fi
}

run_pdm() {
    local cmd="$1"
    shift
    if [ "${GITHUB_ACTIONS:-}" = true ]; then
        run pdm "$cmd" -v "$@"
    else
        run pdm "$cmd" "$@"
    fi
}
