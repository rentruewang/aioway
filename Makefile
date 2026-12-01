# Copyright (c) AIoWay Authors - All Rights Reserved


OS := $(shell uname -s)
PYTEST_FLAGS := 
PYTHON_VERSION :=
CHECK :=
export CHECK_FLAG := $(if $(CHECK),--check,)
SUDO := sudo -E
export PYREFLY_ARGS :=

# Running in GitHub Actions
ifeq ($(GITHUB_ACTIONS),true)
    SH := bash ci/group-actions.sh
	CLEANUP := $(SUDO) $(SH) bash ci/cleanup-github.sh
# Running locally
else
    SH := bash ci/echo-run.sh
	CLEANUP :=
endif


ci: isort black pyrefly pytest

setup: cleanup deps

cleanup:
	$(CLEANUP)

deps:
	@echo "Installing dependencies for $(OS)"

ifeq ($(OS),Linux)
	$(SUDO) $(SH) bash ci/install-linux.sh
else ifeq ($(OS),Darwin)
	@$(SH) bash ci/install-mac.sh
else
	@echo "Unsupported OS: $(OS)"
	@exit 1
endif

publish:
	@$(SH) pdm publish

build:
	@$(SH) pdm build

install:
	@$(SH) pdm install "-G:all"

sync:
	@$(SH) pdm sync "-G:all"

pytest:
	@$(SH) pdm run pytest $(PYTEST_FLAGS)

format:
	@$(SH) pdm run pre-commit run --all-files

black:
	@$(SH) pdm run pre-commit run black --all-files

isort:
	@$(SH) pdm run pre-commit run isort --all-files

pyrefly:
	@$(SH) pdm run pre-commit run pyrefly --all-files

website:
	@$(SH) pdm run zensical build --clean
