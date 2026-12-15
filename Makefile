.PHONY: build web check-fast check check-kernels check-all require-small require-large
# The service and kernel suites share the same build and unified memory.
.NOTPARALLEL:

build:
	src/gabbro/build "$(MLX_SDK)"

web:
	src/gabbro/build-web

check-fast:
	@for script in gabbro src/gabbro/build src/gabbro/build-* src/gabbro/serve src/gabbro/check-kernels src/gabbro/check-model; do sh -n "$$script" || exit 1; done
	@for script in src/gabbro/*.cjs src/gabbro/web/*.cjs src/gabbro/web/native.js web/static/js/dashboard.js; do node --check "$$script" || exit 1; done
	src/gabbro/build-web --check

require-small:
	@src/gabbro/check-model .dev/cpp/models/Qwen3-0.6B-4bit

require-large:
	@src/gabbro/check-model "$(MODEL)"

check: require-small build
	node --check web/static/js/dashboard.js
	node src/gabbro/check-cli.cjs
	node src/gabbro/check-admin.cjs

check-kernels: require-large build
	src/gabbro/check-kernels --model "$(MODEL)"

check-all: require-small require-large check-fast check check-kernels
