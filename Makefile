.PHONY: build web check check-kernels
build:
	src/gabbro/build "$(MLX_SDK)"

web:
	src/gabbro/build-web

check: build
	node --check web/static/js/dashboard.js
	node src/gabbro/check-cli.cjs
	node src/gabbro/check-admin.cjs

check-kernels: build
	src/gabbro/check-kernels --model "$(MODEL)"
