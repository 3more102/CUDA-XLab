.PHONY: configure build test run clean benchmark profile

PROFILE_MODE ?= systems
PROFILE_WORKLOAD ?= vector-add
export PROFILE_MODE PROFILE_WORKLOAD

configure:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

build: configure
	cmake --build build -j

test: build
	ctest --test-dir build --output-on-failure

run: build
	./build/cuda_xlab help

benchmark: build
	./scripts/benchmark.sh

profile:
	@case "$$PROFILE_MODE" in systems|compute) ;; \
	  *) printf '%s\n' 'PROFILE_MODE must be systems or compute' >&2; exit 2 ;; esac
	$(MAKE) build
	./scripts/profile.sh "$$PROFILE_MODE" "$$PROFILE_WORKLOAD"

clean:
	cmake -E rm -rf build
