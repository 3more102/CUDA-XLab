.PHONY: configure build test run clean benchmark profile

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

profile: build
	./scripts/profile.sh

clean:
	cmake -E rm -rf build
