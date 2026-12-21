.DEFAULT_GOAL := help

CARGO ?= cargo
ANDROID_BUILD := ./apps/android/scripts/build-android.sh

.PHONY: help fmt fmt-check lint fix test test-layout test-msrv docs package check quality
.PHONY: examples pnp synthetic ar multi-object depth-align articulated markerless linux native-apps android coverage mutate bench
.PHONY: clean update audit deny

help: ## Show available tasks
	@awk 'BEGIN {FS = ":.*## "; printf "cad-pose tasks:\n"} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

fmt: ## Format crate and app Rust sources
	$(CARGO) fmt --all
	$(CARGO) fmt --manifest-path apps/native-demo-core/Cargo.toml --all
	$(CARGO) fmt --manifest-path apps/linux/Cargo.toml --all
	$(CARGO) fmt --manifest-path apps/android-rust/Cargo.toml --all

fmt-check: ## Check all Rust formatting
	$(CARGO) fmt --all --check
	$(CARGO) fmt --manifest-path apps/native-demo-core/Cargo.toml --all --check
	$(CARGO) fmt --manifest-path apps/linux/Cargo.toml --all --check
	$(CARGO) fmt --manifest-path apps/android-rust/Cargo.toml --all --check

lint: ## Run Clippy with warnings denied
	$(CARGO) clippy --all-targets --all-features -- -D warnings
	$(CARGO) clippy --manifest-path apps/native-demo-core/Cargo.toml --all-targets -- -D warnings
	$(CARGO) clippy --manifest-path apps/linux/Cargo.toml --all-targets -- -D warnings
	$(CARGO) clippy --manifest-path apps/android-rust/Cargo.toml --all-targets -- -D warnings

fix: ## Apply Clippy fixes to the crate (review resulting diff)
	$(CARGO) clippy --fix --all-targets --all-features --allow-dirty --allow-staged -- -D warnings

test: ## Run all crate targets and feature configurations
	$(CARGO) test --all-targets --all-features
	$(CARGO) test --all-targets --no-default-features

test-msrv: ## Test the library on its declared Rust 1.89 MSRV, the demos on their pinned 1.100.1
	$(CARGO) +1.89 test --all-targets --all-features
	$(CARGO) +1.100.1 test --manifest-path apps/native-demo-core/Cargo.toml --all-targets
	$(CARGO) +1.100.1 test --manifest-path apps/linux/Cargo.toml --all-targets
	$(CARGO) +1.100.1 test --manifest-path apps/android-rust/Cargo.toml --all-targets

test-layout: ## Enforce one test file per source module and source-size/stub policy
	@for source in src/*.rs; do \
		module=$$(basename "$$source" .rs); \
		test -f "tests/$$module.rs" || { echo "missing tests/$$module.rs" >&2; exit 1; }; \
	done
	@for source in $$(find src tests examples apps benches -type f -name '*.rs' ! -path '*/target/*'); do \
		lines=$$(awk 'index($$0, "#[cfg(test)]") == 1 {exit} {count++} END {print count+0}' "$$source"); \
		if [ "$$lines" -gt 1000 ]; then echo "production boss file ($$lines lines): $$source" >&2; exit 1; fi; \
	done
	@if grep -R -n -E 'TODO|FIXME|todo!|unimplemented!' src tests examples apps benches --include='*.rs' --include='*.kt' --exclude-dir=target --exclude-dir=build --exclude-dir=.gradle; then \
		echo "placeholder or unfinished implementation found" >&2; exit 1; \
	fi

docs: ## Build rustdoc with warnings denied
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --no-deps --all-features

package: ## Verify the crates.io package
	$(CARGO) package --allow-dirty

check: fmt-check lint test test-layout docs package native-apps ## Run all fast release checks

quality: check coverage mutate ## Run release, coverage, and mutation gates

examples: pnp synthetic ar multi-object depth-align articulated markerless ## Build and run every example

pnp: ## Run PnP and quad example
	$(CARGO) run --release --example pnp_and_quad

synthetic: ## Run synthetic Edge-ICP example
	$(CARGO) run --release --example synthetic_track

ar: ## Run AR-session example
	$(CARGO) run --release --example ar_session_demo

multi-object: ## Run external-detector multi-object adapter example
	$(CARGO) run --release --example multi_object_adapter

depth-align: ## Run depth point-cloud to CAD alignment example
	$(CARGO) run --release --example cad_depth_alignment

articulated: ## Run articulated (hinged) model tracking example
	$(CARGO) run --release --example articulated_arm

markerless: ## Run markerless (detector keypoint) pose example
	$(CARGO) run --release --example markerless_pose

native-apps: ## Test the shared, Linux, and Android Rust layers
	$(CARGO) test --manifest-path apps/native-demo-core/Cargo.toml --all-targets
	$(CARGO) test --manifest-path apps/linux/Cargo.toml --all-targets
	$(CARGO) test --manifest-path apps/android-rust/Cargo.toml --all-targets

linux: ## Launch the Linux camera demo
	$(CARGO) run --release --manifest-path apps/linux/Cargo.toml

android: ## Build all Android JNI ABIs and the debug APK
	$(ANDROID_BUILD)

coverage: ## Generate LCOV coverage in target/llvm-cov/lcov.info
	@mkdir -p target/llvm-cov
	$(CARGO) llvm-cov --all-targets --all-features --fail-under-lines 96 --lcov --output-path target/llvm-cov/lcov.info

# Like CI, only MISSED mutants fail: exit code 3 (timeouts only) passes, and missed.txt decides
# because 27.1.0 also exits 3 when missed mutants and timeouts occur together. MUTATE_ARGS adds
# flags, e.g. the CI selection: git diff origin/main...HEAD -- src > pr.diff, then
# make mutate MUTATE_ARGS="--in-diff pr.diff --shard 0/6 --sharding round-robin" (shards 0 to 5).
MUTATE_JOBS ?= 4
MUTATE_ARGS ?=
mutate: ## Run mutation tests (requires cargo-mutants); fails only on missed mutants
	rc=0; $(CARGO) mutants --all-features --jobs $(MUTATE_JOBS) --timeout-multiplier 3 --minimum-test-timeout 120 $(MUTATE_ARGS) || rc=$$?; \
	if [ -s mutants.out/missed.txt ]; then cat mutants.out/missed.txt; exit 1; fi; \
	case "$$rc" in 0|3) ;; *) exit "$$rc" ;; esac

bench: ## Run Criterion PnP, distance-field, session, and ICP benchmarks
	$(CARGO) bench --bench core

audit: ## Audit dependencies for vulnerabilities (requires cargo-audit)
	$(CARGO) audit --db "$${TMPDIR:-/tmp}/cad-pose-advisory-db"
	$(CARGO) audit --db "$${TMPDIR:-/tmp}/cad-pose-advisory-db" --file apps/native-demo-core/Cargo.lock
	$(CARGO) audit --db "$${TMPDIR:-/tmp}/cad-pose-advisory-db" --file apps/linux/Cargo.lock
	$(CARGO) audit --db "$${TMPDIR:-/tmp}/cad-pose-advisory-db" --file apps/android-rust/Cargo.lock

deny: ## Check dependency and license policy (requires cargo-deny)
	$(CARGO) deny check

update: ## Update every standalone Cargo lockfile
	$(CARGO) update
	$(CARGO) update --manifest-path apps/native-demo-core/Cargo.toml
	$(CARGO) update --manifest-path apps/linux/Cargo.toml
	$(CARGO) update --manifest-path apps/android-rust/Cargo.toml

clean: ## Remove Rust and Gradle build products
	$(CARGO) clean
	$(CARGO) clean --manifest-path apps/native-demo-core/Cargo.toml
	$(CARGO) clean --manifest-path apps/linux/Cargo.toml
	$(CARGO) clean --manifest-path apps/android-rust/Cargo.toml
	(cd apps/android && ./gradlew clean)
