web-build:
	@pnpm --dir apps/web install --config.strict-dep-builds=false
	@pnpm --dir apps/web build

build: web-build
	@cargo build --workspace

release-build: web-build
	@cargo build --release --workspace

install: web-build
	@cargo install --path apps/cli --locked --force

check: web-build
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint: web-build
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test: web-build
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

package-check: web-build
	@cargo publish --dry-run -p unlimited-svg-core
	@cargo package --no-verify --allow-dirty -p unlimited-svg-metal-runtime
	@cargo package --no-verify --allow-dirty -p unlimited-svg
	@cargo package --no-verify --allow-dirty -p unlimited-svg-server
	@cargo package --no-verify --allow-dirty -p unlimited-svg-cli

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS\.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: web-build build release-build install check fmt lint test audit package-check ci doc-backend check-agent-sync release update-submodule
