#!/usr/bin/env bash
# Build the site into _build/ (en at /, ja at /ja/). Publishes nothing.
#
# Local, before every push (PRIVATE_CHECKS_DIR is outside the repository):
#   MKDOCS=/path/to/venv/bin/mkdocs PRIVATE_CHECKS_DIR=/path/to/private ./build.sh
#   1. builds a preview that includes draft posts into _build_drafts/ and checks it,
#   2. builds the real site (no drafts) into _build/ and checks it,
#   3. writes .prepublish_ok: a hash of the sources that passed. Commit it with the sources.
# Release build (the day of publishing): add SITE_RELEASE=1 (stricter checks).
# CI: SKIP_PRIVATE_CHECKS=1 ./build.sh --verify-stamp   (deny-list from a secret + stamp check)
set -euo pipefail
cd "$(dirname "$0")"
MKDOCS="${MKDOCS:-mkdocs}"
PY="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1

source_hash() {
  find en ja hooks overrides mkdocs.base.yml mkdocs.en.yml mkdocs.ja.yml requirements.txt -type f \
    ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}

if [[ "${1:-}" == "--verify-stamp" ]]; then
  test -f .prepublish_ok || { echo "no .prepublish_ok: run the local checks before pushing"; exit 1; }
  want=$(cut -d' ' -f1 .prepublish_ok)
  have=$(source_hash)
  [[ "$want" == "$have" ]] || { echo "sources changed after the local pre-publish check (stamp $want, now $have)"; exit 1; }
  echo "stamp ok"
fi

build() {  # build <out_dir>
  rm -rf "$1"
  "$MKDOCS" build --strict -f mkdocs.en.yml -d "$1"
  "$MKDOCS" build --strict -f mkdocs.ja.yml -d "$1/ja"
}

if [[ -z "${SKIP_PRIVATE_CHECKS:-}" ]]; then
  : "${PRIVATE_CHECKS_DIR:?set PRIVATE_CHECKS_DIR (or SKIP_PRIVATE_CHECKS=1 in CI)}"
  export SITE_DENYLIST_FILE="${SITE_DENYLIST_FILE:-$PRIVATE_CHECKS_DIR/denylist.txt}"
  CHECK=("$PY" -I "$PRIVATE_CHECKS_DIR/prepublish_check.py" --src en ja --private "$PRIVATE_CHECKS_DIR")
  [[ -n "${DOCS_BUILD:-}" ]] && CHECK+=(--docs-build "$DOCS_BUILD")
  # the drafts preview is never published: build and check it without release strictness
  ( unset SITE_RELEASE; SITE_INCLUDE_DRAFTS=true build _build_drafts )
  echo "drafts preview: $(find _build_drafts -name '*.html' | wc -l) html files"
  env -u SITE_RELEASE "${CHECK[@]}" --site _build_drafts
fi
build _build
echo "built: $(find _build -name '*.html' | wc -l) html files"
if [[ -z "${SKIP_PRIVATE_CHECKS:-}" ]]; then
  "${CHECK[@]}" --site _build
  echo "$(source_hash)  checked $(date -u +%Y-%m-%dT%H:%MZ)${SITE_RELEASE:+ release}" > .prepublish_ok
  echo "wrote .prepublish_ok"
fi
