#!/bin/bash
# patch_replay.sh: edit the patch series as commits, never in the live tree.
#
# components/sglang is the pinned tag plus every patch applied as uncommitted
# edits, so `git stash`, `checkout` or `reset` there destroys the stack. This
# script keeps a second work tree, the replay, where each patch is one commit
# whose subject is the patch's file name (without `.patch`):
#
#   scripts/patch_replay.sh init      # work tree at SGLANG_TAG, one commit per patch
#   ... change a patch:               git commit --fixup <its commit>, then
#                                     GIT_SEQUENCE_EDITOR=: git rebase -q -i --autosquash $SGLANG_TAG
#   ... add a patch:                  one new commit, subject NNN-short-name
#   scripts/patch_replay.sh export    # rewrite patches/NNN-*.patch from the commits
#   scripts/patch_replay.sh sync      # copy the replay's sources over the live tree
#   scripts/patch_replay.sh verify    # the commits reproduce patches/ byte for byte
#   scripts/patch_replay.sh path      # print the replay directory
#
# `export` then `sync` then `scripts/test_patch_gates.sh` is the round trip.
# The replay lives in ~/.cache/m4-sglang/replay (REPLAY_DIR overrides): /tmp
# and session scratch directories are emptied by the periodic cleaner.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PATCH_DIR="${PATCH_DIR:-$REPO/patches}"
SGLANG_DIR="${SGLANG_DIR:-$REPO/components/sglang}"
SGLANG_TAG="${SGLANG_TAG:-v1.0.1}"
REPLAY_DIR="${REPLAY_DIR:-$HOME/.cache/m4-sglang/replay}"
# The trees the patches touch (and gate (b) of test_patch_gates.sh compares).
TREES=(python/sglang test/registered/unit/hardware_backend/mlx)
G=(git -C "$REPLAY_DIR" -c user.name=patch-replay -c user.email=patch-replay@local -c commit.gpgsign=false)

need_replay() {
    [ -e "$REPLAY_DIR/.git" ] || { echo "no replay at $REPLAY_DIR: run '$0 init' first" >&2; exit 2; }
}

# Each commit since the tag as <sha> <subject>, oldest first.
commits() { "${G[@]}" log --reverse --format='%H %s' "$SGLANG_TAG"..HEAD; }

export_to() {
    local out=$1 sha subject n=0
    mkdir -p "$out"
    while read -r sha subject; do
        case "$subject" in
            [0-9][0-9][0-9]-*) ;;
            *) echo "commit ${sha:0:10} '$subject' is not named NNN-short-name (an unsquashed fixup?)" >&2; return 1 ;;
        esac
        "${G[@]}" diff --no-color --no-ext-diff --abbrev=10 "$sha^" "$sha" > "$out/$subject.patch"
        n=$((n + 1))
    done < <(commits)
    echo "$n"
}

case "${1:-}" in
init)
    [ -d "$SGLANG_DIR/.git" ] || [ -f "$SGLANG_DIR/.git" ] || { echo "SGLANG_DIR $SGLANG_DIR is not a git tree" >&2; exit 2; }
    if [ -e "$REPLAY_DIR" ]; then
        git -C "$SGLANG_DIR" worktree remove --force "$REPLAY_DIR" 2>/dev/null || rm -rf "$REPLAY_DIR"
    fi
    git -C "$SGLANG_DIR" worktree prune
    mkdir -p "$(dirname "$REPLAY_DIR")"
    git -C "$SGLANG_DIR" worktree add -f --detach "$REPLAY_DIR" "$SGLANG_TAG" > /dev/null 2>&1 \
        || { echo "cannot create a work tree at $SGLANG_TAG" >&2; exit 2; }
    n=0
    for p in "$PATCH_DIR"/0[0-9][0-9]-*.patch; do
        "${G[@]}" apply --index "$p" || { echo "does not apply on the replay: $(basename "$p")" >&2; exit 1; }
        "${G[@]}" commit -q -m "$(basename "$p" .patch)"
        n=$((n + 1))
    done
    echo "replay: $n commits on $SGLANG_TAG at $REPLAY_DIR"
    ;;
export)
    need_replay
    tmp=$(mktemp -d)
    n=$(export_to "$tmp") || { rm -rf "$tmp"; exit 1; }
    # Replace the series as a whole: a renamed or dropped patch leaves no stale file.
    rm -f "$PATCH_DIR"/0[0-9][0-9]-*.patch
    cp "$tmp"/*.patch "$PATCH_DIR"/
    rm -rf "$tmp"
    echo "export: $n patches written to $PATCH_DIR"
    ;;
verify)
    need_replay
    tmp=$(mktemp -d)
    n=$(export_to "$tmp") || { rm -rf "$tmp"; exit 1; }
    bad=0
    for p in "$PATCH_DIR"/0[0-9][0-9]-*.patch; do
        cmp -s "$p" "$tmp/$(basename "$p")" || { echo "  differs or missing in the replay: $(basename "$p")"; bad=1; }
    done
    for p in "$tmp"/*.patch; do
        [ -e "$PATCH_DIR/$(basename "$p")" ] || { echo "  only in the replay: $(basename "$p")"; bad=1; }
    done
    rm -rf "$tmp"
    [ "$bad" = 0 ] && echo "verify: $n commits reproduce $PATCH_DIR byte for byte" || { echo "verify: FAIL"; exit 1; }
    ;;
sync)
    need_replay
    [ -z "$("${G[@]}" status --porcelain)" ] || { echo "the replay has uncommitted changes: commit them first" >&2; exit 1; }
    for t in "${TREES[@]}"; do
        rsync -a --delete --exclude __pycache__ --exclude '_version.py' --exclude '*.egg-info' \
            --exclude '*.cpython-*-darwin.so' "$REPLAY_DIR/$t/" "$SGLANG_DIR/$t/"
    done
    echo "sync: ${TREES[*]} copied to $SGLANG_DIR"
    ;;
path)
    echo "$REPLAY_DIR"
    ;;
*)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
