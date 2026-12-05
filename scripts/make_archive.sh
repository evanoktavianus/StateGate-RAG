#!/bin/bash
# The archive of a commit for a measurement run: the whole tree of the commit (but eval/data) and a COMMIT file that names the commit and lists
# the git blob hash of every file, so that the run can verify the tree it unpacked (evalkit.commit_record).
#   usage: scripts/make_archive.sh <commit> <out.tgz>          (run in the repository, on a clean object store; needs no Python)
# Prints the commit, the tarball's sha256 (check it on the machine before unpacking) and the number of files. Unpack into an empty directory (not a git checkout).
set -euo pipefail
COMMIT=$(git rev-parse --verify "${1:?commit}^{commit}")
OUT=${2:?out.tgz}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
git archive "$COMMIT" -- . ':(exclude)eval/data' | tar x -C "$T"
{
  echo "$COMMIT"
  git ls-tree -r "$COMMIT" | grep -E '^100(644|755) blob ' | sed -E 's/^[0-9]+ blob ([0-9a-f]+)\t(.*)$/\1  \2/' | grep -v -E '^[0-9a-f]+  (eval/data/)' | LC_ALL=C sort -t ' ' -k3
} > "$T/COMMIT"
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf "$OUT" -C "$T" .
if tar tzf "$OUT" | grep -q '/\._'; then echo "make_archive: the archive holds ._ files" >&2; exit 1; fi
echo "commit $COMMIT"
echo "sha256 $(shasum -a 256 "$OUT" | cut -d' ' -f1)"
echo "files $(wc -l < "$T/COMMIT" | tr -d ' ')"
