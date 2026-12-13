#!/usr/bin/env bash
# check-paths.sh — ratchet on hardcoded /home/<user> paths in the repo.
#
# Usage:
#   scripts/check-paths.sh            compare current counts to scripts/path-baseline.txt
#                                     (exit 1 on new/increased counts)
#   scripts/check-paths.sh --list     print current counts only
#   scripts/check-paths.sh --update   write the baseline atomically
#
# Works from any cwd (ROOT resolved from script location).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${SCRIPT_DIR}")"
BASELINE="${SCRIPT_DIR}/path-baseline.txt"
PATTERN='/home/'

MODE="check"
case "${1:-}" in
    --list)   MODE="list" ;;
    --update) MODE="update" ;;
    "")       ;;
    -h|--help)
        sed -n '2,11p' "$0"; exit 0 ;;
    *)
        echo "check-paths: unknown flag: $1" >&2; exit 2 ;;
esac

# Count hardcoded /home/ occurrences per tracked file, excluding vendored
# and generated trees. Output lines: "<count>\t<relative-path>" sorted by path.
# git grep -c emits "path:count", so translate the separator to a tab.
current_counts() {
    git -C "${ROOT}" grep -cI "${PATTERN}" -- \
        ':(exclude)third_party/' \
        ':(exclude).venv/' \
        ':(exclude)build/' \
        ':(exclude)build-ci/' \
        ':(exclude)models/' \
        ':(exclude)scripts/check-paths.sh' \
        ':(exclude)scripts/path-baseline.txt' \
        2>/dev/null \
        | sed -e "s|:${ROOT}/|/|" -e 's|:\([0-9]*\)$|\t\1|' \
        | awk -F'\t' '{print $2"\t"$1}' \
        | sort || true
}

counts="$(current_counts)"

case "${MODE}" in
    list)
        if [ -z "${counts}" ]; then
            echo "no ${PATTERN} occurrences"
        else
            printf '%s\n' "${counts}"
        fi
        exit 0
        ;;
    update)
        tmp="$(mktemp "${BASELINE}.XXXXXX")"
        printf '# path-baseline.txt — hardcoded /home/ counts (managed by scripts/check-paths.sh --update)\n' > "${tmp}"
        printf '%s\n' "${counts}" >> "${tmp}"
        mv -f "${tmp}" "${BASELINE}"
        echo "check-paths: baseline updated at ${BASELINE#"${ROOT}/"}"
        exit 0
        ;;
esac

# --- check mode -------------------------------------------------------------------
if [ ! -f "${BASELINE}" ]; then
    echo "check-paths: baseline missing; run --update" >&2
    exit 1
fi

# Strip comment/blank lines from baseline, compare sorted counts.
baseline_counts="$(grep -v '^#' "${BASELINE}" | grep -v '^[[:space:]]*$' | sort || true)"

lookup() { # lookup <path> <counts-block> -> count or empty
    awk -F'\t' -v p="$1" '$2 == p {print $1; exit}' <<< "$2"
}

violations=0
while IFS=$'\t' read -r cur_count cur_path; do
    [ -n "${cur_path}" ] || continue
    base_count="$(lookup "${cur_path}" "${baseline_counts}")"
    if [ -z "${base_count}" ]; then
        echo "check-paths: NEW hardcoded-path hits in ${cur_path}: ${cur_count}" >&2
        violations=$((violations + 1))
    elif [ "${cur_count}" -gt "${base_count}" ]; then
        echo "check-paths: INCREASED hardcoded-path hits in ${cur_path}: ${base_count} -> ${cur_count}" >&2
        violations=$((violations + 1))
    fi
done <<< "${counts}"

# Decreases are fine (ratchet allows improvement); report them.
while IFS=$'\t' read -r base_count base_path; do
    [ -n "${base_path}" ] || continue
    cur_count="$(lookup "${base_path}" "${counts}")"
    if [ -z "${cur_count}" ]; then
        echo "check-paths: improved (removed): ${base_path} (${base_count} -> 0)"
    elif [ "${cur_count}" -lt "${base_count}" ]; then
        echo "check-paths: improved: ${base_path} (${base_count} -> ${cur_count})"
    fi
done <<< "${baseline_counts}"

if [ "${violations}" -gt 0 ]; then
    echo "check-paths: ${violations} file(s) with new/increased hardcoded /home/ paths." >&2
    echo "  Fix them, or run scripts/check-paths.sh --update if intentional." >&2
    exit 1
fi

echo "check-paths: OK (no new/increased hardcoded /home/ paths)"
exit 0
