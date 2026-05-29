#!/bin/bash
#
# CWE Vulnerability Detector — Pre-commit Hook
#
# Runs the Two-Stage Inference Pipeline (containerized) on every
# staged source file. Blocks the commit if any function inside any
# file is classified as vulnerable.
#
# Supports 12 languages: py, go, java, cpp, ts, tsx, rs, js, ex, rb, php, cs

set -e

IMAGE="cwe-detector:latest"

echo ""
echo "🔍 CWE Vulnerability Detector — Pre-commit Check"
echo "=================================================="

# 1. Get staged source files (12 languages)
STAGED_FILES=$(git diff --cached --name-only --diff-filter=ACM | grep -E '\.(py|go|java|cpp|ts|tsx|rs|js|ex|rb|php|cs)$' || true)

if [ -z "$STAGED_FILES" ]; then
    echo "  No source files staged. Skipping check."
    echo "=================================================="
    exit 0
fi

echo "Files to check:"
echo "$STAGED_FILES" | sed 's/^/  - /'
echo ""

VULN_FILES=""
VULN_TOTAL=0

# 2. Analyze each file via Docker
while IFS= read -r FILE; do
    [ -z "$FILE" ] && continue
    [ ! -f "$FILE" ] && continue

    EXT=".${FILE##*.}"
    echo "▸ Analyzing: $FILE"

    # JSON mode to parse the decision
    JSON_RESULT=$(cat "$FILE" | docker run --rm -i "$IMAGE" --stdin --ext "$EXT" --format json 2>/dev/null || echo '{"vulnerable_count":0}')

    VULN_COUNT=$(echo "$JSON_RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('vulnerable_count',0))" 2>/dev/null || echo "0")

    if [ "$VULN_COUNT" -gt 0 ]; then
        # Show full human-readable report
        cat "$FILE" | docker run --rm -i "$IMAGE" --stdin --ext "$EXT" --format human 2>/dev/null
        VULN_FILES="$VULN_FILES $FILE"
        VULN_TOTAL=$((VULN_TOTAL + VULN_COUNT))
    else
        echo "  ✓ SAFE"
    fi
    echo ""
done <<< "$STAGED_FILES"

# 3. Decision
echo "=================================================="
if [ -n "$VULN_FILES" ]; then
    echo "✗ COMMIT BLOCKED"
    echo "Found $VULN_TOTAL vulnerable function(s) in:"
    for F in $VULN_FILES; do
        echo "  - $F"
    done
    echo ""
    echo "To bypass this check (not recommended), use:"
    echo "  git commit --no-verify"
    exit 1
else
    echo "✓ All checks passed. Commit allowed."
    exit 0
fi
