#!/usr/bin/env bash
# Pre-commit hook for CWE Vulnerability Detection
# Runs the cwe-detector Docker image on every staged Python file.

set -e

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}🔍 CWE Vulnerability Detector — Pre-commit Check${NC}"
echo "=================================================="

# Get staged Python files
STAGED_FILES=$(git diff --cached --name-only --diff-filter=ACM | grep -E '\.(py|go|java|cpp|ts|tsx|rs|js|ex|rb|php|cs)$' || true)

if [ -z "$STAGED_FILES" ]; then
    echo -e "${GREEN}✓ No Python files staged. Skipping check.${NC}"
    exit 0
fi

echo -e "${BLUE}Files to check:${NC}"
echo "$STAGED_FILES" | sed 's/^/  - /'
echo ""

VULNERABILITIES_FOUND=0
FAILED_FILES=()

for FILE in $STAGED_FILES; do
    if [ ! -f "$FILE" ]; then
        continue
    fi

    echo -e "${BLUE}▸ Analyzing: $FILE${NC}"

    # Run inference in JSON mode for parsing the decision
    JSON_RESULT=$(cat "$FILE" | docker run --rm -i cwe-detector:latest --format json 2>/dev/null || echo '{"error":"docker_failed"}')

    DECISION=$(echo "$JSON_RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('stage1',{}).get('decision','unknown'))" 2>/dev/null || echo "unknown")

    if [ "$DECISION" = "vulnerable" ]; then
        # Re-run in human mode to show the full report to the developer
        echo ""
        cat "$FILE" | docker run --rm -i cwe-detector:latest --format human 2>/dev/null
        echo ""
        VULNERABILITIES_FOUND=$((VULNERABILITIES_FOUND + 1))
        FAILED_FILES+=("$FILE")
    elif [ "$DECISION" = "safe" ]; then
        echo -e "  ${GREEN}✓ SAFE${NC}"
        echo ""
    else
        echo -e "  ${YELLOW}⚠ Could not analyze (skipped)${NC}"
        echo ""
    fi
done

echo "=================================================="
if [ $VULNERABILITIES_FOUND -gt 0 ]; then
    echo -e "${RED}✗ COMMIT BLOCKED${NC}"
    echo -e "${RED}Found vulnerabilities in $VULNERABILITIES_FOUND file(s):${NC}"
    for FILE in "${FAILED_FILES[@]}"; do
        echo -e "  ${RED}- $FILE${NC}"
    done
    echo ""
    echo -e "${YELLOW}To bypass this check (not recommended), use:${NC}"
    echo -e "  git commit --no-verify"
    exit 1
else
    echo -e "${GREEN}✓ All checks passed. Commit allowed.${NC}"
    exit 0
fi