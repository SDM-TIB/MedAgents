#!/bin/bash
set -e

# Generate complete answer sets for test questions using the original (complete) KG
DATASET="AgentKG"
BASE_DIR="data/${DATASET}"
FACTS_FILE="${BASE_DIR}/facts_v2.tsv"
TEST_FILE="${BASE_DIR}/question/test_cleaned_final_downsampled.tsv"
OUTPUT_FILE="${BASE_DIR}/question/test_complete_answer.tsv"

echo "Complete Answer Search"
echo "Dataset: ${DATASET}"
echo "Facts file: ${FACTS_FILE}"
echo "Test file: ${TEST_FILE}"

if [ ! -f "${FACTS_FILE}" ]; then
    echo "Error: Facts file not found: ${FACTS_FILE}"
    exit 1
fi

if [ ! -f "${TEST_FILE}" ]; then
    echo "Error: Test file not found: ${TEST_FILE}"
    exit 1
fi

python complete_answer_search.py \
  --facts_file "${FACTS_FILE}" \
  --test_file "${TEST_FILE}" \
  --output_file "${OUTPUT_FILE}"

echo "Complete answer search finished"
echo "Output saved to: ${OUTPUT_FILE}"
