import os

# Never let the test-suite append to <data/local>/telemetry/traces.jsonl (tests that exercise the file sink pass their own tmp path).
os.environ.setdefault("TELEMETRY_FILE_SINK", "false")
