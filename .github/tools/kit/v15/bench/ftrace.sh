#!/bin/bash
# ftrace.sh FROM TO ZONE(other|player|dealer|all) SPIES SEED 1 [options of fuzz_tracker]: what each step finds, in quick games without pixels
SCRIPT=fuzz_tracker.py exec /tmp/work/v15/bench/ptrace.sh "$@"
