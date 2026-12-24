import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import code_benchmark_worker as worker
import code_checks_v2 as checks


original_environment = worker.make_environment


def make_environment(case, code):
    env = original_environment(case, code)
    checks.capture(env)
    return env


worker.make_environment = make_environment
worker.inspect_case = checks.inspect_case


if __name__ == '__main__':
    worker.main()
