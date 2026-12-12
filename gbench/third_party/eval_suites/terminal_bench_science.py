# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Official Terminal-Bench Science (v0.1.0) evaluation suite via Harbor 0.28.0 & Docker sandboxes.

Runs on the pinned Harbor 0.28.0 harness image (`terminal_bench.HARBOR_IMAGE_DEFAULT`),
against the content-hash-pinned Harbor Hub dataset
`terminal-bench-science/terminal-bench-science@sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a`
(70 scientific computing tasks, `harbor-framework/terminal-bench-science` v0.1.0,
Zenodo DOI 10.5281/zenodo.22110254).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_TERMINAL_BENCH_SCIENCE_TEMPERATURE`), Terminus-2
default `json` parser, no `max_tokens` (gbench's relay applies `--max-output-tokens` unless
`GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0`).

All Harbor execution guarantees (no host credentials in the harness container, EndpointRelay
on 127.0.0.1, cloud metadata server gate, dataset caching & task-image pre-pull, deterministic
sharding via `--include-task-name`, trial exception & DNS harness-error attribution, and shard
merging) are shared directly with `terminal_bench`.
"""

from typing import Any, Dict, List, Tuple

from .base import OfficialSampling
from . import terminal_bench as _tb

DOCS_URL = "docs/evals/terminal_bench_science.md"

#: Canonical Terminal-Bench Science v0.1.0 dataset on Harbor Hub (70 tasks).
DEFAULT_DATASET = "terminal-bench-science/terminal-bench-science"
DATASET_REF = "sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a"
DATASET_SPEC = f"{DEFAULT_DATASET}@{DATASET_REF}"
FULL_TASK_COUNT = 70

#: Official Terminal-Bench Science default trials per task (5).
TERMINAL_BENCH_SCIENCE_TRIALS = 5

#: Official Terminus-2 sampling settings for Terminal-Bench Science.
TERMINAL_BENCH_SCIENCE_SAMPLING = OfficialSampling(
    reference=("harbor-framework/terminal-bench-science v0.1.0 (Zenodo DOI "
               "10.5281/zenodo.22110254; Harbor Terminus-2 default temperature: 1, "
               "parser_name='json', no max_tokens, timeout_multiplier=1.0, "
               "no resource overrides)"),
    temperature=1.0,
    send_max_tokens=False,
)


def check_terminal_bench_science_prerequisites() -> Tuple[bool, str]:
    """Docker CLI/daemon, unix socket, and the pinned Harbor 0.28.0 harness image."""
    return _tb.check_terminal_bench_prerequisites()


def _spec() -> _tb.HarborSuiteSpec:
    return _tb.HarborSuiteSpec(
        suite_name="terminal_bench_science",
        docs_url=DOCS_URL,
        dataset_name=DEFAULT_DATASET,
        dataset_ref=DATASET_REF,
        full_task_count=FULL_TASK_COUNT,
        default_trials=TERMINAL_BENCH_SCIENCE_TRIALS,
        sampling=TERMINAL_BENCH_SCIENCE_SAMPLING,
        trials_label=(f"Terminal-Bench Science default ({TERMINAL_BENCH_SCIENCE_TRIALS} "
                      "trials per task)"),
        leaderboard_temp_note="Terminal-Bench Science runs terminus-2 at temperature 1",
        seed_name="terminal_bench_science",
        progress_label="TERMINAL_BENCH_SCIENCE",
    )


def run_terminal_bench_science(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run official Terminal-Bench Science (v0.1.0) evaluation suite via Harbor 0.28.0."""
    return _tb.run_harbor_suite(
        _spec(), model_name, base_url,
        concurrency=concurrency, enable_thinking=enable_thinking, **kwargs)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the shards of one terminal_bench_science run (`gbench --merge`)."""
    return _tb.merge_harbor_shards(
        results,
        suite_name="terminal_bench_science",
        full_task_count=FULL_TASK_COUNT,
        default_trials=TERMINAL_BENCH_SCIENCE_TRIALS,
    )
