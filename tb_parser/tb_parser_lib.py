# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library for extracting statistics from TensorFlow event files.

This library parses raw scalar data from TensorFlow event files (tfevents) and
computes summary statistics (e.g., Mean, P99) as defined in the provided
MetricSpecs. It outputs a list of ComputedStat protos.
"""

from collections.abc import Mapping, Sequence
import logging
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util
from bap_proto import benchmark_result_pb2
from bap_proto.common import metric_pb2
from utils import metric_parser

logger = logging.getLogger(__name__)

MetricSpecs = Sequence[metric_pb2.MetricSpec]

# A map from the Stat enum string name to the corresponding numpy function.
STAT_FN_MAP = {
  "MEAN": np.mean,
  "MEDIAN": np.median,
  "P90": lambda v: np.percentile(v, 90),
  "P95": lambda v: np.percentile(v, 95),
  "P99": lambda v: np.percentile(v, 99),
  "STDDEV": np.std,
  "LAST_VALUE": lambda v: v[-1],
}


def _ordered_metric_specs(metric_specs: MetricSpecs) -> list[metric_pb2.MetricSpec]:
  """Orders exact `name` specs ahead of `pattern` specs, preserving relative order."""
  exact_specs = []
  other_specs = []
  for spec in metric_specs:
    if spec.WhichOneof("identifier") == "name":
      exact_specs.append(spec)
    else:
      other_specs.append(spec)
  return exact_specs + other_specs


class TensorBoardParser:
  """Parses TB logs based on metric specifications and creates a benchmark result artifact.

  Supported Summary Formats:
    1. V1 (Legacy/Scalar): Used by `tensorboardX`, and TF 1.x.
       Data is stored in the `simple_value` float field.
    2. V2 (TensorFlow 2.x): Used by native TensorFlow 2.x.
       Data is stored in the `tensor` field (serialized TensorProto).

  Note: This parser ONLY supports scalar metrics (single floating-point numbers).
  It ignores histograms, images, audio, and other complex data types.
  """

  def __init__(self, metric_specs: MetricSpecs):
    """Initializes the parser with the metric specifications.

    Args:
      metric_specs: A list of `MetricSpec` Protobuf messages.
    """
    self.metric_specs = metric_specs

  def _read_tensorboard_metrics(
    self, tblog_dir: str, allow_missing_logs: bool = False
  ) -> Mapping[str, Sequence[float]]:
    """Reads scalar data for tracked metrics from both V1 and V2 buckets.

    We explicitly check both 'scalars' and 'tensors' buckets because:
    - `tensorboardX` (and TF 1.x) writes to the `simple_value` field -> 'scalars' bucket.
    - TF 2.x writes to the `tensor` field -> 'tensors' bucket.
    """
    raw_data = {}

    try:
      # Load both 'tensors' (TF V2) and 'scalars' (TBX/TF V1)
      accumulator = EventAccumulator(
        tblog_dir, size_guidance={"tensors": 0, "scalars": 0}
      )
      accumulator.Reload()
    except Exception as e:
      if allow_missing_logs:
        logger.warning(
          "Failed to load logs from '%s' for failed run. Error: %s",
          tblog_dir,
          e,
        )
        return {}
      logger.error(
        "EventAccumulator failed to load logs from '%s'. "
        "Are event files present and valid? Error: %s",
        tblog_dir,
        e,
      )
      sys.exit(1)

    # Get available tags from both sources
    tags = accumulator.Tags()
    available_scalars = set(tags.get("scalars", []))
    available_tensors = set(tags.get("tensors", []))
    all_available_tags = available_scalars | available_tensors

    # Resolve concrete tags to extract based on oneof identifier (name or pattern)
    tags_to_extract = {
      tag
      for tag in all_available_tags
      if any(metric_parser.matches_metric_spec(spec, tag) for spec in self.metric_specs)
    }

    for tag in sorted(tags_to_extract):
      try:
        # V1 / Legacy / tensorboardX
        # Stored in `simple_value` field, accessed via .Scalars()
        if tag in available_scalars:
          events = accumulator.Scalars(tag)
          raw_data[tag] = [e.value for e in events]
        # V2 / TensorFlow 2.x
        # Stored in `tensor` field, accessed via .Tensors()
        elif tag in available_tensors:
          events = accumulator.Tensors(tag)
          raw_data[tag] = [
            tensor_util.make_ndarray(e.tensor_proto).item() for e in events
          ]
      except Exception as e:
        logger.warning("Failed to parse metric '%s'. Error: %s", tag, e)

    return raw_data

  def parse_and_compute(
    self, tblog_dir: str, allow_missing_logs: bool = False
  ) -> Sequence[benchmark_result_pb2.ComputedStat]:
    """Reads event logs, computes stats, and returns a list of ComputedStat messages."""
    raw_data = self._read_tensorboard_metrics(
      tblog_dir, allow_missing_logs=allow_missing_logs
    )
    computed_stats = []
    all_resolved_tags = set(raw_data.keys())
    seen_stats: set[tuple[str, int]] = set()

    for metric in _ordered_metric_specs(self.metric_specs):
      matched_tags = sorted(
        t for t in all_resolved_tags if metric_parser.matches_metric_spec(metric, t)
      )

      metric_id = metric_parser.get_metric_identifier(metric)
      if not matched_tags:
        logger.warning("Metric '%s' not found in logs. Skipping.", metric_id)
        continue

      for tag_name in matched_tags:
        data_vector = raw_data[tag_name]
        if len(data_vector) == 0:
          logger.warning("Metric '%s' has no data points. Skipping.", tag_name)
          continue

        values = np.array(data_vector)
        for stat_spec in metric.stats:
          stat_enum = stat_spec.stat
          stat_name = metric_pb2.Stat.Name(stat_enum)

          if stat_name not in STAT_FN_MAP:
            logger.warning("Unknown statistic %s. Skipping.", stat_name)
            continue

          stat_key = (tag_name, stat_enum)
          if stat_key in seen_stats:
            logger.warning(
              "Duplicate statistic (%s, %s) matched by metric spec '%s'. Skipping.",
              tag_name,
              stat_name,
              metric_id,
            )
            continue

          seen_stats.add(stat_key)
          computed_value = round(float(STAT_FN_MAP[stat_name](values)), 4)
          computed_stats.append(
            benchmark_result_pb2.ComputedStat(
              metric_name=tag_name,
              stat=stat_enum,
              value={"value": computed_value},
              unit=metric.unit,
            )
          )

    return computed_stats
