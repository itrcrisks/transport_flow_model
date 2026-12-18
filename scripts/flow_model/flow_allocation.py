#!/usr/bin/env python
"""Allocate origin-destination flows to a network.

Driver over the transport_flow_model v0 API: load config, run
``assign``, write results.
"""

import argparse
import logging

import pandas as pd

from transport_flow_model import RunConfig, assign


def whole_numbers_as_int(frame: pd.DataFrame) -> pd.DataFrame:
    """Write float columns whose values are all whole numbers as integers.

    tfm results are always float64; the CSV files keep the integer
    formatting of the original pipeline (``100`` rather than ``100.0``).
    """
    frame = frame.copy()
    for column in frame.columns:
        values = frame[column]
        if (
            pd.api.types.is_float_dtype(values)
            and values.notna().all()
            and (values == values.round()).all()
        ):
            frame[column] = values.astype("int64")
    return frame


def main(config: RunConfig):
    results_folder = config.paths.results / "flow_od_paths"
    results_folder.mkdir(parents=True, exist_ok=True)

    logger.info("assign (method=%s)", config.assignment.method)
    network = config.load_network()
    result = assign(
        network,
        config.load_demand(),
        config.assignment.method,
        include_paths=True,
        **config.assignment.options(network),
    )

    logger.info("Writing results to %s", results_folder)
    whole_numbers_as_int(result.link_flows.to_pandas()).to_csv(
        results_folder / "network_edge_total_flows.csv", index=False
    )
    whole_numbers_as_int(
        result.unassigned.to_pandas()
        .drop(columns="reason")
        .rename(columns={"value": "flow"})
    ).to_csv(results_folder / "unassigned_od_flows.csv", index=False)
    od_flows = whole_numbers_as_int(result.paths.to_pandas())
    od_flows["edge_path"] = od_flows["edge_path"].map(list)
    od_flows.to_csv(results_folder / "od_flows.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(process)d %(filename)s %(message)s", level=logging.INFO
    )
    logger = logging.getLogger(__name__)
    logger.info("Start flow_allocation.py")
    parser = argparse.ArgumentParser(
        prog="flow_allocation",
        description="Allocate origin-destination flows to a network",
    )
    parser.add_argument("config", help="Path to config.json")
    args = parser.parse_args()
    main(RunConfig.from_json(args.config))
    logger.info("Done.")
