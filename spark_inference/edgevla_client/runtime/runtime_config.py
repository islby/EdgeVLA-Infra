import argparse

from edgevla_runtime import RuntimeConfig, load_runtime_config


def read_spark_config() -> RuntimeConfig:
    parser = argparse.ArgumentParser(description="Start the Spark policy server")
    parser.add_argument("--config", required=True, help="Path to the shared runtime.yaml")
    cfg = load_runtime_config(parser.parse_args().config)
    cfg.prepare_run("spark")
    return cfg
