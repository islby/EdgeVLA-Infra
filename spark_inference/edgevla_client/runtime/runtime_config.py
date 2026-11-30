import argparse
from edgevla_runtime import RuntimeConfig, load_runtime_config


def read_spark_config() -> RuntimeConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    cfg.prepare_run("spark")
    return cfg