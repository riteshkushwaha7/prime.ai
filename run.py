import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _setup_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def _write_metrics(path: Path, payload: dict) -> None:
    # Ensure deterministic formatting for exact-match checks where possible
    path.write_text(json.dumps(payload), encoding="utf-8")


def _validate_config(cfg: dict, logger: logging.Logger) -> dict:
    if not isinstance(cfg, dict):
        raise TypeError("config.yaml must contain a YAML mapping/object")

    required = ["seed", "window", "version"]
    for k in required:
        if k not in cfg:
            raise KeyError(f"Missing required config key: {k}")

    seed = cfg["seed"]
    window = cfg["window"]
    version = cfg["version"]

    if not isinstance(seed, int):
        raise TypeError("seed must be an int")
    if not isinstance(window, int):
        raise TypeError("window must be an int")
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    if window <= 0:
        raise ValueError("window must be > 0")

    logger.info("Config loaded + validated values: seed=%s window=%s version=%s", seed, window, version)

    return {"seed": seed, "window": window, "version": version}


def main() -> int:
    parser = argparse.ArgumentParser(description="MLOps batch job: rolling mean signal_rate")
    parser.add_argument("--input", required=True, help="Path to input CSV (e.g., data.csv)")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    input_path = Path(args.input)
    config_path = Path(args.config)
    output_path = Path(args.output)

    logger = _setup_logger(args.log_file)

    start_ts = time.time()
    logger.info("Job start timestamp: %s", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_ts)))

    payload_success = None

    # Always write metrics.json (or the provided output file)
    try:
        # ---- Config ----
        with config_path.open("r", encoding="utf-8") as f:
            cfg_raw = yaml.safe_load(f)

        cfg = _validate_config(cfg_raw, logger)

        seed = cfg["seed"]
        window = cfg["window"]
        version = cfg["version"]

        np.random.seed(seed)

        # ---- Data ----
        if not input_path.exists():
            raise FileNotFoundError(f"Input file does not exist: {input_path}")
        if input_path.stat().st_size == 0:
            raise ValueError(f"Input file is empty: {input_path}")

        try:
            # The provided CSV may have quoted fields with CRLF issues; use python engine to be robust.
            df = pd.read_csv(input_path, engine="python")
        except Exception as e:
            raise ValueError(f"Failed to read CSV: {e}") from e

        if df is None or df.empty:
            raise ValueError("Input CSV contains no rows")

        # If pandas parsed the entire header into a single column name,
        # the file actually likely has all rows as a single quoted string.
        # In that case, re-parse by stripping quotes and splitting by commas.
        if "close" not in df.columns and len(df.columns) == 1:
            col0 = str(df.columns[0])
            # Case A: header line got treated as the only column name
            if "," in col0:
                header_cols = [c.strip() for c in col0.split(",")]
                if "close" in header_cols and "timestamp" in header_cols:
                    # Extract raw lines and rebuild the dataframe.
                    raw_text = input_path.read_text(encoding="utf-8", errors="replace")
                    # Remove leading/trailing quotes and whitespace per line
                    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                    # Drop trailing BOM if present
                    if lines and lines[0].startswith("\ufeff"):
                        lines[0] = lines[0].replace("\ufeff", "", 1)
                    # Remove surrounding quotes if present
                    def _strip_quotes(s: str) -> str:
                        s = s.strip()
                        if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
                            return s[1:-1]
                        return s

                    header = _strip_quotes(lines[0]).split(",")
                    header = [h.strip() for h in header]
                    records = []
                    for ln in lines[1:]:
                        fields = _strip_quotes(ln).split(",")
                        if len(fields) == len(header):
                            records.append(fields)
                    df = pd.DataFrame(records, columns=header)
            # Case B: columns already look like a single data row stored as the column
            if "close" not in df.columns and "timestamp" in col0 and col0 == "timestamp,open,high,low,close,volume_btc,volume_usd":
                pass

        # Last attempt: try explicit comma separator.
        if "close" not in df.columns:
            try:
                df = pd.read_csv(input_path, sep=",", engine="python")
            except Exception:
                pass

        if "close" not in df.columns:
            raise KeyError("CSV must contain 'close' column")

        logger.info("Rows loaded count: %d", len(df))


        # ---- Compute signal ----

        # Ensure numeric conversion for close (CSV reconstruction may leave strings)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")

        logger.info("Starting rolling mean + signal computation")
        t0 = time.perf_counter()

        rolling_mean = df["close"].rolling(window=window).mean()

        valid_mask = rolling_mean.notna()

        logger.info("Rolling mean computed, signal generated (valid rows: %d)", int(valid_mask.sum()))

        signal = (df.loc[valid_mask, "close"] > rolling_mean.loc[valid_mask]).astype(int)
        rows_processed = int(valid_mask.sum())
        signal_rate = round(float(signal.mean()) if rows_processed > 0 else 0.0, 4)

        t1 = time.perf_counter()
        latency_ms = int((t1 - t0) * 1000)

        payload_success = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        logger.info("Metrics summary: %s", json.dumps(payload_success))

        _write_metrics(output_path, payload_success)
        print(json.dumps(payload_success))

        end_status = "success"
        return 0

    except Exception as e:
        # error payload must have exact shape (per spec)
        err_msg = str(e)
        payload_error = {"version": "v1", "status": "error", "error_message": err_msg}

        # Log full traceback
        logger.exception("Job failed with exception")

        _write_metrics(output_path, payload_error)
        print(json.dumps(payload_error))

        return 1

    finally:
        end_ts = time.time()
        status = "success" if payload_success is not None else "error"
        logger.info("Job end + status: %s at %s", status, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_ts)))


if __name__ == "__main__":
    raise SystemExit(main())

