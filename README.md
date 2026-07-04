Rolling mean signal batch job (MLOps-style)

This repo runs a simple batch computation over `data.csv`: it computes a rolling mean of the `close` column and derives a binary `signal` (1 if `close` > rolling mean else 0), then reports aggregated metrics.

## Local run

```bash
pip install -r requirements.txt && python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker run

```bash
docker build -t mlops-task . && docker run --rm mlops-task
```

## NaN / window handling

The rolling mean is computed as:

```python
df['close'].rolling(window=config['window']).mean()
```

For the first `window - 1` rows, the rolling mean is `NaN`. Per this repo’s logic, those rows are excluded from:
- `rows_processed` count
- signal computation used to calculate `signal_rate`

## Example `metrics.json` output

```json
{
  "version": "v1",
  "rows_processed": 100,
  "metric": "signal_rate",
  "value": 0.42,
  "latency_ms": 3,
  "seed": 42,
  "status": "success"
}
```

