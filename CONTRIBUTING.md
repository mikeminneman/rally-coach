# Contributing

Rally Coach is currently a portfolio/experimental project, not a production product. Contributions should keep the evidence-first design intact:

- Process video locally before calling any model.
- Avoid uploading full videos by default.
- Keep OpenAI API usage isolated in `rally_coach/analysis/openai_client.py`.
- Distinguish visible evidence from driving inference.
- Preserve Windows compatibility and use `pathlib.Path` for paths.

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
pytest
```

Generated videos, reports, telemetry CSVs, caches, and `.env` files should not be committed.
