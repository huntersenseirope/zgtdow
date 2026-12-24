# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
.PHONY: data test report

data:
	uv run python scripts/download.py

test:
	uv run pytest

report:
	uv run python scripts/run_all.py
	uv run python scripts/build_report.py
