.PHONY: install data pipeline ask api ui test clean

install:
	pip install -r requirements.txt

data:
	python -m bankagent.cli generate --customers 2000 --months 12

pipeline:
	python -m bankagent.cli pipeline

ask:
	python -m bankagent.cli ask "$(Q)"

api:
	uvicorn bankagent.api:app --reload --port 8000

ui:
	streamlit run src/bankagent/app.py

test:
	pytest -q

clean:
	rm -rf data/processed/*.csv data/outputs/*.csv data/outputs/*.json data/outputs/plots/*.png
