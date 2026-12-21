.PHONY: test demo viewer bundle
test:
	python -m ruff check src tests scripts
	python -m pytest -q
demo:
	neurovision smoke --extended
viewer:
	npm --prefix frontend ci
	npm --prefix frontend test
	npm --prefix frontend run build
	npm --prefix frontend run explorer:build
bundle:
	neurovision bundle
