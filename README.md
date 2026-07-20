# Flask ML App

A minimal Flask structure for a machine learning web application.

## Project layout

- `app/` - Flask application package
- `app/templates/` - HTML templates
- `app/static/` - CSS and assets
- `models/` - persisted ML model files
- `run.py` - development entrypoint
- `requirements.txt` - Python dependencies

## Run locally

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate the environment and install dependencies:

```bash
venv\Scripts\activate
pip install -r requirements.txt
```

3. Start the app:

```bash
python run.py
```

4. Open `http://localhost:5000`

## Train a BERT classifier

1. Place your CSV dataset at `data/train.csv`.
2. The CSV must contain `text` and `label` columns.
3. Train with:

```bash
python train.py --data-file data/train.csv
```

4. The model and tokenizer will be saved to `models/bert-binary`.

## Notes

- `app/ml_model.py` includes a fallback dummy classifier when no `models/model.joblib` exists.
- Replace the dummy model with a trained model artifact for production use.
