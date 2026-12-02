# MyTravelHelper

A small local travel analyzer built with Streamlit and Hugging Face Transformers. The Streamlit entry point is at the project root (`app.py`); analysis logic is in `backend/`.

## Run locally

Python 3.10–3.12 is recommended. From this project directory:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CPU build of PyTorch using the command selected for your operating system and Python version at [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining project requirements:

```powershell
python -m pip install -r requirements.txt
```

Start the interface from the project root:

```powershell
streamlit run app.py
```

The first analysis downloads the model and tokenizer into the normal Hugging Face cache. Later runs reuse that cache. Model files are intentionally excluded from this submission.

## What it does

- Overall English review sentiment using `distilbert/distilbert-base-uncased-finetuned-sst-2-english` on CPU.
- Aspect based sentiment for room, service, food, price and location. Keyword rules find aspect sentences; the same model classifies their sentiment.
- Travel review topic detection, travel request intent classification, and extraction of common entities (place, date, budget, duration and party size).
- Topic, intent and entity features use transparent English keyword/regex rules to keep memory use low. They are baseline heuristics, not dedicated learned NLP models.
- No hosted inference API or paid account is used.

The model card identifies English as its language and reports 67M parameters. It is fine-tuned on SST-2, so travel-domain wording, sarcasm, mixed opinions and non-English input can produce poor results. Confidence is not a guarantee of correctness.

## Project layout

```text
app.py         Streamlit entry point
backend/       model loading and analysis logic
notebooks/     assignment notebook
requirements.txt
```

See `notebooks/MyTravelHelper.ipynb` for the assignment analysis, architecture, environment setup, model download, sample-run cells and feature limitations. Run those cells in order to generate real model output in the notebook. Community Cloud deployment is an optional advanced task and has not been performed for this local project.
