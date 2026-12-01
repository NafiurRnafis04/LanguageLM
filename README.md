# LanguageLM

**An AI-based bidirectional converter between Standard Bengali and regional dialects**

Course: CSE-322 — Artificial Intelligence and Expert System Lab  
Department: Computer Science and Engineering, Bangladesh University of Business and Technology (BUBT)

## Team
- Nafiur Rahman
- Abu Said
- Mehedi Hasan

## Supported dialects
- Sylheti
- Chittagonian
- Noakhali
- Barishali


## Project contents

```text
LanguageLM/
├── data/
│   └── languagelm_dataset.csv
├── notebooks/
│   └── LanguageLM.ipynb
├── languagelm_dataset.csv
├── requirements.txt
├── .gitignore
└── README.md
```

The notebook currently contains the complete workflow in one place: dataset loading and cleaning, train/test split, bidirectional training-example generation, BanglaT5 fine-tuning, lexicon/exact-match/Transformer translation logic, BLEU and chrF evaluation, native-speaker review-template export, and a Gradio interface.

The CSV is included twice intentionally for now:
- `data/languagelm_dataset.csv` is the organized dataset copy for the repository.
- The root-level `languagelm_dataset.csv` is kept because the notebook currently looks for this filename in the current Colab working directory.

## Run in Google Colab

1. Upload or open `notebooks/LanguageLM.ipynb` in Google Colab.
2. Upload the root-level `languagelm_dataset.csv` into the Colab session when prompted, or place it in the current working directory.
3. Run the setup cell. It installs the notebook's pinned dependencies.
4. Restart the Colab runtime when the notebook setup cell instructs you to.
5. Run the remaining cells from top to bottom.
6. A GPU runtime is recommended for fine-tuning.

## Run locally

Python 3.10–3.12 is recommended for this notebook's dependency stack. Install dependencies with:

```bash
pip install -r requirements.txt
```

Then open the notebook in Jupyter and make sure `languagelm_dataset.csv` is in the notebook's current working directory.

## Important limitations

- The supplied dataset contains 40 parallel rows. This is a small classroom prototype dataset, not enough to claim production-quality dialect translation.
- Dialect spellings and lexicon entries should be checked by native speakers.
- Report evaluation scores only after running the notebook; do not assume or fabricate results.
- Fine-tuned model checkpoints and generated evaluation/review files are created at runtime and are not included in this initial GitHub upload.

## Collaboration plan

Use one shared GitHub repository. Each teammate should work on a separate branch and open a Pull Request before merging into `main`.

Suggested branches:
- `member-1-data`
- `member-2-model`
- `member-3-interface`

Avoid editing the same notebook simultaneously. When the project is modularized later, move reusable code into `src/` modules and update this README.
