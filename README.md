# Oral Cancer CNN — Streamlit Demo

A small Streamlit interface for the supplied 1D CNN model and oral-cancer tabular dataset.

## Project files

Keep these files together in the same GitHub repository folder:

- `app.py` — Streamlit website
- `oral_cancer_cnn_model.keras` — trained model supplied by you
- `archive (5).zip` — dataset ZIP supplied by you
- `requirements.txt` — Python packages
- `README.md` — project instructions
- `.gitignore` — files Git should ignore

`CNN_ORAL.ipynb` is your training notebook. It is useful for reference, but the app does not need it to run.

## Run on your computer

1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy with GitHub and Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, the model file, and dataset ZIP to your GitHub repository.
2. In Streamlit Community Cloud, choose **Create app** and select your repository and `app.py`.
3. Deploy the app.

## Important notes

- The notebook uses tabular fields, not mouth-image uploads.
- The app recreates the preprocessing steps from the notebook using the supplied dataset.
- The model and dataset must come from the same training run.
- This is an educational demonstration, not a medical device or diagnosis. Do not use its output to make healthcare decisions.
