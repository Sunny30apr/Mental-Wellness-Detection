# Mental Wellness Detection & Behavioral Insights

### Reddit + DistilBERT + Gemini GenAI

An NLP and Generative AI project that analyzes public Reddit posts to
estimate a **4-tier Mental Wellness Level (1--4)** and a
**WEMWBS-aligned score (14--70)**. It also uses Gemini GenAI to provide
behavioral themes, practical reflection ideas, and grounding
suggestions.

> **Disclaimer:** This project is intended for research, screening, and
> educational purposes only. It is not a medical, clinical, or
> psychiatric diagnosis. If you or someone else is in distress or facing
> a crisis, contact a qualified mental health professional or a local
> helpline.

------------------------------------------------------------------------

## Project Overview

The project combines three main parts:

-   **DistilBERT Wellness Classifier (`src/`):** Preprocesses text,
    trains a four-class `distilbert-base-uncased` sequence classifier,
    evaluates the model, and maps predictions to a Wellness Level (1--4)
    and WEMWBS-aligned score (14--70).
-   **Streamlit Web App (`app.py`):** Accepts a Reddit username (without
    `u/`), fetches recent posts, and displays wellness metrics and a
    post-wise chart. It uses `st.session_state` to keep results
    available across UI interactions.
-   **Gemini GenAI Advisor (`src/genai_advisor.py`):** Uses
    `google-genai` with `gemini-2.5-flash` and a `gemini-2.5-flash-lite`
    fallback. It includes handling for missing API keys and temporary
    `503`/`429` errors, and generates key themes, non-clinical
    reflection/grounding steps, and a support reminder.

## App Preview

The following screenshots are stored in the repository's `assets/`
folder.

### 1. AI-generated behavioral and wellness insights

![Gemini GenAI Insights](assets/AIInsights.png)

### 2. Model evaluation

![Model Evaluation](assets/evaluation.png)

### 3. Per-post wellness graph

![Per-Post Wellness Graph](assets/wellnessGraph.png)

### 4. Wellness score

![Wellness Score](assets/wellnessScore.png)

------------------------------------------------------------------------

**Observation:** In this evaluation run, the model performed better on
classes 1 and 4, with F1-scores of 0.72 and 0.78. Classes 2 and 3
received scores of 0.00. This indicates difficulty identifying the
middle classes and highlights class imbalance as an area for
improvement. Possible future experiments include class weighting and
more complete multi-epoch GPU training.

------------------------------------------------------------------------

## Project Structure

``` text
mental_health_detector/
├── assets/
│   ├── AIInsights.png
│   ├── evaluation.png
│   ├── wellnessGraph.png
│   └── wellnessScore.png
├── data/
├── models/
├── src/
│   ├── train_distilbert.py
│   ├── evaluate.py
│   └── genai_advisor.py
├── .env.example
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

*This is a simplified view of the project structure. Your local `.venv`,
`.env`, and data/model files may also be present. Do not commit secrets,
virtual environments, or large private datasets to GitHub.*

------------------------------------------------------------------------

## Setup Guide

### 1. Prerequisites

-   Python 3.10 or later
-   Git (if cloning the repository)
-   A Google Gemini API key
-   Reddit API credentials:
    -   `REDDIT_CLIENT_ID`
    -   `REDDIT_CLIENT_SECRET`
    -   `REDDIT_USER_AGENT`

### 2. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd mental_health_detector
```

If the project is already on your computer, open its root folder in VS
Code and run the commands below from that folder.

### 3. Create and activate a virtual environment

**Windows --- Git Bash / MINGW64:**

``` bash
python -m venv .venv
source .venv/Scripts/activate
```

**Windows --- PowerShell:**

``` powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root. You can copy `.env.example`
and add your own values:

``` env
GEMINI_API_KEY=your_gemini_api_key
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=your_reddit_user_agent
```

Keep `.env` private. Make sure it is listed in `.gitignore`. Never
upload API keys or Reddit credentials to GitHub.

### 6. Run the Streamlit app

``` bash
streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open that URL in your
browser.

### 7. Evaluate the model

``` bash
python -m src.evaluate
```

To train the classifier, run:

``` bash
python -m src.train_distilbert
```

Training may require substantial RAM/GPU resources depending on the
dataset and configuration.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   Natural Language Processing (NLP)
-   Hugging Face Transformers
-   DistilBERT (`distilbert-base-uncased`)
-   PyTorch
-   Streamlit
-   Google Gemini API (`google-genai`)
-   Reddit API
-   Pandas and other Python data-science libraries

## Limitations and Future Improvements

-   The model's evaluation results show weak performance on classes 2
    and 3; improve class balance and test class-weighting or sampling
    methods.
-   Evaluate the model on a larger and more diverse dataset.
-   Compare training configurations and report per-class metrics after
    each experiment.
-   Improve the app's handling of unavailable, deleted, or private
    Reddit posts.
-   Continue to present results as non-clinical estimates, not as a
    diagnosis.

## Responsible Use

This project analyzes text patterns from public Reddit posts.
Predictions can be wrong and may be affected by context, sarcasm,
language, dataset bias, and class imbalance. Do not use the output to
make medical decisions or to label, judge, or discriminate against a
person.

------------------------------------------------------------------------

## Author

**Sunny Kumar**
