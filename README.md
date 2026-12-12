# Customer Review Analyzer (Python + Gemini AI)

An AI-powered project that reads customer reviews and labels each one with a **sentiment** (positive / negative / neutral) and a **topic** (delivery / price / quality / service). It then checks the AI's accuracy against human labels and draws charts that show what customers complain about most.

## Why this project
Businesses get thousands of reviews and cannot read them all. An AI model can label them in minutes, but AI can make mistakes. This project does both parts: it **uses AI to classify** the reviews and it **measures how accurate the AI is**.

## How it works
1. Reads `reviews.csv` with pandas.
2. Sends each review to a Gemini model with a clear prompt.
3. The model returns JSON: `{"sentiment": "...", "topic": "..."}`.
4. The script checks that the labels are valid and retries if a call fails.
5. Saves everything to `outputs/results.csv`.
6. Compares the AI labels with human labels (`true_sentiment`, `true_topic`) and prints the accuracy.
7. Saves the wrong predictions to `outputs/wrong_predictions.csv` so you can study the mistakes.
8. Draws 3 charts with matplotlib.

## Tech stack
Python, Gemini API (`google-genai`), pandas, matplotlib, python-dotenv

## Project structure
```
review-analyzer/
├── analyze_reviews.py    # main script
├── reviews.csv           # sample dataset (40 reviews with human labels)
├── requirements.txt      # packages to install
├── .env.example          # shows the format of the .env file
├── .gitignore            # keeps your API key out of GitHub
├── README.md
└── outputs/              # created when you run the script
    ├── results.csv
    ├── wrong_predictions.csv
    ├── sentiment_chart.png
    ├── topic_chart.png
    └── sentiment_by_topic.png
```

## How to run
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/api-keys).
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Create a file named `.env` (copy `.env.example`) and add your key:
   ```
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-4-hydrogen
   ```
   Use the model name that AI Studio shows under **Get code**.
4. Run:
   ```
   python analyze_reviews.py
   ```

## Use your own dataset
Open `analyze_reviews.py` and change `INPUT_FILE` and `REVIEW_COLUMN` at the top. If your file has no human labels, the script skips the accuracy check and still saves the results and charts. You can also edit `TOPICS` and the prompt for a different business.


## Results
The first run was limited by the Gemini free-tier quota (20 requests per day), so only some reviews were classified. Full results and accuracy numbers will be added after a rerun with enough quota.

## Limitations
- The sample dataset is small (40 reviews) and was written for this demo, so the accuracy shown is for this dataset only.
- Each review gets only one topic, but real reviews can mention several.
- Results can change slightly between runs because AI output is not fully fixed.

## Future improvements
- Allow multiple topics per review.
- Process reviews in batches to run faster.
- Build a Power BI or Streamlit dashboard on top of `results.csv`.
