# Sentiment Analysis Project
This project is a sentiment analysis tool for classifying sentences as negative, neutral, or positive. It uses advanced text preprocessing, lemmatization, and a machine learning pipeline with BERT embeddings and a LinearSVC classifier.

## Features
- Text normalization, tokenization, stop-word removal, and lemmatization
- Custom sentiment hints for improved fallback predictions
- BERT-based sentence embeddings for feature extraction
- Model evaluation with accuracy and confusion matrix
- Interactive prediction for user input

## Requirements
- Python 3.8+
- pandas
- numpy
- scikit-learn
- nltk
- matplotlib
- sentence-transformers

## Installation
1. Clone or download this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install sentence-transformers
   ```

## Usage
1. Place your dataset as `sentiment_dataset.csv` in the project folder. The CSV should have columns: `sentence` and `label` (with values: negative, neutral, positive).
2. Run the analysis:
   ```bash
   python sentiment_analysis.py
   ```
3. The script will display model accuracy, confusion matrix, and prompt you to enter a sentence for sentiment prediction.

## Output
- `confusion_matrix.png`: Visualization of the confusion matrix after training.
- Console output: Model accuracy, confusion matrix, and prediction results for user input.

## Notes
- The model uses BERT embeddings for improved accuracy. You can further improve results by increasing your dataset size or tuning model parameters.
- Make sure to download NLTK resources if prompted.

