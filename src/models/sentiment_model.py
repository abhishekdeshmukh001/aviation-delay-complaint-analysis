"""
Sentiment Analysis Using Pre-trained BERT
This script applies sentiment analysis to tweets
"""

import pandas as pd
import numpy as np
from transformers import pipeline
from tqdm import tqdm
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')


class SentimentAnalyzer:
    """
    Wrapper for sentiment analysis using pre-trained models
    """
    
    def __init__(self, model_name="cardiffnlp/twitter-roberta-base-sentiment"):
        """
        Initialize sentiment analyzer
        
        Args:
            model_name: HuggingFace model to use
        """
        print(f"Loading sentiment model: {model_name}")
        self.model_name = model_name
        self.analyzer = pipeline(
            "sentiment-analysis",
            model=model_name,
            max_length=512,
            truncation=True
        )
        print("Model loaded!")
        
        # LABEL_0 = Negative, LABEL_1 = Neutral, LABEL_2 = Positive
        self.label_map = {
            'LABEL_0': 'NEGATIVE',
            'LABEL_1': 'NEUTRAL',
            'LABEL_2': 'POSITIVE',
            # Also handle if model returns text labels directly
            'NEGATIVE': 'NEGATIVE',
            'NEUTRAL':  'NEUTRAL',
            'POSITIVE': 'POSITIVE',
            'NEG':      'NEGATIVE',
            'NEU':      'NEUTRAL',
            'POS':      'POSITIVE',
        }
    
    def analyze_text(self, text):
        """
        Analyze sentiment of a single text
        """
        try:
            result = self.analyzer(str(text))[0]
            # Normalize label
            result['label'] = self.label_map.get(result['label'].upper(), 'NEUTRAL')
            return result
        except Exception as e:
            return {'label': 'NEUTRAL', 'score': 0.0}
    
    def analyze_batch(self, texts, batch_size=32):
        """
        Analyze sentiment for multiple texts
        """
        results = []
        
        # Clean texts - ensure all are strings and not too long
        cleaned_texts = []
        for text in texts:
            text = str(text)
            # Truncate very long texts (BERT max is 512 tokens)
            if len(text) > 512:
                text = text[:512]
            cleaned_texts.append(text)
        
        print(f"Analyzing {len(cleaned_texts):,} texts in batches of {batch_size}...")
        
        for i in tqdm(range(0, len(cleaned_texts), batch_size), desc="Sentiment Analysis"):
            batch = cleaned_texts[i:i + batch_size]
            
            try:
                batch_results = self.analyzer(batch, truncation=True, max_length=512)
                
                # Normalize labels from LABEL_0/1/2 to NEGATIVE/NEUTRAL/POSITIVE
                for r in batch_results:
                    r['label'] = self.label_map.get(r['label'].upper(), 'NEUTRAL')
                
                results.extend(batch_results)
                
            except Exception as e:
                print(f"\nBatch error at index {i}: {e}")
                print("Adding neutral placeholders for this batch...")
                # Add neutral placeholders for failed batch
                results.extend([{'label': 'NEUTRAL', 'score': 0.5}] * len(batch))
        
        return results
    
    def convert_to_numeric(self, label, score):
        """
        Convert sentiment label to numeric score (-1 to +1)
        """
        label_scores = {
            'NEGATIVE': -1,
            'NEUTRAL':   0,
            'POSITIVE':  1
        }
        
        base_score = label_scores.get(label.upper(), 0)
        
        # Weight by confidence score
        numeric_score = base_score * score
        
        return round(numeric_score, 4)

def main():
    
    print("="*60)
    print("SENTIMENT ANALYSIS - WEEK 3")
    print("="*60)
    
    # ── 1. Load Data ────────────────────────────────────────────
    print("\n1. Loading data...")
    
    from pathlib import Path
    base_dir    = Path(__file__).parent.parent.parent  # aviation-project/
    raw_dir     = base_dir / 'data' / 'raw' / 'sentiment'
    processed_dir = base_dir / 'data' / 'processed'
    
    # ── 1. Load Data ────────────────────────────────────────────
    print("\n1. Loading data...")
    
    # Try multiple possible locations for Tweets.csv
    possible_paths = [
        raw_dir / 'Tweets.csv',
        base_dir / 'data' / 'raw' / 'Tweets.csv',
        base_dir / 'data' / 'Tweets.csv',
        base_dir / 'Tweets.csv',
    ]
    
    input_path = None
    for path in possible_paths:
        if path.exists():
            input_path = path
            print(f"   Found: {input_path}")
            break
    
    if input_path is None:
        print("Tweets.csv not found! Searched in:")
        for p in possible_paths:
            print(f"   - {p}")
        print("\nPlease move Tweets.csv to:")
        print(f"   {raw_dir / 'Tweets.csv'}")
        return
    
    df = pd.read_csv(input_path)
    print(f"   Loaded {len(df):,} tweets")
    print(f"   Columns: {list(df.columns)}")


    # Check for required columns
    if 'text' not in df.columns:
        # Try to find text column
        text_cols = [c for c in df.columns if 'text' in c.lower()]
        if text_cols:
            df = df.rename(columns={text_cols[0]: 'text'})
            print(f"   Renamed '{text_cols[0]}' → 'text'")
        else:
            raise ValueError(f"No text column found! Available: {df.columns.tolist()}")
    
    # Drop rows with missing text
    df = df.dropna(subset=['text'])
    print(f"After removing empty texts: {len(df):,} tweets")
    
    # ── 2. Initialize Analyzer ──────────────────────────────────
    print("\n2. Initializing sentiment analyzer...")
    analyzer = SentimentAnalyzer()
    
    # ── 3. Run Sentiment Analysis ───────────────────────────────
    print("\n3. Running sentiment analysis...")
    print("Full dataset (~14K tweets) takes ~15-20 minutes on CPU")
    print("TIP: Set sample_size = 1000 to test first\n")
    
    # Set to len(df) for full analysis once you've verified it works
    sample_size = len(df)  # Change to 1000 for quick test
    
    df_sample = df.head(sample_size).copy()
    
    # Run analysis
    results = analyzer.analyze_batch(
        df_sample['text'].tolist(),
        batch_size=32
    )
    
    # ── 4. Add Results to DataFrame ─────────────────────────────
    print("\n4. Processing results...")
    
    df_sample['predicted_label'] = [r['label'] for r in results]
    df_sample['predicted_score'] = [r['score']  for r in results]
    
    # Numeric sentiment score (-1 to +1)
    df_sample['sentiment_numeric'] = df_sample.apply(
        lambda x: analyzer.convert_to_numeric(
            x['predicted_label'],
            x['predicted_score']
        ),
        axis=1
    )
    
    # ── 5. Evaluate Against Ground Truth ────────────────────────
    print("\n5. Evaluation against original labels...")
    
    if 'airline_sentiment' in df_sample.columns:
        # Map original labels to match predicted labels
        label_map = {
            'negative': 'NEGATIVE',
            'neutral':  'NEUTRAL',
            'positive': 'POSITIVE'
        }
        df_sample['original_mapped'] = df_sample['airline_sentiment'].map(label_map)
        
        # Remove rows where mapping failed
        valid_rows = df_sample['original_mapped'].notna()
        df_eval = df_sample[valid_rows]
        
        # Calculate accuracy
        correct  = (df_eval['predicted_label'] == df_eval['original_mapped']).sum()
        accuracy = correct / len(df_eval) * 100
        
        print(f"\nOverall Accuracy: {accuracy:.2f}%")
        print(f"Correct: {correct:,} / {len(df_eval):,} tweets")
        
        # Prediction distribution
        print(f"\nPredicted label distribution:")
        pred_dist = df_sample['predicted_label'].value_counts()
        for label, count in pred_dist.items():
            pct = count / len(df_sample) * 100
            bar = '█' * int(pct / 2)
            print(f"{label:10s}: {count:5,} ({pct:5.1f}%) {bar}")
        
        # Classification report
        print("\n   Classification Report:")
        print(classification_report(
            df_eval['original_mapped'],
            df_eval['predicted_label'],
            target_names=['NEGATIVE', 'NEUTRAL', 'POSITIVE']
        ))
        
        # Show misclassified examples
        print("\nSample misclassified tweets:")
        misclassified = df_eval[
            df_eval['predicted_label'] != df_eval['original_mapped']
        ].head(3)
        
        for _, row in misclassified.iterrows():
            print(f"\nTweet:     {str(row['text'])[:80]}...")
            print(f"Actual:    {row['original_mapped']}")
            print(f"Predicted: {row['predicted_label']} (confidence: {row['predicted_score']:.2f})")
    
    else:
        print("No ground truth labels found - skipping evaluation")
    
    # ── 6. Save Results ─────────────────────────────────────────
    print("\n6. Saving results...")
    
    output_path = processed_dir / 'tweets_with_sentiment.csv'
    df_sample.to_csv(output_path, index=False)
    
    size_mb = df_sample.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Saved {len(df_sample):,} tweets to: {output_path}")
    print(f"File size: ~{size_mb:.1f} MB")
    
    # ── 7. Summary ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS COMPLETE!")
    print("="*60)
    
    neg_pct = (df_sample['predicted_label'] == 'NEGATIVE').mean() * 100
    neu_pct = (df_sample['predicted_label'] == 'NEUTRAL').mean()  * 100
    pos_pct = (df_sample['predicted_label'] == 'POSITIVE').mean() * 100
    avg_score = df_sample['sentiment_numeric'].mean()
    
    print(f"""
    RESULTS SUMMARY:
    Tweets analyzed:  {len(df_sample):,}
       
    Negative:         {neg_pct:.1f}%
    Neutral:          {neu_pct:.1f}%
    Positive:         {pos_pct:.1f}%
    
    Avg sentiment score: {avg_score:.3f}  (-1=very negative, +1=very positive)
    """)
    print("="*60)

if __name__ == "__main__":
    main()