"""
Delay Prediction Model
Predict flight delays using XGBoost and ensemble methods
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                              roc_auc_score, accuracy_score, 
                              precision_score, recall_score, f1_score,
                              roc_curve)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DelayPredictor:
    """
    Flight delay prediction model
    """
    
    def __init__(self):
        self.model            = None
        self.label_encoders   = {}
        self.feature_names    = None
        self.feature_importance = None
    
    def prepare_data(self, df):
        """
        Prepare data for modeling
        """
        print("Preparing data for modeling...")
        
        # ── All features produced by clean_flights.py ─────────────
        all_possible_features = [
            # Time features
            'month', 'day_of_week', 'day_of_month',
            'week_of_year', 'quarter',
            # Binary flags
            'is_weekend', 'is_holiday_week',
            # Categorical
            'OP_CARRIER', 'ORIGIN', 'DEST',
            'departure_period', 'distance_category', 'season',
            # Numeric
            'DISTANCE',
            # Airline performance (from add_airline_performance)
            'airline_delay_rate', 'airline_avg_delay', 'airline_cancel_rate',
            # Airport congestion (from add_airport_congestion)
            'origin_flights_per_day', 'dest_flights_per_day'
        ]
        
        # Only use columns that actually exist in the dataframe
        feature_columns = [c for c in all_possible_features if c in df.columns]
        missing_features = [c for c in all_possible_features if c not in df.columns]
        
        if missing_features:
            print(f"Missing features (skipped): {missing_features}")
        
        print(f"Using {len(feature_columns)} features")
        
        # Make a copy with only needed columns
        df_model = df[feature_columns + ['is_delayed']].copy()
        
        # ── CRITICAL FIX: Convert Categorical columns to string first ──
        # distance_category is pd.Categorical - XGBoost can't handle it
        for col in ['distance_category', 'season', 'departure_period']:
            if col in df_model.columns:
                df_model[col] = df_model[col].astype(str)
        
        # ── Encode categorical columns ─────────────────────────────
        categorical_columns = [
            'OP_CARRIER', 'ORIGIN', 'DEST',
            'departure_period', 'distance_category', 'season'
        ]
        
        for col in categorical_columns:
            if col in df_model.columns:
                le = LabelEncoder()
                df_model[col] = le.fit_transform(df_model[col].astype(str))
                self.label_encoders[col] = le
        
        # ── Handle missing values ──────────────────────────────────
        df_model = df_model.fillna(0)
        
        # ── Separate features and target ───────────────────────────
        X = df_model[feature_columns]
        y = df_model['is_delayed']
        
        self.feature_names = feature_columns
        
        print(f"Data prepared: {X.shape[0]:,} samples, {X.shape[1]} features")
        print(f"\n   Class distribution:")
        print(f"   On-time:  {(y==0).sum():,} ({(y==0).mean()*100:.1f}%)")
        print(f"   Delayed:  {(y==1).sum():,} ({(y==1).mean()*100:.1f}%)")
        
        return X, y, feature_columns
    
    def train(self, X_train, y_train, X_val, y_val):
        """
        Train XGBoost model
        """
        print("\nTraining XGBoost model...")
        print("This may take 10-30 minutes depending on data size...\n")
        
        # Calculate scale_pos_weight to handle class imbalance
        # (there are more on-time flights than delayed)
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count
        print(f"   Class imbalance ratio: {scale_pos_weight:.2f}")
        print(f"   (Using scale_pos_weight to handle imbalance)")
        
        self.model = xgb.XGBClassifier(
            max_depth          = 6,
            learning_rate      = 0.1,
            n_estimators       = 500,
            objective          = 'binary:logistic',
            eval_metric        = 'auc',
            scale_pos_weight   = scale_pos_weight,   # Handle class imbalance
            random_state       = 42,
            n_jobs             = -1,
            early_stopping_rounds = 50,
            verbosity          = 1
        )
        
        self.model.fit(
            X_train, y_train,
            eval_set     = [(X_train, y_train), (X_val, y_val)],
            verbose      = 50
        )
        
        best_round = self.model.best_iteration
        print(f"\nTraining complete! Best round: {best_round}")
        
        return self
    
    def evaluate(self, X_test, y_test, output_dir):
        """
        Evaluate model and save all visualizations
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred       = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy  = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall    = recall_score(y_test, y_pred, zero_division=0)
        f1        = f1_score(y_test, y_pred, zero_division=0)
        auc       = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\nMETRICS:")
        print(f"   Accuracy:  {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {auc:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=['On-time', 'Delayed']
        ))
        
        # ── Visualization 1: Confusion Matrix ─────────────────────
        print("\nGenerating visualizations...")
        
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['On-time', 'Delayed'],
                    yticklabels=['On-time', 'Delayed'])
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add percentages inside cells
        total = cm.sum()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j + 0.5, i + 0.7, f'({cm[i,j]/total*100:.1f}%)',
                        ha='center', va='center', fontsize=9, color='gray')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'week06_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Confusion matrix saved")
        
        # ── Visualization 2: Feature Importance ───────────────────
        self.feature_importance = pd.DataFrame({
            'feature':    self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n   Top 15 Most Important Features:")
        for _, row in self.feature_importance.head(15).iterrows():
            bar = '█' * int(row['importance'] * 200)
            print(f"   {row['feature']:30s} {row['importance']:.4f} {bar}")
        
        plt.figure(figsize=(10, 8))
        top_features = self.feature_importance.head(20)
        colors = plt.cm.RdYlGn(
            np.linspace(0.3, 0.9, len(top_features))[::-1]
        )
        plt.barh(range(len(top_features)), 
                 top_features['importance'],
                 color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance Score', fontsize=12)
        plt.title('Top 20 Feature Importances', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(output_dir / 'week06_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Feature importance saved")
        
        # ── Visualization 3: ROC Curve ────────────────────────────
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2.5, color='#2196F3',
                 label=f'XGBoost (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.fill_between(fpr, tpr, alpha=0.1, color='#2196F3')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Delay Prediction', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'week06_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("ROC curve saved")
        
        # ── Visualization 4: Prediction Probability Distribution ──
        plt.figure(figsize=(10, 5))
        
        plt.hist(y_pred_proba[y_test == 0], bins=50, alpha=0.6, 
                 color='green', label='On-time flights', density=True)
        plt.hist(y_pred_proba[y_test == 1], bins=50, alpha=0.6, 
                 color='red', label='Delayed flights', density=True)
        
        plt.axvline(x=0.5, color='black', linestyle='--', 
                    linewidth=1.5, label='Decision threshold (0.5)')
        plt.xlabel('Predicted Probability of Delay', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'week06_probability_distribution.png', 
                    dpi=300, bbox_inches='tight')
        plt.show()
        print("Probability distribution saved")
        
        return {
            'accuracy':  accuracy,
            'precision': precision,
            'recall':    recall,
            'f1':        f1,
            'auc':       auc
        }
    
    def save_model(self, model_path):
        """
        Save trained model and encoders
        """
        model_path = Path(model_path)
        model_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving model to {model_path}...")
        
        # Save XGBoost model
        self.model.save_model(str(model_path / 'xgboost_delay_model.json'))
        
        # Save label encoders
        joblib.dump(self.label_encoders, model_path / 'label_encoders.pkl')
        
        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv(
                model_path / 'feature_importance.csv', index=False
            )
        
        # Save feature names list
        joblib.dump(self.feature_names, model_path / 'feature_names.pkl')
        
        print("Model saved successfully!")
        print(f"   Files saved:")
        print(f"   - xgboost_delay_model.json")
        print(f"   - label_encoders.pkl")
        print(f"   - feature_importance.csv")
        print(f"   - feature_names.pkl")

def main():
    
    print("="*60)
    print("DELAY PREDICTION MODEL - WEEK 6")
    print("="*60)
    
    # ── Paths ──────────────────────────────────────────────────
    base_dir    = Path(__file__).parent.parent.parent
    data_dir    = base_dir / 'data'
    reports_dir = base_dir / 'reports' / 'weekly_progress'
    models_dir  = data_dir / 'models'
    
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # ── 1. Load Data in Chunks ─────────────────────────────────
    print("\n1. Loading processed flight data...")
    
    data_path = data_dir / 'processed' / 'flights_combined.csv'
    
    if not data_path.exists():
        print(f" File not found: {data_path}")
        print("   Please run clean_flights.py first!")
        return
    
    size_mb = data_path.stat().st_size / (1024 * 1024)
    print(f"   File size: {size_mb:.0f} MB - reading in chunks...")
    
    # Only load columns needed for modeling (saves memory)
    needed_cols = [
        'month', 'day_of_week', 'day_of_month',
        'week_of_year', 'quarter',
        'is_weekend', 'is_holiday_week',
        'OP_CARRIER', 'ORIGIN', 'DEST',
        'departure_period', 'distance_category', 'season',
        'DISTANCE',
        'airline_delay_rate', 'airline_avg_delay', 'airline_cancel_rate',
        'origin_flights_per_day', 'dest_flights_per_day',
        'is_delayed'
    ]
    
    chunks = []
    total_rows = 0
    
    for i, chunk in enumerate(pd.read_csv(
        data_path,
        low_memory=False,
        chunksize=500_000,
        on_bad_lines='skip'
    )):
        # Keep only needed columns that exist in this chunk
        available = [c for c in needed_cols if c in chunk.columns]
        chunk = chunk[available]
        chunks.append(chunk)
        total_rows += len(chunk)
        print(f"   Chunk {i+1}: {total_rows:,} rows loaded...")
    
    print("   Combining chunks...")
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    
    print(f" Loaded {len(df):,} flights")
    print(f"   Columns: {len(df.columns)}")
    
    # ── 2. Sample for speed ────────────────────────────────────
    SAMPLE_SIZE = 500_000  # Set to None to use all data
    
    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=42)
        print(f"   Using random sample of {len(df):,} flights")
    
    # ── 3. Prepare Features ────────────────────────────────────
    print("\n2. Preparing features...")
    predictor = DelayPredictor()
    X, y, feature_names = predictor.prepare_data(df)
    del df  # Free memory after preparing features
    
    # ── 4. Train/Val/Test Split ────────────────────────────────
    print("\n3. Splitting data (60% train / 20% val / 20% test)...")
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )
    
    print(f"   Train: {len(X_train):,} samples")
    print(f"   Val:   {len(X_val):,} samples")
    print(f"   Test:  {len(X_test):,} samples")
    
    # ── 5. Train Model ─────────────────────────────────────────
    print("\n4. Training model...")
    predictor.train(X_train, y_train, X_val, y_val)
    
    # ── 6. Evaluate ────────────────────────────────────────────
    print("\n5. Evaluating model...")
    metrics = predictor.evaluate(X_test, y_test, reports_dir)
    
    # ── 7. Save Model ──────────────────────────────────────────
    print("\n6. Saving model...")
    predictor.save_model(models_dir)
    
    # ── 8. Final Summary ───────────────────────────────────────
    print("\n" + "="*60)
    print("✅ WEEK 6 COMPLETE!")
    print("="*60)
    print(f"""
    
          FINAL MODEL PERFORMANCE:
       Accuracy:  {metrics['accuracy']*100:.2f}%
       Precision: {metrics['precision']*100:.2f}%
       Recall:    {metrics['recall']*100:.2f}%
       F1-Score:  {metrics['f1']*100:.2f}%
       ROC-AUC:   {metrics['auc']:.4f}

    SAVED FILES:
       {models_dir / 'xgboost_delay_model.json'}
       {models_dir / 'label_encoders.pkl'}

    VISUALIZATIONS:
       {reports_dir / 'week06_confusion_matrix.png'}
       {reports_dir / 'week06_feature_importance.png'}
       {reports_dir / 'week06_roc_curve.png'}
       {reports_dir / 'week06_probability_distribution.png'}
    """)


if __name__ == "__main__":
    main()