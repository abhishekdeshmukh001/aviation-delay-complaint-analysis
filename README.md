# Mining Airline Data to Connect Customer Complaints with Flight Delays and Route Performance

This project builds an aviation intelligence pipeline that connects passenger complaints with flight delay patterns, route performance, emissions, and airline-level operational insights. It combines sentiment analysis, topic modeling, delay prediction, association rule mining, route optimization, and dashboard visualization.

## Project Overview

Airline passengers often complain about delays, cancellations, poor service, and travel disruptions, but these complaints are usually analyzed separately from real flight performance data. This project connects airline customer complaints with operational flight data to identify patterns between passenger sentiment, delay behavior, route performance, and airline efficiency.

The final output is an analytical pipeline and dashboard that helps compare airlines, understand complaint topics, predict flight delay risk, and identify better airline-route options.

## Key Features

- Sentiment analysis on airline complaints using a RoBERTa-based transformer model
- Topic modeling with BERTopic to identify major passenger complaint themes
- Delay prediction using XGBoost and engineered flight features
- Association rule mining to discover common delay-related patterns
- Route optimization using airline, airport, delay, and emissions metrics
- Interactive dashboard with airline comparison, 3D route visualization, and performance summaries

## Tech Stack

**Languages & Libraries:** Python, Pandas, NumPy, scikit-learn, XGBoost, Transformers, BERTopic, mlxtend  
**Visualization:** Matplotlib, Seaborn, Plotly, Dash  
**Data Sources:** BTS flight data, airline tweet/review data, airport and emissions reference data  
**Tools:** Jupyter Notebook, Git, GitHub

## Project Structure

```text
.
├── dashboard/
│   └── app.py
├── notebooks/
│   ├── week02_data_exploration.ipynb
│   ├── week04_topic_modeling.ipynb
│   └── week07_association_rules.ipynb
├── reports/
│   └── weekly_progress/
│       ├── week02_sentiment_dist.png
│       ├── week04_topics_by_airline.png
│       ├── week06_confusion_matrix.png
│       ├── week06_feature_importance.png
│       ├── week07_rules_heatmap.png
│       └── week08_emissions_by_airline.png
├── src/
│   ├── models/
│   │   ├── delay_predictions.py
│   │   ├── emission_calculator.py
│   │   ├── route_optimizer.py
│   │   └── sentiment_model.py
│   └── preprocessing/
│       └── clean_flights.py
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Collection and Preparation

The project uses flight performance data, passenger complaint data, airport metadata, and emissions reference data. Large raw and processed datasets are not included in this repository due to file size limits.

Main preparation steps included:

- collecting BTS flight records for 2023–2024
- cleaning flight delay variables and route-level fields
- preparing airline complaint text for NLP analysis
- generating route, airport, and emissions summary tables

### 2. Sentiment Analysis

A transformer-based RoBERTa sentiment model was used to classify airline complaints into sentiment categories. The output was used to compare negative passenger sentiment across airlines and connect complaint patterns with operational delay data.

![Sentiment Distribution](reports/weekly_progress/week02_sentiment_dist.png)

### 3. Topic Modeling

BERTopic was used to identify major complaint themes from passenger text data, such as delays, cancellations, service issues, baggage, and boarding experience.

![Topics by Airline](reports/weekly_progress/week04_topics_by_airline.png)

### 4. Delay Prediction

An XGBoost-based delay prediction model was trained using engineered flight features such as airline, origin airport, destination airport, month, distance, departure time group, and route-level performance indicators.

![Confusion Matrix](reports/weekly_progress/week06_confusion_matrix.png)

![Feature Importance](reports/weekly_progress/week06_feature_importance.png)

### 5. Association Rule Mining

Association rule mining was used to identify combinations of factors that frequently appeared with flight delays, such as airline-route combinations, distance categories, and travel time patterns.

![Association Rules Heatmap](reports/weekly_progress/week07_rules_heatmap.png)

### 6. Emissions and Route Analysis

The project also estimated route-level emissions and compared airline-route options using delay and emissions metrics.

![Emissions by Airline](reports/weekly_progress/week08_emissions_by_airline.png)

## Results

- Built an end-to-end aviation intelligence pipeline combining NLP, machine learning, and route analytics
- Analyzed large-scale flight data from 2023–2024 and connected it with airline complaint patterns
- Achieved 73.8% sentiment accuracy using transformer-based sentiment classification
- Generated 500+ association rules to identify delay-related operational patterns
- Built an interactive dashboard to compare airline performance and recommend better airline-route options

## Dashboard

The project includes a Dash-based dashboard in `dashboard/app.py`.

To run the dashboard locally:

```bash
pip install -r requirements.txt
python dashboard/app.py
```

Note: The full dashboard requires processed files inside `data/processed/`, which are excluded from GitHub because of size limits.

## Data Availability

The full raw and processed datasets are not included in this repository because they are large. The original project used:

- BTS flight performance data for 2023–2024
- airline complaint/tweet datasets
- airport reference data
- emissions reference data

For GitHub, this repository includes source code, notebooks, and result visuals. A small sample dataset can be added later under `sample_data/` for demonstration.

## How to Reproduce

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/aviation-delay-complaint-analysis.git
cd aviation-delay-complaint-analysis
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate   # Mac/Linux
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run notebooks in order:

```text
notebooks/week02_data_exploration.ipynb
notebooks/week04_topic_modeling.ipynb
notebooks/week07_association_rules.ipynb
```

5. Run the dashboard:

```bash
python dashboard/app.py
```

## Important Note

This repository is a portfolio-friendly version of the project. Large raw datasets, processed flight files, model checkpoints, and cache files are intentionally excluded from GitHub.

## Author

Abhishek Deshmukh  
M.S. Information Science, University of North Carolina at Chapel Hill  
Data Science / Machine Learning / AI Analytics
