"""
Flight Data Cleaning and Feature Engineering
Prepare BTS flight data for machine learning
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class FlightDataProcessor:
    """
    Process and clean BTS flight data
    """

    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None

    def load_data(self):
        print(f"Loading data from {self.data_path}...")

        rename_map = {
        'FlightDate':                  'FL_DATE',
        'Reporting_Airline':           'OP_CARRIER',
        'IATA_CODE_Reporting_Airline': 'OP_CARRIER',
        'UniqueCarrier':               'OP_CARRIER',
        'Origin':                      'ORIGIN',
        'Dest':                        'DEST',
        'CRSDepTime':                  'CRS_DEP_TIME',
        'DepTime':                     'DEP_TIME',
        'DepDelay':                    'DEP_DELAY',
        'DepDelayMinutes':             'DEP_DELAY',
        'CRSArrTime':                  'CRS_ARR_TIME',
        'ArrTime':                     'ARR_TIME',
        'ArrDelay':                    'ARR_DELAY',
        'ArrDelayMinutes':             'ARR_DELAY',
        'Cancelled':                   'CANCELLED',
        'Diverted':                    'DIVERTED',
        'Distance':                    'DISTANCE',
        'CarrierDelay':                'CARRIER_DELAY',
        'WeatherDelay':                'WEATHER_DELAY',
        'NASDelay':                    'NAS_DELAY',
        'SecurityDelay':               'SECURITY_DELAY',
        'LateAircraftDelay':           'LATE_AIRCRAFT_DELAY',
        }

        needed_cols = [
        'FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST',
        'CRS_DEP_TIME', 'DEP_TIME', 'DEP_DELAY',
        'CRS_ARR_TIME', 'ARR_TIME', 'ARR_DELAY',
        'CANCELLED', 'DIVERTED', 'DISTANCE',
        'CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY',
        'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY'
        ]

        chunk_size = 500_000
        chunks = []
        total_rows = 0

        print(f"   Reading in chunks of {chunk_size:,} rows...")

        for i, chunk in enumerate(pd.read_csv(
            self.data_path,
            low_memory=False,
            chunksize=chunk_size,
            on_bad_lines='skip'
        )):
        
            # Rename columns
            actual_rename = {
            k: v for k, v in rename_map.items()
            if k in chunk.columns and v not in chunk.columns
            }
            chunk = chunk.rename(columns=actual_rename)

            # CRITICAL FIX: Remove duplicate columns (keep first)
            chunk = chunk.loc[:, ~chunk.columns.duplicated()]

            # Keep only needed columns that exist
            available = [c for c in needed_cols if c in chunk.columns]
            chunk = chunk[available]

            chunks.append(chunk)
            total_rows += len(chunk)
            print(f"   Chunk {i+1}: {total_rows:,} rows loaded...")

        print("   Combining chunks...")
        self.df = pd.concat(chunks, ignore_index=True)
        del chunks

        missing_cols = [c for c in needed_cols if c not in self.df.columns]
        if missing_cols:
            print(f"   ⚠️  Missing columns (skipped): {missing_cols}")

        print(f"✅ Loaded {len(self.df):,} flights")
        print(f"   Columns: {len(self.df.columns)}")
        return self

    def clean_data(self):
        """
        Clean and standardize data
        """
        print("\nCleaning data...")
        initial_count = len(self.df)

        # Convert date column
        self.df['FL_DATE'] = pd.to_datetime(self.df['FL_DATE'], errors='coerce')

        # Drop rows where date conversion failed
        self.df = self.df.dropna(subset=['FL_DATE'])

        # Fill delay columns with 0 (on-time = no delay)
        delay_cols = [
            'DEP_DELAY', 'ARR_DELAY', 'CARRIER_DELAY',
            'WEATHER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY',
            'LATE_AIRCRAFT_DELAY'
        ]
        for col in delay_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(
                    self.df[col], errors='coerce'
                ).fillna(0)

        # Fill CANCELLED / DIVERTED with 0
        for col in ['CANCELLED', 'DIVERTED']:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(
                    self.df[col], errors='coerce'
                ).fillna(0)

        # Remove cancelled flights (they skew delay statistics)
        if 'CANCELLED' in self.df.columns:
            self.df = self.df[self.df['CANCELLED'] == 0].copy()
            removed = initial_count - len(self.df)
            print(f"   Removed {removed:,} cancelled flights")

        # Binary delay indicator (>15 min = delayed)
        self.df['is_delayed'] = (self.df['ARR_DELAY'] > 15).astype(int)

        # Delay severity categories
        def categorize_delay(delay):
            if delay <= 0:
                return 'On-time'
            elif delay <= 15:
                return 'Minor'
            elif delay <= 60:
                return 'Moderate'
            else:
                return 'Severe'

        self.df['delay_category'] = self.df['ARR_DELAY'].apply(categorize_delay)

        print(f" Cleaned. Remaining: {len(self.df):,} flights")
        print(f"   Delay rate: {self.df['is_delayed'].mean()*100:.1f}%")
        return self

    def engineer_features(self):
        """
        Create features for machine learning
        """
        print("\nEngineering features...")

        # Time features from date
        self.df['year']         = self.df['FL_DATE'].dt.year
        self.df['month']        = self.df['FL_DATE'].dt.month
        self.df['day_of_week']  = self.df['FL_DATE'].dt.dayofweek
        self.df['day_of_month'] = self.df['FL_DATE'].dt.day
        self.df['week_of_year'] = self.df['FL_DATE'].dt.isocalendar().week.astype(int)
        self.df['quarter']      = self.df['FL_DATE'].dt.quarter

        # Time-of-day from scheduled departure (HHMM format)
        def time_of_day(time_val):
            try:
                time_int = int(float(time_val))
                hour = time_int // 100
                if   5  <= hour < 12: return 'Morning'
                elif 12 <= hour < 17: return 'Afternoon'
                elif 17 <= hour < 21: return 'Evening'
                else:                 return 'Night'
            except:
                return 'Unknown'

        if 'CRS_DEP_TIME' in self.df.columns:
            self.df['departure_period'] = self.df['CRS_DEP_TIME'].apply(time_of_day)

        # Route feature
        self.df['route'] = self.df['ORIGIN'] + '-' + self.df['DEST']

        # Weekend indicator
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)

        # Season
        def get_season(month):
            if   month in [12, 1, 2]: return 'Winter'
            elif month in [3, 4, 5]:  return 'Spring'
            elif month in [6, 7, 8]:  return 'Summer'
            else:                     return 'Fall'

        self.df['season'] = self.df['month'].apply(get_season)

        # Holiday week indicator
        holidays = [
            (1,  1),   # New Year
            (7,  4),   # Independence Day
            (11, 28),  # Thanksgiving (approximate)
            (12, 25),  # Christmas
        ]

        self.df['is_holiday_week'] = self.df.apply(
            lambda x: int(any(
                x['month'] == m and abs(x['day_of_month'] - d) <= 3
                for m, d in holidays
            )),
            axis=1
        )

        # Distance categories - store as string to avoid Categorical issues
        if 'DISTANCE' in self.df.columns:
            self.df['distance_category'] = pd.cut(
                pd.to_numeric(self.df['DISTANCE'], errors='coerce'),
                bins=[0, 500, 1000, 2000, 5000],
                labels=['Short', 'Medium', 'Long', 'Very_Long']
            ).astype(str)  # CRITICAL: convert to string right away

        print(" Feature engineering complete")
        print("   Added: year, month, day_of_week, quarter, season,")
        print("          departure_period, route, is_weekend,")
        print("          is_holiday_week, distance_category")
        return self

    def add_airline_performance(self):
        """
        Calculate historical airline performance metrics
        """
        print("\nCalculating airline performance metrics...")

        agg_dict = {
            'is_delayed': 'mean',
            'ARR_DELAY':  'mean',
        }

        # Only include CANCELLED if it exists (we removed cancelled rows
        # but the column still exists with all 0s - use is_delayed instead)
        airline_stats = self.df.groupby('OP_CARRIER').agg(
            airline_delay_rate=('is_delayed', 'mean'),
            airline_avg_delay =('ARR_DELAY',  'mean'),
            airline_flight_count=('is_delayed', 'count')
        ).reset_index()

        # Add a proxy cancel rate (0 since we removed cancelled flights,
        # but keeps the column downstream scripts expect)
        airline_stats['airline_cancel_rate'] = 0.0

        self.df = self.df.merge(airline_stats, on='OP_CARRIER', how='left')

        print("Airline performance metrics added")
        return self

    def add_airport_congestion(self):
        """
        Calculate airport congestion metrics
        """
        print("\nCalculating airport congestion...")

        # Origin congestion
        origin_congestion = self.df.groupby(
            ['ORIGIN', 'FL_DATE']
        ).size().reset_index(name='origin_flights_per_day')

        self.df = self.df.merge(
            origin_congestion, on=['ORIGIN', 'FL_DATE'], how='left'
        )

        # Destination congestion
        dest_congestion = self.df.groupby(
            ['DEST', 'FL_DATE']
        ).size().reset_index(name='dest_flights_per_day')

        self.df = self.df.merge(
            dest_congestion, on=['DEST', 'FL_DATE'], how='left'
        )

        print("Airport congestion metrics added")
        return self

    def save(self, output_path):
        """
        Save processed data
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nSaving to {output_path}...")
        self.df.to_csv(output_path, index=False)

        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Saved {len(self.df):,} flights ({size_mb:.1f} MB)")
        return self


# ============================================
# MAIN SCRIPT
# ============================================

def main():

    print("="*60)
    print("FLIGHT DATA PROCESSING - WEEK 5")
    print("="*60)

    # FIXED: Absolute paths - works no matter where script is run from
    base_dir      = Path(__file__).parent.parent.parent  # aviation-project/
    raw_dir       = base_dir / 'data' / 'raw' / 'flights'
    processed_dir = base_dir / 'data' / 'processed'

    # Create output directory if needed
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Verify input files exist before starting
    print("\nChecking input files...")
    for fname in ['bts_2023.csv', 'bts_2024.csv']:
        fpath = raw_dir / fname
        if not fpath.exists():
            print(f"Not found: {fpath}")
            print("Please check your data directory!")
            return
        size_mb = fpath.stat().st_size / (1024 * 1024)
        print(f"✅ Found: {fname} ({size_mb:.0f} MB)")

    # ── Process 2023 ───────────────────────────────────────────
    print("\n" + "="*60)
    print("Processing 2023 flights...")
    print("="*60)

    processor_2023 = FlightDataProcessor(raw_dir / 'bts_2023.csv')
    processor_2023.load_data() \
                  .clean_data() \
                  .engineer_features() \
                  .add_airline_performance() \
                  .add_airport_congestion() \
                  .save(processed_dir / 'flights_2023_processed.csv')

    print(f"\n2023 complete: {len(processor_2023.df):,} flights")

    # ── Process 2024 ───────────────────────────────────────────
    print("\n" + "="*60)
    print("Processing 2024 flights...")
    print("="*60)

    processor_2024 = FlightDataProcessor(raw_dir / 'bts_2024.csv')
    processor_2024.load_data() \
                  .clean_data() \
                  .engineer_features() \
                  .add_airline_performance() \
                  .add_airport_congestion() \
                  .save(processed_dir / 'flights_2024_processed.csv')

    print(f"\n2024 complete: {len(processor_2024.df):,} flights")

    # ── Combine Both Years ─────────────────────────────────────
    print("\n" + "="*60)
    print("Combining datasets...")
    print("="*60)

    df_combined = pd.concat(
        [processor_2023.df, processor_2024.df],
        ignore_index=True
    )

    # Free individual year dataframes from memory
    del processor_2023.df
    del processor_2024.df

    output_combined = processed_dir / 'flights_combined.csv'
    df_combined.to_csv(output_combined, index=False)
    size_mb = output_combined.stat().st_size / (1024 * 1024)
    print(f"Combined: {len(df_combined):,} flights ({size_mb:.0f} MB)")

    # ── Final Summary ──────────────────────────────────────────
    print("\n" + "="*60)
    print("PROCESSING COMPLETE - SUMMARY")
    print("="*60)

    delay_rate = df_combined['is_delayed'].mean() * 100
    avg_delay  = df_combined['ARR_DELAY'].mean()
    total_cols = len(df_combined.columns)
    date_min   = df_combined['FL_DATE'].min()
    date_max   = df_combined['FL_DATE'].max()
    delay_cats = df_combined['delay_category'].value_counts(normalize=True) * 100

    print(f"""
    DATASET STATISTICS:
       Total flights:         {len(df_combined):,}
       Date range:            {date_min} to {date_max}
       Total features:        {total_cols}

    DELAY STATISTICS:
       Overall delay rate:    {delay_rate:.2f}%
       Average delay:         {avg_delay:.1f} minutes

    DELAY BREAKDOWN:
       On-time:               {delay_cats.get('On-time', 0):.1f}%
       Minor  (0-15 min):     {delay_cats.get('Minor', 0):.1f}%
       Moderate (15-60 min):  {delay_cats.get('Moderate', 0):.1f}%
       Severe (60+ min):      {delay_cats.get('Severe', 0):.1f}%
    """)


if __name__ == "__main__":
    main()