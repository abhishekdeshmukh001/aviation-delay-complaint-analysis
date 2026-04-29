"""
Emission Calculator
Calculate CO2 emissions for flights
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import geopy - install if missing
try:
    from geopy.distance import geodesic
    GEOPY_AVAILABLE = True
except ImportError:
    print("  geopy not installed. Run: pip install geopy")
    print("   Falling back to BTS DISTANCE column instead.")
    GEOPY_AVAILABLE = False


class EmissionCalculator:
    """
    Calculate and analyze flight emissions
    """

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)

        # ICAO average emission factors (kg CO2 per km per passenger)
        self.emission_factors = {
            'Short':     0.158,   # < 500 km
            'Medium':    0.115,   # 500-1000 km
            'Long':      0.092,   # 1000-2000 km
            'Very_Long': 0.082,   # > 2000 km
            'nan':       0.092,   # fallback for missing category
            'Unknown':   0.092,   # fallback
        }

        self.airports = None
        self.load_airport_data()

    def load_airport_data(self):
        """
        Load airport location data from OpenFlights
        """
        airports_path = self.base_dir / 'data' / 'raw' / 'emissions' / 'airports.csv'

        if not airports_path.exists():
            print(f"  airports.csv not found at: {airports_path}")
            print("   Great circle distances unavailable - will use BTS DISTANCE column")
            return

        try:
            # OpenFlights format
            self.airports = pd.read_csv(
                airports_path,
                names=[
                    'id', 'name', 'city', 'country', 'iata', 'icao',
                    'latitude', 'longitude', 'altitude', 'timezone',
                    'dst', 'tz_database', 'type', 'source'
                ],
                encoding='utf-8',
                on_bad_lines='skip'
            )

            # Keep only what we need
            self.airports = self.airports[['iata', 'latitude', 'longitude']]
            self.airports = self.airports.dropna()

            # Remove entries with no IATA code
            self.airports = self.airports[self.airports['iata'] != '\\N']
            self.airports = self.airports[self.airports['iata'].str.len() == 3]

            print(f" Loaded {len(self.airports):,} airport locations")

        except Exception as e:
            print(f"  Could not load airport data: {e}")
            self.airports = None

    def calculate_great_circle_distance(self, origin, dest):
        """
        Calculate great circle distance between airports in km
        Returns None if airports not found or geopy unavailable
        """
        if self.airports is None or not GEOPY_AVAILABLE:
            return None

        origin_data = self.airports[self.airports['iata'] == origin]
        dest_data   = self.airports[self.airports['iata'] == dest]

        if origin_data.empty or dest_data.empty:
            return None

        try:
            origin_coords = (
                float(origin_data.iloc[0]['latitude']),
                float(origin_data.iloc[0]['longitude'])
            )
            dest_coords = (
                float(dest_data.iloc[0]['latitude']),
                float(dest_data.iloc[0]['longitude'])
            )
            return geodesic(origin_coords, dest_coords).kilometers
        except Exception:
            return None

    def calculate_emissions(self, distance_km, distance_category, passengers=150):
        """
        Calculate CO2 emissions for a flight

        Args:
            distance_km:        Flight distance in km
            distance_category:  Short/Medium/Long/Very_Long (string)
            passengers:         Average passengers per flight

        Returns:
            dict with emission metrics
        """
        # FIXED: distance_category is now stored as string from clean_flights.py
        dist_cat = str(distance_category) if pd.notna(distance_category) else 'Unknown'
        factor = self.emission_factors.get(dist_cat, 0.092)

        try:
            dist = float(distance_km) if pd.notna(distance_km) else 0.0
        except:
            dist = 0.0

        co2_per_pax   = dist * factor
        co2_total     = co2_per_pax * passengers

        return {
            'co2_per_passenger_kg': round(co2_per_pax, 4),
            'co2_total_kg':         round(co2_total, 4),
            'co2_factor':           factor          # FIXED: renamed from co2_per_km to avoid confusion
        }

    def calculate_excess_emissions_from_delays(self, delay_minutes, aircraft_type='medium'):
        """
        Calculate excess CO2 caused by delays (taxi/holding)

        Args:
            delay_minutes: Delay duration in minutes
            aircraft_type: small / medium / large

        Returns:
            Excess CO2 in kg
        """
        burn_rates = {
            'small':  0.8,
            'medium': 1.2,
            'large':  1.8
        }

        try:
            delay = max(0.0, float(delay_minutes))
        except:
            delay = 0.0

        fuel_burn_kg = delay * burn_rates.get(aircraft_type, 1.2)
        co2_kg = fuel_burn_kg * 3.16  # 1 kg jet fuel ≈ 3.16 kg CO2

        return round(co2_kg, 4)

    def analyze_route_efficiency(self, origin, dest, actual_distance_km):
        """
        Compare actual route distance to optimal great circle distance
        """
        optimal_distance = self.calculate_great_circle_distance(origin, dest)

        if optimal_distance is None or actual_distance_km <= 0:
            return None

        excess_distance = max(0, actual_distance_km - optimal_distance)
        efficiency      = optimal_distance / actual_distance_km
        excess_co2      = excess_distance * 0.092

        return {
            'optimal_distance_km':         round(optimal_distance, 2),
            'actual_distance_km':          round(actual_distance_km, 2),
            'excess_distance_km':          round(excess_distance, 2),
            'efficiency_score':            round(efficiency, 4),
            'excess_co2_per_passenger_kg': round(excess_co2, 4)
        }


# ============================================
# MAIN ANALYSIS SCRIPT
# ============================================

def main():
    print("="*60)
    print("EMISSION ANALYSIS - WEEK 8")
    print("="*60)

    # FIXED: Absolute paths - works no matter where script is run from
    base_dir      = Path(__file__).parent.parent.parent  # aviation-project/
    processed_dir = base_dir / 'data' / 'processed'
    reports_dir   = base_dir / 'reports' / 'weekly_progress'

    reports_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Initialize Calculator ───────────────────────────────
    print("\n1. Initializing emission calculator...")
    calc = EmissionCalculator(base_dir)

    # ── 2. Load Flight Data in Chunks ─────────────────────────
    print("\n2. Loading flight data in chunks...")

    data_path = processed_dir / 'flights_combined.csv'
    if not data_path.exists():
        print(f" File not found: {data_path}")
        print("   Please run clean_flights.py first!")
        return

    size_mb = data_path.stat().st_size / (1024 * 1024)
    print(f"   File size: {size_mb:.0f} MB - reading in chunks...")

    # Only load columns we need for emission analysis
    needed_cols = [
        'FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST',
        'DISTANCE', 'distance_category',
        'ARR_DELAY', 'is_delayed', 'delay_category'
    ]

    chunks = []
    total_rows = 0

    for i, chunk in enumerate(pd.read_csv(
        data_path,
        low_memory=False,
        chunksize=500_000,
        on_bad_lines='skip'
    )):
        available = [c for c in needed_cols if c in chunk.columns]
        chunk = chunk[available]
        chunks.append(chunk)
        total_rows += len(chunk)
        print(f"   Chunk {i+1}: {total_rows:,} rows loaded...")

    print("   Combining chunks...")
    df = pd.concat(chunks, ignore_index=True)
    del chunks

    # FIXED: distance_category is string from clean_flights.py - no conversion needed
    if 'distance_category' in df.columns:
        df['distance_category'] = df['distance_category'].astype(str)

    print(f" Loaded {len(df):,} flights")

    # ── 3. Sample for Processing ───────────────────────────────
    SAMPLE_SIZE = 100_000
    df_sample = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=42
    ).copy()
    del df  # Free memory

    print(f"   Using sample of {len(df_sample):,} flights")

    # ── 4. Calculate Base Emissions ────────────────────────────
    print("\n3. Calculating base emissions...")

    emissions_results = df_sample.apply(
        lambda row: calc.calculate_emissions(
            row.get('DISTANCE', 0),
            row.get('distance_category', 'Unknown')
        ),
        axis=1
    )

    emissions_df = pd.DataFrame(emissions_results.tolist())
    df_sample = pd.concat(
        [df_sample.reset_index(drop=True), emissions_df.reset_index(drop=True)],
        axis=1
    )

    print(f" Emissions calculated")
    print(f"   Avg CO2 per passenger: {df_sample['co2_per_passenger_kg'].mean():.1f} kg")
    print(f"   Total CO2 (sample):    {df_sample['co2_total_kg'].sum()/1e6:.2f} million kg")

    # ── 5. Calculate Delay Excess Emissions ────────────────────
    print("\n4. Calculating excess emissions from delays...")

    df_sample['excess_co2_from_delay'] = df_sample['ARR_DELAY'].apply(
        lambda x: calc.calculate_excess_emissions_from_delays(max(0, x) if pd.notna(x) else 0)
    )

    total_excess = df_sample['excess_co2_from_delay'].sum()
    total_base   = df_sample['co2_total_kg'].sum()
    print(f"✅ Excess CO2 from delays: {total_excess/1e6:.3f} million kg")
    print(f"   = {total_excess/total_base*100:.1f}% of total emissions")

    # ── 6. Aggregate by Airline ────────────────────────────────
    print("\n5. Aggregating by airline...")

    airline_emissions = df_sample.groupby('OP_CARRIER').agg(
        total_co2_kg         =('co2_total_kg',         'sum'),
        avg_co2_per_pax      =('co2_per_passenger_kg', 'mean'),
        avg_co2_factor       =('co2_factor',           'mean'),  # FIXED: was co2_per_km
        excess_co2_from_delays=('excess_co2_from_delay','sum'),
        flight_count         =('FL_DATE',              'count')
    ).reset_index()

    airline_emissions['co2_per_flight']    = (
        airline_emissions['total_co2_kg'] / airline_emissions['flight_count']
    )
    airline_emissions['delay_impact_pct'] = (
        airline_emissions['excess_co2_from_delays'] /
        airline_emissions['total_co2_kg'] * 100
    ).round(2)

    print("\nAirline Emissions Summary (top 10 by total CO2):")
    print("-" * 70)
    top_airlines_display = airline_emissions.sort_values(
        'total_co2_kg', ascending=False
    ).head(10)
    for _, row in top_airlines_display.iterrows():
        print(f"  {row['OP_CARRIER']:4s} | "
              f"Total: {row['total_co2_kg']/1e6:6.2f}M kg | "
              f"Per pax: {row['avg_co2_per_pax']:6.1f} kg | "
              f"Delay impact: {row['delay_impact_pct']:4.1f}%")

    # ── 7. Visualizations ──────────────────────────────────────
    print("\n6. Creating visualizations...")

    # Plot 1: Total emissions by airline
    print("   Creating total emissions chart...")
    top10 = airline_emissions.nlargest(10, 'total_co2_kg')

    plt.figure(figsize=(12, 6))
    bars = plt.bar(
        top10['OP_CARRIER'],
        top10['total_co2_kg'] / 1_000_000,
        color=plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(top10)))
    )
    plt.xlabel('Airline', fontsize=12)
    plt.ylabel('Total CO2 (Million kg)', fontsize=12)
    plt.title('Total CO2 Emissions by Airline (Sample)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')

    # Add value labels on bars
    for bar, val in zip(bars, top10['total_co2_kg'] / 1_000_000):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.1f}M', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(reports_dir / 'week08_emissions_by_airline.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("    Emissions by airline saved")

    # Plot 2: Emission efficiency (CO2 factor per airline)
    print("   Creating efficiency chart...")
    airline_eff = airline_emissions[airline_emissions['flight_count'] > 100].copy()
    airline_eff = airline_eff.sort_values('avg_co2_factor')

    plt.figure(figsize=(12, 6))
    colors = plt.cm.RdYlGn(
        np.linspace(0.8, 0.2, len(airline_eff))
    )
    plt.barh(airline_eff['OP_CARRIER'], airline_eff['avg_co2_factor'], color=colors)
    plt.xlabel('Avg CO2 per passenger-km (kg)', fontsize=12)
    plt.ylabel('Airline', fontsize=12)
    plt.title('Airline Emission Efficiency\n(Lower = More Efficient)',
              fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / 'week08_emission_efficiency.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("    Efficiency chart saved")

    # Plot 3: Delay impact on emissions scatter
    print("   Creating delay emissions scatter...")
    delayed_only = df_sample[df_sample['ARR_DELAY'] > 0].sample(
        n=min(10000, len(df_sample[df_sample['ARR_DELAY'] > 0])),
        random_state=42
    )

    plt.figure(figsize=(10, 6))
    plt.scatter(
        delayed_only['ARR_DELAY'],
        delayed_only['excess_co2_from_delay'],
        alpha=0.3, s=5, color='#F44336'
    )
    plt.xlabel('Arrival Delay (minutes)', fontsize=12)
    plt.ylabel('Excess CO2 from Delay (kg)', fontsize=12)
    plt.title('Impact of Delays on CO2 Emissions',
              fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / 'week08_delay_emissions.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("    Delay emissions scatter saved")

    # Plot 4: Emissions by distance category
    print("   Creating emissions by distance category chart...")
    dist_emissions = df_sample.groupby('distance_category').agg(
        avg_co2_per_pax=('co2_per_passenger_kg', 'mean'),
        flight_count   =('FL_DATE', 'count')
    ).reset_index()

    # Remove 'nan' category
    dist_emissions = dist_emissions[
        ~dist_emissions['distance_category'].isin(['nan', 'None', 'Unknown'])
    ]

    plt.figure(figsize=(9, 5))
    plt.bar(
        dist_emissions['distance_category'],
        dist_emissions['avg_co2_per_pax'],
        color=['#4CAF50', '#2196F3', '#FF9800', '#F44336'][:len(dist_emissions)]
    )
    plt.xlabel('Flight Distance Category', fontsize=12)
    plt.ylabel('Avg CO2 per Passenger (kg)', fontsize=12)
    plt.title('CO2 per Passenger by Distance Category',
              fontsize=14, fontweight='bold')

    for i, row in dist_emissions.iterrows():
        plt.text(i - dist_emissions.index[0],
                row['avg_co2_per_pax'] + 0.5,
                f"{row['avg_co2_per_pax']:.1f} kg",
                ha='center', fontsize=10)

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / 'week08_emissions_by_distance.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("    Emissions by distance saved")

    # ── 8. Save Results ────────────────────────────────────────
    print("\n7. Saving results...")

    emissions_output = processed_dir / 'flights_with_emissions.csv'
    airline_output   = processed_dir / 'airline_emissions_summary.csv'

    df_sample.to_csv(emissions_output, index=False)
    airline_emissions.to_csv(airline_output, index=False)

    print(f" Flight emissions saved to: {emissions_output}")
    print(f" Airline summary saved to:  {airline_output}")

    # ── 9. Key Findings ────────────────────────────────────────
    print("\n" + "="*60)
    print("KEY FINDINGS - WEEK 8")
    print("="*60)

    total_co2_m   = df_sample['co2_total_kg'].sum() / 1_000_000
    total_excess_m = df_sample['excess_co2_from_delay'].sum() / 1_000_000

    most_efficient   = airline_eff.nsmallest(1, 'avg_co2_factor').iloc[0]
    least_efficient  = airline_eff.nlargest(1, 'avg_co2_factor').iloc[0]
    most_delay_impact = airline_emissions.nlargest(1, 'delay_impact_pct').iloc[0]

    print(f"""
       EMISSION SUMMARY (sample of {len(df_sample):,} flights):
       Total CO2:              {total_co2_m:.2f} million kg
       Excess CO2 from delays: {total_excess_m:.3f} million kg
       Delay emission share:   {total_excess_m/total_co2_m*100:.1f}%

       AIRLINE EFFICIENCY:
       Most efficient:         {most_efficient['OP_CARRIER']}
                               ({most_efficient['avg_co2_factor']:.4f} kg CO2/pax-km)
       Least efficient:        {least_efficient['OP_CARRIER']}
                               ({least_efficient['avg_co2_factor']:.4f} kg CO2/pax-km)
       Highest delay impact:   {most_delay_impact['OP_CARRIER']}
                               ({most_delay_impact['delay_impact_pct']:.1f}% extra emissions from delays)

    KEY INSIGHT:
       Delays are not just a time problem - they add measurable
       CO2 emissions. Reducing delays = reducing carbon footprint!
    """)

print("="*60)

if __name__ == "__main__":
    main()