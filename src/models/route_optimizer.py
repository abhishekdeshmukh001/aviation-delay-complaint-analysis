"""
Route Optimizer
Analyze and optimize flight routes using BTS data + great circle distances
Feeds into the 3D globe dashboard tab
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

try:
    from geopy.distance import geodesic
    GEOPY_AVAILABLE = True
except ImportError:
    print("⚠️  geopy not installed. Run: pip install geopy")
    GEOPY_AVAILABLE = False

# ============================================
# PATHS
# ============================================

base_dir      = Path(__file__).parent.parent.parent   # aviation-project/
processed_dir = base_dir / 'data' / 'processed'
reports_dir   = base_dir / 'reports' / 'weekly_progress'
models_dir    = base_dir / 'data' / 'models'

reports_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

# ============================================
# AIRPORT COORDINATES
# ============================================

# Top 50 US airports with lat/lon
AIRPORT_COORDS = {
    'ATL': (33.6407,  -84.4277,  'Atlanta Hartsfield'),
    'ORD': (41.9742,  -87.9073,  'Chicago O\'Hare'),
    'DFW': (32.8998,  -97.0403,  'Dallas/Fort Worth'),
    'DEN': (39.8561,  -104.6737, 'Denver International'),
    'LAX': (33.9425,  -118.4081, 'Los Angeles Intl'),
    'CLT': (35.2140,  -80.9431,  'Charlotte Douglas'),
    'LAS': (36.0840,  -115.1537, 'Las Vegas Harry Reid'),
    'PHX': (33.4373,  -112.0078, 'Phoenix Sky Harbor'),
    'MCO': (28.4294,  -81.3089,  'Orlando Intl'),
    'SEA': (47.4502,  -122.3088, 'Seattle-Tacoma'),
    'JFK': (40.6413,  -73.7781,  'New York JFK'),
    'SFO': (37.6213,  -122.3790, 'San Francisco Intl'),
    'EWR': (40.6925,  -74.1687,  'Newark Liberty'),
    'BOS': (42.3656,  -71.0096,  'Boston Logan'),
    'MSP': (44.8848,  -93.2223,  'Minneapolis-St Paul'),
    'DTW': (42.2162,  -83.3554,  'Detroit Metro'),
    'FLL': (26.0742,  -80.1506,  'Fort Lauderdale'),
    'PHL': (39.8719,  -75.2411,  'Philadelphia Intl'),
    'LGA': (40.7772,  -73.8726,  'New York LaGuardia'),
    'BWI': (39.1754,  -76.6683,  'Baltimore/Washington'),
    'SLC': (40.7884,  -111.9778, 'Salt Lake City'),
    'MDW': (41.7868,  -87.7522,  'Chicago Midway'),
    'IAH': (29.9902,  -95.3368,  'Houston Intercontinental'),
    'HOU': (29.6454,  -95.2789,  'Houston Hobby'),
    'DCA': (38.8521,  -77.0377,  'Washington Reagan'),
    'IAD': (38.9531,  -77.4565,  'Washington Dulles'),
    'MIA': (25.7959,  -80.2870,  'Miami Intl'),
    'TPA': (27.9755,  -82.5332,  'Tampa Intl'),
    'SAN': (32.7338,  -117.1933, 'San Diego Intl'),
    'BNA': (36.1245,  -86.6782,  'Nashville Intl'),
    'AUS': (30.1975,  -97.6664,  'Austin-Bergstrom'),
    'DAL': (32.8471,  -96.8517,  'Dallas Love Field'),
    'STL': (38.7487,  -90.3700,  'St. Louis Lambert'),
    'MSY': (29.9934,  -90.2580,  'New Orleans'),
    'RDU': (35.8776,  -78.7875,  'Raleigh-Durham'),
    'SMF': (38.6954,  -121.5908, 'Sacramento Intl'),
    'SJC': (37.3626,  -121.9290, 'San Jose Intl'),
    'PDX': (45.5887,  -122.5975, 'Portland Intl'),
    'MCI': (39.2976,  -94.7139,  'Kansas City Intl'),
    'CLE': (41.4117,  -81.8498,  'Cleveland Hopkins'),
    'PIT': (40.4915,  -80.2329,  'Pittsburgh Intl'),
    'IND': (39.7173,  -86.2944,  'Indianapolis Intl'),
    'CMH': (39.9980,  -82.8919,  'Columbus Intl'),
    'OAK': (37.7213,  -122.2208, 'Oakland Intl'),
    'MEM': (35.0424,  -89.9767,  'Memphis Intl'),
    'OMA': (41.3032,  -95.8941,  'Omaha Eppley'),
    'ABQ': (35.0402,  -106.6090, 'Albuquerque Intl'),
    'JAX': (30.4941,  -81.6879,  'Jacksonville Intl'),
    'BUF': (42.9405,  -78.7322,  'Buffalo Niagara'),
    'HNL': (21.3187,  -157.9225, 'Honolulu Intl'),
}

# ============================================
# ROUTE OPTIMIZER CLASS
# ============================================

class RouteOptimizer:
    """
    Analyze flight routes for:
    - Delay performance
    - Emission efficiency
    - Distance vs great circle deviation
    - Optimal airline per route
    """

    def __init__(self):
        self.airport_coords = AIRPORT_COORDS
        self.routes_df      = pd.DataFrame()
        self.route_stats    = pd.DataFrame()

    def get_coordinates(self, iata_code):
        """Return (lat, lon) for airport code, or None if unknown"""
        entry = self.airport_coords.get(iata_code)
        if entry:
            return entry[0], entry[1]
        return None, None

    def great_circle_km(self, origin, dest):
        """Calculate great circle distance between two IATA codes"""
        if not GEOPY_AVAILABLE:
            return None
        lat1, lon1 = self.get_coordinates(origin)
        lat2, lon2 = self.get_coordinates(dest)
        if None in (lat1, lon1, lat2, lon2):
            return None
        try:
            return round(geodesic((lat1, lon1), (lat2, lon2)).kilometers, 1)
        except Exception:
            return None

    def load_flight_data(self, sample_size=500_000):
        """Load processed flight data in chunks"""
        data_path = processed_dir / 'flights_combined.csv'
        if not data_path.exists():
            print(f"❌ File not found: {data_path}")
            print("   Run clean_flights.py first!")
            return False

        size_mb = data_path.stat().st_size / (1024 * 1024)
        print(f"   Loading {data_path.name} ({size_mb:.0f} MB) in chunks...")

        needed_cols = [
            'FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST',
            'ARR_DELAY', 'DEP_DELAY', 'is_delayed',
            'DISTANCE', 'distance_category',
            'CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY',
            'LATE_AIRCRAFT_DELAY',
        ]

        chunks = []
        total  = 0
        for chunk in pd.read_csv(
            data_path,
            low_memory=False,
            chunksize=500_000,
            on_bad_lines='skip'
        ):
            available = [c for c in needed_cols if c in chunk.columns]
            chunks.append(chunk[available])
            total += len(chunk)
            print(f"   Chunk loaded: {total:,} rows...")

        df = pd.concat(chunks, ignore_index=True)
        del chunks

        # Filter to known airports only
        known = set(self.airport_coords.keys())
        df = df[df['ORIGIN'].isin(known) & df['DEST'].isin(known)]

        # Sample
        if sample_size and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42)

        self.routes_df = df
        print(f"✅ Loaded {len(df):,} flights between known airports")
        return True

    def compute_route_stats(self):
        """Aggregate stats per route (ORIGIN-DEST-CARRIER)"""
        print("\nComputing route statistics...")

        df = self.routes_df.copy()

        # ── Per route stats ────────────────────────────────────
        route_agg = df.groupby(['ORIGIN', 'DEST', 'OP_CARRIER']).agg(
            flight_count      = ('is_delayed',   'count'),
            delay_rate        = ('is_delayed',   'mean'),
            avg_arr_delay     = ('ARR_DELAY',    'mean'),
            avg_dep_delay     = ('DEP_DELAY',    'mean'),
            avg_distance_km   = ('DISTANCE',     'mean'),
        ).reset_index()

        # Remove routes with too few flights (< 10)
        route_agg = route_agg[route_agg['flight_count'] >= 10]

        # ── Add great circle distance ──────────────────────────
        route_agg['gc_distance_km'] = route_agg.apply(
            lambda r: self.great_circle_km(r['ORIGIN'], r['DEST']),
            axis=1
        )

        # ── Route efficiency ───────────────────────────────────
        # How close actual distance is to theoretical minimum
        route_agg['route_efficiency'] = (
            route_agg['gc_distance_km'] /
            route_agg['avg_distance_km'].replace(0, np.nan)
        ).clip(0, 1).round(4)

        route_agg['excess_km'] = (
            route_agg['avg_distance_km'] - route_agg['gc_distance_km']
        ).clip(lower=0).round(1)

        # ── CO2 estimate per passenger ─────────────────────────
        # ICAO factor 0.092 kg CO2/km (long-haul average)
        route_agg['co2_per_pax_kg'] = (
            route_agg['avg_distance_km'] * 0.092
        ).round(2)

        route_agg['excess_co2_kg'] = (
            route_agg['excess_km'] * 0.092
        ).round(2)

        # ── Add airport coordinates for globe ──────────────────
        for prefix, col in [('origin', 'ORIGIN'), ('dest', 'DEST')]:
            route_agg[f'{prefix}_lat'] = route_agg[col].map(
                lambda x: self.airport_coords.get(x, (None,))[0]
            )
            route_agg[f'{prefix}_lon'] = route_agg[col].map(
                lambda x: self.airport_coords.get(x, (None, None))[1]
            )
            route_agg[f'{prefix}_name'] = route_agg[col].map(
                lambda x: self.airport_coords.get(x, (None, None, x))[2]
            )

        # Drop routes where coordinates are missing
        route_agg = route_agg.dropna(
            subset=['origin_lat', 'origin_lon', 'dest_lat', 'dest_lon']
        )

        route_agg['delay_rate']    = route_agg['delay_rate'].round(4)
        route_agg['avg_arr_delay'] = route_agg['avg_arr_delay'].round(1)
        route_agg['route_efficiency'] = route_agg['route_efficiency'].fillna(1.0)

        self.route_stats = route_agg.reset_index(drop=True)

        print(f"✅ Computed stats for {len(self.route_stats):,} routes")
        return self

    def find_optimal_airline_per_route(self):
        """For each ORIGIN-DEST pair, find the best airline"""
        print("\nFinding optimal airline per route...")

        best_routes = []
        for (origin, dest), group in self.route_stats.groupby(['ORIGIN', 'DEST']):
            if len(group) == 0:
                continue

            # Best for delay performance (lowest delay rate)
            best_delay = group.nsmallest(1, 'delay_rate').iloc[0]
            # Best for emissions (lowest co2 per pax = shortest distance)
            best_co2   = group.nsmallest(1, 'co2_per_pax_kg').iloc[0]

            best_routes.append({
                'ORIGIN':             origin,
                'DEST':               dest,
                'origin_name':        best_delay['origin_name'],
                'dest_name':          best_delay['dest_name'],
                'origin_lat':         best_delay['origin_lat'],
                'origin_lon':         best_delay['origin_lon'],
                'dest_lat':           best_delay['dest_lat'],
                'dest_lon':           best_delay['dest_lon'],
                'gc_distance_km':     best_delay['gc_distance_km'],
                'best_delay_airline': best_delay['OP_CARRIER'],
                'best_delay_rate':    best_delay['delay_rate'],
                'best_co2_airline':   best_co2['OP_CARRIER'],
                'best_co2_per_pax':   best_co2['co2_per_pax_kg'],
                'airlines_on_route':  group['OP_CARRIER'].nunique(),
                'total_flights':      int(group['flight_count'].sum()),
                'avg_route_delay':    group['delay_rate'].mean().round(4),
            })

        self.optimal_routes = pd.DataFrame(best_routes)
        print(f"✅ Found optimal airlines for {len(self.optimal_routes):,} routes")
        return self

    def compute_airport_hub_stats(self):
        """Compute per-airport summary for globe node sizing"""
        print("\nComputing airport hub statistics...")

        df = self.routes_df.copy()

        # Combine origin + dest counts
        origin_stats = df.groupby('ORIGIN').agg(
            departures    = ('FL_DATE', 'count'),
            origin_delays = ('is_delayed', 'mean'),
        ).rename(columns={'ORIGIN': 'airport'})

        dest_stats = df.groupby('DEST').agg(
            arrivals     = ('FL_DATE', 'count'),
            dest_delays  = ('is_delayed', 'mean'),
        ).rename(columns={'DEST': 'airport'})

        hub_stats = origin_stats.join(dest_stats, how='outer').fillna(0)
        hub_stats['total_flights'] = hub_stats['departures'] + hub_stats['arrivals']
        hub_stats['avg_delay_rate'] = (
            (hub_stats['origin_delays'] + hub_stats['dest_delays']) / 2
        ).round(4)

        # Add coordinates and names
        hub_stats['lat']  = hub_stats.index.map(
            lambda x: self.airport_coords.get(x, (None,))[0]
        )
        hub_stats['lon']  = hub_stats.index.map(
            lambda x: self.airport_coords.get(x, (None, None))[1]
        )
        hub_stats['name'] = hub_stats.index.map(
            lambda x: self.airport_coords.get(x, (None, None, x))[2]
        )

        hub_stats = hub_stats.dropna(subset=['lat', 'lon'])
        # FIXED: index is named 'ORIGIN' after groupby - rename before reset
        hub_stats = hub_stats.reset_index().rename(columns={'ORIGIN': 'iata'})

        self.hub_stats = hub_stats
        print(f"✅ Computed hub stats for {len(hub_stats)} airports")
        return self

    def save_results(self):
        """Save all results to CSV + JSON for dashboard consumption"""
        print("\nSaving results...")

        # ── Route stats CSV ───────────────────────────────────
        route_path = processed_dir / 'route_stats.csv'
        self.route_stats.to_csv(route_path, index=False)
        print(f"✅ Route stats → {route_path}")

        # ── Optimal routes CSV ────────────────────────────────
        optimal_path = processed_dir / 'optimal_routes.csv'
        self.optimal_routes.to_csv(optimal_path, index=False)
        print(f"✅ Optimal routes → {optimal_path}")

        # ── Hub stats CSV ─────────────────────────────────────
        hub_path = processed_dir / 'airport_hub_stats.csv'
        self.hub_stats.to_csv(hub_path, index=False)
        print(f"✅ Hub stats → {hub_path}")

        # ── Globe JSON (for Dash/Plotly globe) ────────────────
        # Nodes = airports
        nodes = [
            {
                'iata':          row['iata'],
                'name':          row['name'],
                'lat':           row['lat'],
                'lon':           row['lon'],
                'total_flights': int(row['total_flights']),
                'avg_delay':     round(float(row['avg_delay_rate']) * 100, 1),
            }
            for _, row in self.hub_stats.iterrows()
        ]

        # Arcs = top 200 busiest routes for the globe
        top_routes = self.optimal_routes.nlargest(200, 'total_flights')
        arcs = [
            {
                'origin':      row['ORIGIN'],
                'dest':        row['DEST'],
                'origin_lat':  row['origin_lat'],
                'origin_lon':  row['origin_lon'],
                'dest_lat':    row['dest_lat'],
                'dest_lon':    row['dest_lon'],
                'delay_rate':  round(float(row['avg_route_delay']) * 100, 1),
                'flights':     int(row['total_flights']),
                'gc_km':       row['gc_distance_km'],
                'best_airline': row['best_delay_airline'],
            }
            for _, row in top_routes.iterrows()
        ]

        globe_data = {'nodes': nodes, 'arcs': arcs}
        globe_path = processed_dir / 'globe_data.json'
        with open(globe_path, 'w') as f:
            json.dump(globe_data, f)
        print(f"✅ Globe data JSON → {globe_path}")

        return self

    def print_insights(self):
        """Print key findings"""
        print("\n" + "="*60)
        print("KEY FINDINGS - ROUTE OPTIMIZATION")
        print("="*60)

        if not self.route_stats.empty:
            worst = self.route_stats.nlargest(5, 'delay_rate')
            best  = self.route_stats.nsmallest(5, 'delay_rate')
            ineff = self.route_stats.nlargest(5, 'excess_km')

            print("\n🛫 TOP 5 WORST ROUTES (Delay Rate):")
            print("-"*60)
            for _, r in worst.iterrows():
                print(f"  {r['ORIGIN']}→{r['DEST']} | {r['OP_CARRIER']} | "
                      f"{r['delay_rate']*100:.1f}% delayed | "
                      f"{r['flight_count']} flights")

            print("\n✅ TOP 5 BEST ROUTES (Delay Rate):")
            print("-"*60)
            for _, r in best.iterrows():
                print(f"  {r['ORIGIN']}→{r['DEST']} | {r['OP_CARRIER']} | "
                      f"{r['delay_rate']*100:.1f}% delayed | "
                      f"{r['flight_count']} flights")

            if GEOPY_AVAILABLE:
                print("\n🌍 TOP 5 MOST INEFFICIENT ROUTES (Excess KM vs Great Circle):")
                print("-"*60)
                for _, r in ineff.iterrows():
                    print(f"  {r['ORIGIN']}→{r['DEST']} | {r['OP_CARRIER']} | "
                          f"+{r['excess_km']:.0f} km extra | "
                          f"+{r['excess_co2_kg']:.1f} kg CO2/pax")

        if hasattr(self, 'hub_stats') and not self.hub_stats.empty:
            busiest = self.hub_stats.nlargest(5, 'total_flights')
            print("\n🏙️  TOP 5 BUSIEST HUBS:")
            print("-"*60)
            for _, r in busiest.iterrows():
                print(f"  {r['iata']:4s} | {r['name']:30s} | "
                      f"{int(r['total_flights']):,} flights | "
                      f"{r['avg_delay_rate']*100:.1f}% delay rate")

        print("\n📁 OUTPUT FILES:")
        print(f"   {processed_dir / 'route_stats.csv'}")
        print(f"   {processed_dir / 'optimal_routes.csv'}")
        print(f"   {processed_dir / 'airport_hub_stats.csv'}")
        print(f"   {processed_dir / 'globe_data.json'}")


# ============================================
# MAIN
# ============================================

def main():
    print("="*60)
    print("ROUTE OPTIMIZATION - WEEK 8/9")
    print("="*60)

    optimizer = RouteOptimizer()

    print("\n1. Loading flight data...")
    if not optimizer.load_flight_data(sample_size=500_000):
        return

    print("\n2. Computing route statistics...")
    optimizer.compute_route_stats()

    print("\n3. Finding optimal airline per route...")
    optimizer.find_optimal_airline_per_route()

    print("\n4. Computing airport hub statistics...")
    optimizer.compute_airport_hub_stats()

    print("\n5. Saving all results...")
    optimizer.save_results()

    optimizer.print_insights()

    print("\n" + "="*60)
    print("✅ ROUTE OPTIMIZATION COMPLETE!")
    print("="*60)
    print("""
Next: Run dashboard/app.py to see the 3D globe!
      The globe tab now shows:
      - Airport nodes (sized by traffic, colored by delay rate)
      - Flight arcs (colored by delay rate)
      - Best airline per route on hover
""")
    print("="*60)


if __name__ == "__main__":
    main()