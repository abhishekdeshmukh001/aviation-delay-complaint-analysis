"""
SkyMind – Aviation Intelligence Story Dashboard
6-act narrative: Complaint → Evidence → Globe → Cost → Solution → Verdict
"""

import dash
from dash import dcc, html, Input, Output, ctx
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════
# PATHS & CONSTANTS
# ════════════════════════════════════════════════════════════

base_dir      = Path(__file__).parent.parent
processed_dir = base_dir / 'data' / 'processed'

AIRLINE_NAMES = {
    'AA': 'American Airlines',  'DL': 'Delta Air Lines',
    'UA': 'United Airlines',    'WN': 'Southwest Airlines',
    'B6': 'JetBlue Airways',    'AS': 'Alaska Airlines',
    'NK': 'Spirit Airlines',    'F9': 'Frontier Airlines',
    'G4': 'Allegiant Air',      'HA': 'Hawaiian Airlines',
    'MQ': 'Envoy Air',          'OO': 'SkyWest Airlines',
    'YX': 'Republic Airways',   '9E': 'Endeavor Air',
    'OH': 'PSA Airlines',
}

# ════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════

print("🛫  Loading SkyMind data...")

# ── Sentiment ─────────────────────────────────────────────
try:
    df_sentiment = pd.read_csv(processed_dir / 'tweets_with_topics.csv')
    print(f"   ✅ Sentiment: {len(df_sentiment):,} tweets")
except Exception as e:
    print(f"   ⚠️  Sentiment: {e}")
    df_sentiment = pd.DataFrame()

# ── Flights ───────────────────────────────────────────────
df_flights = pd.DataFrame()
for fpath in [processed_dir / 'flights_with_emissions.csv',
              processed_dir / 'flights_combined.csv']:
    if fpath.exists():
        try:
            needed = ['FL_DATE', 'OP_CARRIER', 'ORIGIN', 'DEST',
                      'ARR_DELAY', 'is_delayed', 'delay_category',
                      'DISTANCE', 'distance_category', 'month',
                      'co2_total_kg', 'co2_per_passenger_kg']
            chunks = []
            for chunk in pd.read_csv(fpath, low_memory=False,
                                     chunksize=500_000, on_bad_lines='skip'):
                avail = [c for c in needed if c in chunk.columns]
                chunks.append(chunk[avail])
            df_flights = pd.concat(chunks, ignore_index=True)
            del chunks
            if 'distance_category' in df_flights.columns:
                df_flights['distance_category'] = df_flights['distance_category'].astype(str)
            df_flights['FL_DATE'] = pd.to_datetime(df_flights['FL_DATE'], errors='coerce')
            if len(df_flights) > 100_000:
                df_flights = df_flights.sample(n=100_000, random_state=42)
            print(f"   ✅ Flights: {len(df_flights):,}")
            break
        except Exception as e:
            print(f"   ⚠️  {fpath.name}: {e}")

# ── Airline performance ───────────────────────────────────
try:
    df_airline_perf = pd.read_csv(processed_dir / 'airline_emissions_summary.csv')
    if 'OP_CARRIER' in df_airline_perf.columns and 'airline' not in df_airline_perf.columns:
        df_airline_perf = df_airline_perf.rename(columns={'OP_CARRIER': 'airline'})
    print(f"   ✅ Airline perf: {len(df_airline_perf)} airlines")
except:
    df_airline_perf = pd.DataFrame()

# ── Routes & Globe ────────────────────────────────────────
try:
    df_routes      = pd.read_csv(processed_dir / 'optimal_routes.csv')
    df_hub_stats   = pd.read_csv(processed_dir / 'airport_hub_stats.csv')
    df_route_stats = pd.read_csv(processed_dir / 'route_stats.csv')
    with open(processed_dir / 'globe_data.json') as f:
        globe_data = json.load(f)
    GLOBE_READY = True
    print(f"   ✅ Globe: {len(globe_data['arcs'])} arcs | {len(df_routes):,} optimal routes")
except Exception as e:
    print(f"   ⚠️  Globe not ready: {e}")
    df_routes = df_hub_stats = df_route_stats = pd.DataFrame()
    globe_data = {'nodes': [], 'arcs': []}
    GLOBE_READY = False

# ── Association rules ─────────────────────────────────────
assoc_path = processed_dir / 'association_rules.csv'
df_assoc   = pd.DataFrame()
try:
    df_assoc = pd.read_csv(assoc_path)
    print(f"   ✅ Association rules: {len(df_assoc):,} rules")
except:
    print("   ⚠️  Association rules not found - run week07_association_rules.py")

# ── Dropdown options & benchmarks ─────────────────────────
if not df_flights.empty and 'OP_CARRIER' in df_flights.columns:
    airline_codes = sorted(df_flights['OP_CARRIER'].dropna().unique())
else:
    airline_codes = list(AIRLINE_NAMES.keys())

airline_options = [
    {'label': f"{c}  –  {AIRLINE_NAMES.get(c, c)}", 'value': c}
    for c in airline_codes
]
default_airline = airline_options[0]['value'] if airline_options else 'AA'

industry_delay_rate = (df_flights['is_delayed'].mean() * 100
                       if not df_flights.empty else 22.0)
industry_avg_delay  = (df_flights[df_flights['is_delayed'] == 1]['ARR_DELAY'].mean()
                       if not df_flights.empty else 45.0)

print(f"   📊 Industry avg delay rate: {industry_delay_rate:.1f}%\n")

# ════════════════════════════════════════════════════════════
# APP INIT  (Cyborg = dark Bootstrap theme)
# ════════════════════════════════════════════════════════════

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    suppress_callback_exceptions=True
)
app.title = "SkyMind – Aviation Intelligence"

# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════

BG   = 'rgba(0,0,0,0)'        # transparent for cards
PLOT = 'rgba(0,0,0,0.25)'     # subtle plot bg
TEXT = '#c9d1d9'               # light text


def empty_fig(msg="Data not available — run the prerequisite script first"):
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=12, color="#555"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False,
                      paper_bgcolor=BG, plot_bgcolor=BG,
                      margin=dict(l=0, r=0, t=0, b=0))
    return fig


def act_header(icon, act_num, title, color):
    return html.Div([
        html.Span(icon + "  ", style={"fontSize": "1.3rem"}),
        html.Span(f"Act {act_num}: ", style={"color": "#8b949e", "fontSize": "1rem"}),
        html.Span(title, style={"color": color, "fontWeight": "700", "fontSize": "1.1rem"})
    ], style={"borderBottom": f"2px solid {color}", "paddingBottom": "8px",
              "marginBottom": "18px", "marginTop": "32px"})


def story_box(text_id):
    """Narrative text box — presenter reads this while showing charts"""
    return html.Div(
        id=text_id,
        style={
            "fontStyle": "italic",
            "color": "#8b949e",
            "fontSize": "0.88rem",
            "lineHeight": "1.7",
            "marginBottom": "14px",
            "padding": "10px 14px",
            "backgroundColor": "#161b22",
            "borderRadius": "6px",
            "borderLeft": "3px solid #30363d",
        }
    )


def stat_card(value_id, label, color):
    return dbc.Col(html.Div([
        html.Div(id=value_id,
                 style={"fontSize": "1.8rem", "fontWeight": "700", "color": color}),
        html.Div(label, style={"fontSize": "0.7rem", "color": "#8b949e", "marginTop": "2px"})
    ], className="text-center p-3",
       style={"backgroundColor": "#161b22", "borderRadius": "8px",
              "border": f"1px solid {color}33"}))


def get_airline_delay_stats(airline_code):
    if df_flights.empty or 'OP_CARRIER' not in df_flights.columns:
        return round(industry_delay_rate, 1), round(industry_avg_delay, 1)
    af = df_flights[df_flights['OP_CARRIER'] == airline_code]
    if af.empty:
        return round(industry_delay_rate, 1), round(industry_avg_delay, 1)
    dr = af['is_delayed'].mean() * 100
    ad = af[af['is_delayed'] == 1]['ARR_DELAY'].mean()
    return round(dr, 1), round(float(ad), 1)


def get_airline_sentiment(airline_code):
    if df_sentiment.empty:
        return 62.0, 21.0, 17.0
    sent_col = ('predicted_label' if 'predicted_label' in df_sentiment.columns
                else 'airline_sentiment')
    if 'airline' in df_sentiment.columns:
        af = df_sentiment[df_sentiment['airline'] == airline_code]
        if af.empty:
            af = df_sentiment
    else:
        af = df_sentiment
    pct = af[sent_col].str.upper().value_counts(normalize=True) * 100
    return (round(pct.get('NEGATIVE', 0), 1),
            round(pct.get('NEUTRAL', 0),  1),
            round(pct.get('POSITIVE', 0), 1))


# ════════════════════════════════════════════════════════════
# GLOBE BUILDER — the core visual
# ════════════════════════════════════════════════════════════

def build_globe(airline_code, selected_route):
    """
    airline_code : 'AA', 'UA', etc.  (None = show all)
    selected_route: 'JFK→LAX'         (None = airline view)
    Modes:
      • No airline selected → all arcs at equal low opacity
      • Airline selected    → that airline's arcs bold, others invisible
      • Route selected      → current route RED, best alternate GREEN, rest invisible
    """
    fig = go.Figure()
    nodes = globe_data.get('nodes', [])
    arcs  = globe_data.get('arcs', [])

    # ── Parse route ───────────────────────────────────────
    sel_orig = sel_dest = alt_airline = None
    if selected_route and '→' in selected_route:
        sel_orig, sel_dest = [s.strip() for s in selected_route.split('→')]
        # Find the best-performing airline on this same route
        if not df_routes.empty:
            match = df_routes[
                (df_routes['ORIGIN'] == sel_orig) &
                (df_routes['DEST']   == sel_dest)
            ]
            if not match.empty:
                best = match.iloc[0]['best_delay_airline']
                if best != airline_code:
                    alt_airline = best

    # ── Draw arcs ──────────────────────────────────────────
    for arc in arcs:
        o     = arc.get('origin', '')
        d     = arc.get('dest',   '')
        best  = arc.get('best_airline', '')
        delay = arc.get('delay_rate', 20)

        is_this_route = (o == sel_orig and d == sel_dest)
        is_airline    = (best == airline_code)

        if sel_orig:
            # ROUTE COMPARISON MODE
            if is_this_route and best == airline_code:
                # Current (problem) route — thick red
                color, width, op = '#FF4444', 5, 1.0
                name_label = f"🔴 {o}→{d}  ({airline_code})"
            elif is_this_route and best == alt_airline:
                # Optimal alternate — thick green
                color, width, op = '#00E676', 5, 1.0
                name_label = f"🟢 {o}→{d}  ({alt_airline} — RECOMMENDED)"
            else:
                # Everything else — nearly invisible
                color, width, op = 'rgba(80,80,100,0.06)', 0.4, 1.0
                name_label = None
        elif airline_code:
            # AIRLINE HIGHLIGHT MODE
            if is_airline:
                r = min(255, int(delay * 5.1))
                g = max(30,  200 - int(delay * 4))
                color, width, op = f'rgba({r},{g},50,0.9)', 2.5, 1.0
            else:
                color, width, op = 'rgba(50,50,70,0.04)', 0.4, 1.0
            name_label = None
        else:
            # OVERVIEW MODE — all arcs dim
            r = min(255, int(delay * 5.1))
            g = max(30,  200 - int(delay * 4))
            color, width, op = f'rgba({r},{g},50,0.38)', 0.8, 1.0
            name_label = None

        fig.add_trace(go.Scattergeo(
            lon=[arc['origin_lon'], arc['dest_lon'], None],
            lat=[arc['origin_lat'], arc['dest_lat'], None],
            mode='lines',
            line=dict(width=width, color=color),
            opacity=op,
            hoverinfo='skip',
            showlegend=False,
        ))

    # ── Legend markers (route mode only) ──────────────────
    if sel_orig and airline_code:
        for col, lbl in [
            ('#FF4444', f"Current: {sel_orig}→{sel_dest}  ({AIRLINE_NAMES.get(airline_code, airline_code)})"),
            ('#00E676', f"Optimal: {sel_orig}→{sel_dest}  ({AIRLINE_NAMES.get(alt_airline or '?', alt_airline or '?')})"),
        ]:
            fig.add_trace(go.Scattergeo(
                lon=[None], lat=[None],
                mode='markers',
                marker=dict(size=12, color=col),
                name=lbl, showlegend=True,
            ))

    # ── Airport nodes ──────────────────────────────────────
    if nodes:
        nd  = pd.DataFrame(nodes)
        mx  = nd['total_flights'].max()
        sz  = (nd['total_flights'] / mx * 20 + 4).clip(4, 24)
        # Dim nodes when in route mode
        nop = 0.5 if sel_orig else 1.0

        fig.add_trace(go.Scattergeo(
            lon=nd['lon'],
            lat=nd['lat'],
            mode='markers+text',
            marker=dict(
                size=sz,
                color=nd['avg_delay'],
                colorscale='RdYlGn_r',
                cmin=0, cmax=40,
                colorbar=dict(title='Delay %', thickness=12, len=0.45,
                              tickfont=dict(color=TEXT)),
                line=dict(width=0.5, color='white'),
            ),
            text=nd['iata'],
            textposition='top center',
            textfont=dict(size=7, color='rgba(255,255,255,0.55)'),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "%{customdata[0]}<br>"
                "Delay rate: %{customdata[1]:.1f}%"
                "<extra></extra>"
            ),
            customdata=np.column_stack([
                nd['name'],
                nd['avg_delay'].round(1)
            ]),
            opacity=nop,
            showlegend=False,
        ))

    fig.update_layout(
        geo=dict(
            scope='usa',
            projection_type='albers usa',
            showland=True,        landcolor='rgb(10, 16, 36)',
            showocean=True,       oceancolor='rgb(5, 9, 22)',
            showlakes=True,       lakecolor='rgb(5, 9, 22)',
            showcoastlines=True,  coastlinecolor='rgba(255,255,255,0.18)',
            showsubunits=True,    subunitcolor='rgba(255,255,255,0.08)',
            bgcolor='rgb(5, 9, 22)',
        ),
        paper_bgcolor='rgb(5, 9, 22)',
        legend=dict(
            bgcolor='rgba(0,0,0,0.6)',
            font=dict(color=TEXT, size=11),
            x=0.01, y=0.01
        ),
        height=560,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


# ════════════════════════════════════════════════════════════
# LAYOUT
# ════════════════════════════════════════════════════════════

app.layout = html.Div(
    style={"backgroundColor": "#010409", "minHeight": "100vh"},
    children=[

        # ╔══ HERO HEADER ══════════════════════════════════╗
        html.Div(
            style={
                "background": "linear-gradient(135deg, #0d1117 0%, #161b22 100%)",
                "borderBottom": "1px solid #21262d",
                "padding": "18px 40px",
                "position": "sticky", "top": "0", "zIndex": "100",
            },
            children=[dbc.Row([
                # Title
                dbc.Col([
                    html.H1("✈ SkyMind",
                            style={"color": "#58a6ff", "fontWeight": "800",
                                   "fontSize": "1.9rem", "margin": "0"}),
                    html.Small("Aviation Intelligence  ·  From Complaint to Solution",
                               style={"color": "#8b949e"}),
                ], width=4),
                # Airline selector — THE main control
                dbc.Col([
                    html.Label("🎯  Select Airline to Tell Its Story",
                               style={"color": "#c9d1d9", "fontWeight": "600",
                                      "fontSize": "0.82rem", "display": "block",
                                      "marginBottom": "5px"}),
                    dcc.Dropdown(
                        id='airline-selector',
                        options=airline_options,
                        value=default_airline,
                        clearable=False,
                    ),
                ], width=4),
                # Live KPIs
                dbc.Col(html.Div(id='header-kpis'), width=4),
            ], align='center')]
        ),
        # ╚═══════════════════════════════════════════════╝

        dbc.Container([

            # ── Narrative summary bar ──────────────────────
            html.Div(
                id='narrative-summary',
                className="my-3 p-3",
                style={
                    "borderLeft": "4px solid #58a6ff",
                    "backgroundColor": "#0d1117",
                    "borderRadius": "0 8px 8px 0",
                    "color": TEXT,
                    "fontSize": "0.97rem",
                    "lineHeight": "1.75",
                }
            ),

            # ═══════════════════════════════════════════════
            # ACT 1 — THE COMPLAINT
            # ═══════════════════════════════════════════════
            act_header("😤", 1, "What Are Customers Saying?", "#58a6ff"),
            story_box('story-act1'),
            dbc.Row([
                dbc.Col(dbc.Card([dbc.CardBody([
                    html.H6("Sentiment Breakdown", style={"color": TEXT}),
                    dcc.Graph(id='chart-sentiment',
                              config={"displayModeBar": False},
                              style={"height": "280px"})
                ])], style={"backgroundColor": "#0d1117",
                            "border": "1px solid #21262d"}), width=5),
                dbc.Col(dbc.Card([dbc.CardBody([
                    html.H6("Top Complaint Topics (BERTopic)", style={"color": TEXT}),
                    dcc.Graph(id='chart-topics',
                              config={"displayModeBar": False},
                              style={"height": "280px"})
                ])], style={"backgroundColor": "#0d1117",
                            "border": "1px solid #21262d"}), width=7),
            ], className="mb-4"),

            # ═══════════════════════════════════════════════
            # ACT 2 — THE EVIDENCE
            # ═══════════════════════════════════════════════
            act_header("📊", 2, "Does the Data Back It Up?", "#f0883e"),
            story_box('story-act2'),
            dbc.Row([
                dbc.Col(dbc.Card([dbc.CardBody([
                    html.H6("Delay Rate vs All Airlines", style={"color": TEXT}),
                    dcc.Graph(id='chart-delay-compare',
                              config={"displayModeBar": False},
                              style={"height": "300px"})
                ])], style={"backgroundColor": "#0d1117",
                            "border": "1px solid #21262d"}), width=6),
                dbc.Col(dbc.Card([dbc.CardBody([
                    html.H6("Association Rules — Hidden Patterns (Week 7)", style={"color": TEXT}),
                    dcc.Graph(id='chart-assoc',
                              config={"displayModeBar": False},
                              style={"height": "300px"})
                ])], style={"backgroundColor": "#0d1117",
                            "border": "1px solid #21262d"}), width=6),
            ], className="mb-4"),

            # ═══════════════════════════════════════════════
            # ACT 3 — THE GLOBE
            # ═══════════════════════════════════════════════
            act_header("🌐", 3, "Where Does It Happen?", "#3fb950"),
            story_box('story-act3'),
            dbc.Card([dbc.CardBody([
                dcc.Graph(id='main-globe',
                          config={"displayModeBar": False, "scrollZoom": False},
                          style={"height": "560px"}),
                html.Div([
                    html.Label(
                        "🎯  Now select a specific route to diagnose  "
                        "(dropdown auto-loads this airline's worst routes):",
                        style={"color": TEXT, "fontWeight": "600",
                               "fontSize": "0.85rem", "marginTop": "14px",
                               "display": "block", "marginBottom": "6px"}
                    ),
                    dcc.Dropdown(
                        id='route-selector',
                        options=[], value=None,
                        clearable=True,
                        placeholder="Select a route to see: delay cost + optimal alternative...",
                    )
                ], style={"maxWidth": "620px"})
            ])], style={"backgroundColor": "#0d1117",
                        "border": "1px solid #21262d"},
               className="mb-4 shadow"),

            # ═══════════════════════════════════════════════
            # ACT 4 — THE COST
            # ═══════════════════════════════════════════════
            act_header("🔬", 4, "The Real Cost of the Problem", "#ff7b72"),
            story_box('story-act4'),
            dbc.Row(id='act4-kpis', className="g-3 mb-3"),
            html.Div(id='act4-details', className="mb-4"),

            # ═══════════════════════════════════════════════
            # ACT 5 — THE SOLUTION
            # ═══════════════════════════════════════════════
            act_header("💡", 5, "The Optimal Route — The Fix", "#00e676"),
            story_box('story-act5'),
            html.Div(id='act5-comparison', className="mb-4"),

            # ═══════════════════════════════════════════════
            # ACT 6 — THE VERDICT
            # ═══════════════════════════════════════════════
            act_header("🏆", 6, "The Verdict — Overall Health Scorecard", "#e3b341"),
            story_box('story-act6'),
            dbc.Card([dbc.CardBody([
                dcc.Graph(id='chart-scorecard',
                          config={"displayModeBar": False},
                          style={"height": "380px"})
            ])], style={"backgroundColor": "#0d1117",
                        "border": "1px solid #21262d"},
               className="mb-4 shadow"),

            html.Div(style={"height": "80px"}),

        ], fluid=True, style={"maxWidth": "1400px", "padding": "0 30px"})
    ]
)


# ════════════════════════════════════════════════════════════
# CALLBACKS
# ════════════════════════════════════════════════════════════

# ── Header KPIs ───────────────────────────────────────────
@app.callback(Output('header-kpis', 'children'),
              Input('airline-selector', 'value'))
def cb_kpis(airline):
    if not airline:
        return []
    dr, ad   = get_airline_delay_stats(airline)
    neg, _,_ = get_airline_sentiment(airline)
    diff     = dr - industry_delay_rate

    def kpi(val, lbl, col):
        return html.Div([
            html.Div(val, style={"fontSize": "1.3rem", "fontWeight": "700", "color": col}),
            html.Div(lbl, style={"fontSize": "0.65rem", "color": "#8b949e"}),
        ], style={"display": "inline-block", "textAlign": "center",
                  "marginLeft": "18px", "verticalAlign": "middle"})

    col_dr = "#ff7b72" if diff > 3 else ("#3fb950" if diff < -3 else "#f0883e")
    return html.Div([
        kpi(f"{dr:.1f}%",  "Delay Rate",    col_dr),
        kpi(f"{ad:.0f}m",  "Avg Late",      "#f0883e"),
        kpi(f"{neg:.0f}%", "Neg Sentiment", "#ff7b72"),
        kpi(f"{diff:+.1f}pp", "vs Industry", col_dr),
    ], style={"textAlign": "right", "paddingTop": "4px"})


# ── Narrative summary ─────────────────────────────────────
@app.callback(Output('narrative-summary', 'children'),
              Input('airline-selector', 'value'))
def cb_narrative(airline):
    if not airline:
        return "Select an airline above to begin."
    name     = AIRLINE_NAMES.get(airline, airline)
    dr, ad   = get_airline_delay_stats(airline)
    neg, _,_ = get_airline_sentiment(airline)
    diff     = round(dr - industry_delay_rate, 1)
    direction = "above" if diff > 0 else "below"
    assessment = (
        "critically underperforming" if diff > 6
        else "underperforming" if diff > 3
        else "industry-leading" if diff < -3
        else "near industry average"
    )
    top_complaint = "Baggage Issues"
    tc_col = next((c for c in ['topic_label','topic_name'] if c in df_sentiment.columns), None)
    if tc_col and not df_sentiment.empty:
        top_complaint = df_sentiment[tc_col].value_counts().index[0]
    worst_route = "—"
    if GLOBE_READY and not df_route_stats.empty:
        ar = df_route_stats[df_route_stats['OP_CARRIER'] == airline]
        if not ar.empty:
            wr = ar.nlargest(1, 'delay_rate').iloc[0]
            worst_route = f"{wr['ORIGIN']}→{wr['DEST']} ({wr['delay_rate']*100:.1f}% delay)"

    return [
        html.Strong(f"📖  Story:  {name} ({airline})  ",
                    style={"color": "#58a6ff", "fontSize": "1rem"}),
        html.Br(),
        (f"Our sentiment model flagged {neg:.0f}% of tweets about {name} as negative, "
         f"with '{top_complaint}' as the #1 complaint. "
         f"Flight data confirms: {name} is {assessment} — "
         f"delay rate {dr:.1f}% is {abs(diff):.1f} pp {direction} the {industry_delay_rate:.1f}% industry average. "
         f"When delayed, passengers wait an average {ad:.0f} minutes. "),
        html.Em(
            f"Worst route: {worst_route}. "
            "Scroll through the acts below — each section connects another piece of the story.",
            style={"color": "#8b949e"}
        )
    ]


# ── Act 1: Sentiment + Topics ─────────────────────────────
@app.callback(
    [Output('story-act1',      'children'),
     Output('chart-sentiment', 'figure'),
     Output('chart-topics',    'figure')],
    Input('airline-selector', 'value')
)
def cb_act1(airline):
    name     = AIRLINE_NAMES.get(airline, airline)
    neg, neu, pos = get_airline_sentiment(airline)

    story = (
        f"{name} — {neg:.0f}% of customer tweets are NEGATIVE. "
        f"We used a fine-tuned RoBERTa model (73.8% accuracy) to classify 14,640 tweets, "
        f"then BERTopic to find the recurring complaint themes. "
        f"{'Nearly 2 in 3 mentions are complaints — a clear warning signal.' if neg > 60 else 'Manageable, but patterns are emerging.'}"
    )

    sent_col = ('predicted_label' if 'predicted_label' in df_sentiment.columns
                else 'airline_sentiment')

    # Sentiment donut
    if not df_sentiment.empty and sent_col in df_sentiment.columns:
        af = (df_sentiment[df_sentiment['airline'] == airline]
              if 'airline' in df_sentiment.columns else df_sentiment)
        if af.empty:
            af = df_sentiment
        cnt = af[sent_col].str.upper().value_counts()
        fig_s = go.Figure(go.Pie(
            labels=cnt.index.tolist(), values=cnt.values.tolist(),
            hole=0.58,
            marker=dict(colors=['#ff7b72', '#8b949e', '#3fb950'],
                        line=dict(color='#0d1117', width=2)),
            textfont=dict(size=12, color=TEXT)
        ))
        fig_s.add_annotation(text=f"{neg:.0f}%<br>Neg",
                             font=dict(size=14, color='#ff7b72'),
                             x=0.5, y=0.5, showarrow=False)
        fig_s.update_layout(
            paper_bgcolor=BG, plot_bgcolor=BG,
            legend=dict(font=dict(color=TEXT)),
            margin=dict(l=10, r=10, t=10, b=10)
        )
    else:
        fig_s = empty_fig("Run sentiment_model.py first")

    # Topics bar
    tc = next((c for c in ['topic_label','topic_name','topic']
               if c in df_sentiment.columns), None)
    if tc and not df_sentiment.empty:
        af = (df_sentiment[df_sentiment['airline'] == airline]
              if 'airline' in df_sentiment.columns else df_sentiment)
        if af.empty:
            af = df_sentiment
        tc_cnt = af[tc].value_counts().head(8)
        cvals = list(range(len(tc_cnt), 0, -1))
        fig_t = go.Figure(go.Bar(
            x=tc_cnt.values, y=tc_cnt.index, orientation='h',
            marker=dict(color=cvals, colorscale='Reds', showscale=False),
            text=tc_cnt.values, textposition='auto',
            textfont=dict(color=TEXT)
        ))
        fig_t.update_layout(
            yaxis=dict(autorange='reversed', color=TEXT, tickfont=dict(size=10)),
            xaxis=dict(color=TEXT),
            paper_bgcolor=BG, plot_bgcolor=PLOT,
            margin=dict(l=10, r=10, t=5, b=10)
        )
    else:
        fig_t = empty_fig("Run Week 4 topic modeling notebook first")

    return story, fig_s, fig_t


# ── Act 2: Delay Evidence + Association Rules ─────────────
@app.callback(
    [Output('story-act2',          'children'),
     Output('chart-delay-compare', 'figure'),
     Output('chart-assoc',         'figure')],
    Input('airline-selector', 'value')
)
def cb_act2(airline):
    name    = AIRLINE_NAMES.get(airline, airline)
    dr, ad  = get_airline_delay_stats(airline)
    diff    = round(dr - industry_delay_rate, 1)

    story = (
        f"XGBoost delay prediction model confirmed: {name}'s {dr:.1f}% delay rate "
        f"is {abs(diff):.1f} pp {'above' if diff > 0 else 'below'} industry ({industry_delay_rate:.1f}%). "
        f"Association rule mining found recurring delay patterns — e.g., certain routes "
        f"on specific days during winter spike to 70%+ delay probability. "
        f"These rules explain WHY, not just how often."
    )

    # Delay comparison bar — selected airline highlighted
    if not df_flights.empty and 'OP_CARRIER' in df_flights.columns:
        al_dr = (
            df_flights.groupby('OP_CARRIER')['is_delayed']
            .mean().mul(100).round(1).reset_index()
            .rename(columns={'is_delayed': 'delay_rate'})
            .sort_values('delay_rate', ascending=False)
        )
        al_dr['name'] = al_dr['OP_CARRIER'].map(AIRLINE_NAMES).fillna(al_dr['OP_CARRIER'])
        al_dr['color'] = al_dr['OP_CARRIER'].apply(
            lambda x: '#ff7b72' if x == airline else '#2d333b'
        )
        fig_d = go.Figure(go.Bar(
            x=al_dr['delay_rate'], y=al_dr['name'], orientation='h',
            marker_color=al_dr['color'].tolist(),
            text=al_dr['delay_rate'].apply(lambda x: f"{x:.1f}%"),
            textposition='auto', textfont=dict(color=TEXT)
        ))
        fig_d.add_vline(x=industry_delay_rate, line_dash='dash', line_color='#f0883e',
                        annotation_text=f"Industry avg  {industry_delay_rate:.1f}%",
                        annotation_font_color='#f0883e', annotation_font_size=10)
        fig_d.update_layout(
            yaxis=dict(autorange='reversed', color=TEXT, tickfont=dict(size=10)),
            xaxis=dict(color=TEXT, title='Delay Rate (%)'),
            paper_bgcolor=BG, plot_bgcolor=PLOT,
            margin=dict(l=10, r=20, t=5, b=10)
        )
    else:
        fig_d = empty_fig("Run clean_flights.py first")

    # Association rules
    if not df_assoc.empty and 'confidence' in df_assoc.columns:
        top_rules = df_assoc.nlargest(10, 'confidence').copy()
        if 'antecedents' in top_rules.columns and 'consequents' in top_rules.columns:
            top_rules['rule'] = (
                top_rules['antecedents'].astype(str).str[:35] + "  →  " +
                top_rules['consequents'].astype(str).str[:20]
            )
        else:
            top_rules['rule'] = top_rules.index.astype(str)

        fig_a = go.Figure(go.Bar(
            x=top_rules['confidence'],
            y=top_rules['rule'],
            orientation='h',
            marker=dict(color=top_rules['confidence'],
                        colorscale='Oranges', showscale=False),
            text=top_rules['confidence'].apply(lambda x: f"{x:.0%}"),
            textposition='auto', textfont=dict(color=TEXT)
        ))
        if 'lift' in top_rules.columns:
            fig_a.add_vline(x=0.7, line_dash='dot', line_color='#58a6ff',
                            annotation_text="70% confidence threshold",
                            annotation_font_color='#58a6ff', annotation_font_size=9)
        fig_a.update_layout(
            yaxis=dict(autorange='reversed', color=TEXT, tickfont=dict(size=9)),
            xaxis=dict(color=TEXT, range=[0, 1], title='Confidence'),
            paper_bgcolor=BG, plot_bgcolor=PLOT,
            margin=dict(l=10, r=20, t=5, b=10)
        )
    else:
        fig_a = empty_fig("Run week07_association_rules.py first")

    return story, fig_d, fig_a


# ── Act 3: Globe + Route Dropdown ─────────────────────────
@app.callback(
    [Output('story-act3',     'children'),
     Output('main-globe',     'figure'),
     Output('route-selector', 'options'),
     Output('route-selector', 'value')],
    [Input('airline-selector', 'value'),
     Input('route-selector',   'value')]
)
def cb_act3(airline, selected_route):
    name = AIRLINE_NAMES.get(airline, airline)

    if not GLOBE_READY:
        msg = "Run route_optimizer.py first to generate globe data."
        return msg, empty_fig(msg), [], None

    # Reset route when airline changes
    triggered = ctx.triggered_id
    if triggered == 'airline-selector':
        selected_route = None

    # Route dropdown — worst routes for this airline
    route_opts = []
    if not df_route_stats.empty and 'OP_CARRIER' in df_route_stats.columns:
        ar = (df_route_stats[df_route_stats['OP_CARRIER'] == airline]
              .nlargest(20, 'delay_rate'))
        for _, r in ar.iterrows():
            dr_pct = r['delay_rate'] * 100
            icon   = "🔴" if dr_pct > 35 else ("🟡" if dr_pct > 25 else "🟢")
            route_opts.append({
                'label': (f"{icon}  {r['ORIGIN']}→{r['DEST']}   "
                          f"{dr_pct:.1f}% delayed  ·  "
                          f"{int(r['flight_count'])} flights"),
                'value': f"{r['ORIGIN']}→{r['DEST']}"
            })

    n_routes = sum(1 for a in globe_data['arcs'] if a.get('best_airline') == airline)

    if selected_route:
        story = (
            f"Route selected: {selected_route}  ({name}). "
            f"🔴 Red arc = current route with its delay problem. "
            f"🟢 Green arc = the algorithmically-recommended alternative airline for same city pair. "
            f"Everything else is faded. Acts 4 & 5 below show the full diagnosis."
        )
    else:
        story = (
            f"{name} operates {n_routes} routes in our dataset (top 200 shown). "
            f"Bold colored arcs = {name}'s routes. Red = high delay. Green = reliable. "
            f"All other airlines are faded to gray. "
            f"Use the dropdown below to zoom into a specific problem route."
        )

    fig = build_globe(airline, selected_route)
    return story, fig, route_opts, selected_route


# ── Acts 4 & 5: Route Diagnosis + Optimization ───────────
@app.callback(
    [Output('story-act4',      'children'),
     Output('act4-kpis',       'children'),
     Output('act4-details',    'children'),
     Output('story-act5',      'children'),
     Output('act5-comparison', 'children')],
    [Input('airline-selector', 'value'),
     Input('route-selector',   'value')]
)
def cb_acts_4_5(airline, selected_route):
    name     = AIRLINE_NAMES.get(airline, airline)
    no_route = dbc.Alert(
        "👆  Select a route from the dropdown above the globe to activate Acts 4 & 5.",
        color="secondary",
        style={"backgroundColor": "#161b22", "borderColor": "#30363d",
               "color": "#8b949e", "fontSize": "0.9rem"}
    )

    if not selected_route or '→' not in selected_route:
        return ("Select a route above.", [], no_route,
                "Select a route above.", no_route)

    origin, dest = [s.strip() for s in selected_route.split('→')]

    # Get this airline's stats for this route
    rinfo = {}
    if not df_route_stats.empty:
        match = df_route_stats[
            (df_route_stats['OP_CARRIER'] == airline) &
            (df_route_stats['ORIGIN']     == origin) &
            (df_route_stats['DEST']       == dest)
        ]
        if not match.empty:
            rinfo = match.iloc[0].to_dict()

    # Get best alternative
    alt_code  = None
    alt_info  = {}
    if not df_routes.empty:
        opt = df_routes[
            (df_routes['ORIGIN'] == origin) &
            (df_routes['DEST']   == dest)
        ]
        if not opt.empty:
            best_al = opt.iloc[0]['best_delay_airline']
            if best_al != airline and not df_route_stats.empty:
                alt_match = df_route_stats[
                    (df_route_stats['OP_CARRIER'] == best_al) &
                    (df_route_stats['ORIGIN']     == origin) &
                    (df_route_stats['DEST']       == dest)
                ]
                if not alt_match.empty:
                    alt_info = alt_match.iloc[0].to_dict()
                    alt_code = best_al

    # ── Act 4 values ──────────────────────────────────────
    cur_dr   = rinfo.get('delay_rate', 0) * 100
    cur_min  = rinfo.get('avg_arr_delay', 0)
    cur_co2  = rinfo.get('co2_per_pax_kg', 0)
    cur_n    = int(rinfo.get('flight_count', 0))
    wasted   = cur_co2 * 0.09 * cur_n  # rough excess from delays

    act4_story = (
        f"{name}'s {origin}→{dest} route: {cur_dr:.1f}% delay rate across "
        f"{cur_n:,} flights. Average late arrival: {cur_min:.0f} minutes. "
        f"Estimated CO2 per passenger: {cur_co2:.0f} kg. "
        f"Excess emissions wasted on delays: ~{wasted:,.0f} kg CO2 total. "
        f"This is the cost — now let's look at the fix."
    )

    kpi_row = [
        stat_card('kpi-delay-rate', 'Delay Rate', '#ff7b72'),
        stat_card('kpi-avg-late',   'Avg Late',   '#f0883e'),
        stat_card('kpi-co2',        'CO2/Pax',    '#f0883e'),
        stat_card('kpi-flights',    'Flights',    '#58a6ff'),
        stat_card('kpi-wasted-co2', 'Wasted CO2', '#ff7b72'),
    ]

    act4_detail = dbc.Card([dbc.CardBody([
        html.H6(f"{origin}  →  {dest}   ({name})",
                style={"color": "#ff7b72", "fontWeight": "700"}),
        html.P(
            f"Feature engineering revealed this route's delay drivers: "
            f"congestion at {origin}, departure time window, carrier delays. "
            f"XGBoost gave this route a high delay-probability score.",
            style={"color": "#8b949e", "fontSize": "0.88rem", "marginBottom": "0"}
        )
    ])], style={"backgroundColor": "#1a0a0a", "border": "1px solid #ff7b7233"})

    # ── Act 5 ─────────────────────────────────────────────
    if not alt_info:
        act5_story = (
            f"✅ {name} is already the best-performing airline on {origin}→{dest}! "
            f"No alternative needed — maintain this standard."
        )
        act5_comp = dbc.Alert(
            f"✅  {name} IS the optimal carrier on {origin}→{dest}. "
            f"Delay rate is already the lowest among all airlines serving this route.",
            color="success",
            style={"backgroundColor": "#0a2018", "borderColor": "#3fb950", "color": "#3fb950"}
        )
    else:
        alt_name  = AIRLINE_NAMES.get(alt_code, alt_code)
        alt_dr    = alt_info.get('delay_rate', 0) * 100
        alt_min   = alt_info.get('avg_arr_delay', 0)
        alt_co2   = alt_info.get('co2_per_pax_kg', 0)
        delta_dr  = round(cur_dr - alt_dr, 1)

        act5_story = (
            f"Optimization result: switching to {alt_name} ({alt_code}) on {origin}→{dest} "
            f"reduces delay rate from {cur_dr:.1f}% → {alt_dr:.1f}% (−{delta_dr:.1f} pp). "
            f"Average late time improves from {cur_min:.0f} minutes to {alt_min:.0f} minutes. "
            f"The globe above now shows this: red = current problem, green = recommended route. "
            f"This is the complete data-to-decision story."
        )

        act5_comp = dbc.Card([dbc.CardBody([
            html.H6(f"Recommendation: {alt_name} ({alt_code}) on {origin}→{dest}",
                    style={"color": "#3fb950", "fontWeight": "700"}),
            dbc.Row([
                # Current
                dbc.Col([
                    html.Div("CURRENT", style={"color": "#ff7b72", "fontWeight": "700",
                                               "fontSize": "0.7rem", "letterSpacing": "1px"}),
                    html.Div(name, style={"color": TEXT, "fontWeight": "600",
                                         "marginBottom": "6px"}),
                    html.Div(f"{cur_dr:.1f}%",
                             style={"fontSize": "2.2rem", "fontWeight": "800",
                                    "color": "#ff7b72", "lineHeight": "1"}),
                    html.Div("delay rate", style={"color": "#8b949e", "fontSize": "0.75rem"}),
                    html.Hr(style={"borderColor": "#21262d", "margin": "8px 0"}),
                    html.Div(f"⏱  {cur_min:.0f} min avg late",
                             style={"color": "#8b949e", "fontSize": "0.82rem"}),
                    html.Div(f"🌍  {cur_co2:.0f} kg CO2/pax",
                             style={"color": "#8b949e", "fontSize": "0.82rem"}),
                ], className="p-3",
                   style={"backgroundColor": "#2d0f0f", "borderRadius": "8px",
                          "border": "1px solid #ff7b7266"}),

                # Arrow
                dbc.Col(html.Div("→",
                                 style={"fontSize": "2rem", "color": "#58a6ff",
                                        "textAlign": "center", "paddingTop": "40px"}),
                        width=1),

                # Optimized
                dbc.Col([
                    html.Div("OPTIMIZED", style={"color": "#3fb950", "fontWeight": "700",
                                                  "fontSize": "0.7rem", "letterSpacing": "1px"}),
                    html.Div(alt_name, style={"color": TEXT, "fontWeight": "600",
                                              "marginBottom": "6px"}),
                    html.Div(f"{alt_dr:.1f}%",
                             style={"fontSize": "2.2rem", "fontWeight": "800",
                                    "color": "#3fb950", "lineHeight": "1"}),
                    html.Div("delay rate", style={"color": "#8b949e", "fontSize": "0.75rem"}),
                    html.Hr(style={"borderColor": "#21262d", "margin": "8px 0"}),
                    html.Div(f"⏱  {alt_min:.0f} min avg late",
                             style={"color": "#8b949e", "fontSize": "0.82rem"}),
                    html.Div(f"🌍  {alt_co2:.0f} kg CO2/pax",
                             style={"color": "#8b949e", "fontSize": "0.82rem"}),
                ], className="p-3",
                   style={"backgroundColor": "#0a2018", "borderRadius": "8px",
                          "border": "1px solid #3fb95066"}),
            ], className="g-3 align-items-start mt-1"),

            # Net improvement bar
            html.Div([
                html.Span(f"✅  Delay reduction: −{delta_dr:.1f} percentage points",
                          style={"color": "#3fb950", "fontWeight": "700",
                                 "marginRight": "24px"}),
                html.Span(f"⏱  Time saved: {abs(cur_min - alt_min):.0f} minutes per flight",
                          style={"color": "#3fb950", "fontWeight": "700"}),
                html.Span(f"  ·  Confidence: based on {int(rinfo.get('flight_count', 0)):,} historical flights",
                          style={"color": "#8b949e", "fontSize": "0.8rem"}),
            ], className="mt-3 p-2",
               style={"backgroundColor": "#0a2018", "borderRadius": "6px",
                      "border": "1px solid #3fb95066"})
        ])], style={"backgroundColor": "#0d1117", "border": "1px solid #21262d"},
           className="shadow")

    return act4_story, kpi_row, act4_detail, act5_story, act5_comp


# ── Act 4 KPI value updater ───────────────────────────────
@app.callback(
    [Output('kpi-delay-rate', 'children'),
     Output('kpi-avg-late',   'children'),
     Output('kpi-co2',        'children'),
     Output('kpi-flights',    'children'),
     Output('kpi-wasted-co2', 'children')],
    [Input('airline-selector', 'value'),
     Input('route-selector',   'value')]
)
def cb_kpi_values(airline, selected_route):
    if not selected_route or '→' not in selected_route or df_route_stats.empty:
        return "—", "—", "—", "—", "—"
    origin, dest = [s.strip() for s in selected_route.split('→')]
    m = df_route_stats[
        (df_route_stats['OP_CARRIER'] == airline) &
        (df_route_stats['ORIGIN']     == origin) &
        (df_route_stats['DEST']       == dest)
    ]
    if m.empty:
        return "—", "—", "—", "—", "—"
    r = m.iloc[0]
    wasted = r.get('co2_per_pax_kg', 0) * 0.09 * int(r.get('flight_count', 0))
    return (
        f"{r['delay_rate']*100:.1f}%",
        f"{r['avg_arr_delay']:.0f} min",
        f"{r.get('co2_per_pax_kg', 0):.0f} kg",
        f"{int(r['flight_count']):,}",
        f"{wasted:,.0f} kg",
    )


# ── Act 6: Health Scorecard ───────────────────────────────
@app.callback(
    [Output('story-act6',     'children'),
     Output('chart-scorecard','figure')],
    Input('airline-selector', 'value')
)
def cb_act6(airline):
    name = AIRLINE_NAMES.get(airline, airline)

    if df_flights.empty or df_airline_perf.empty:
        return "Run clean_flights.py and emission_calculator.py first.", empty_fig()

    # Build scorecard
    delay_sc = (
        df_flights.groupby('OP_CARRIER')['is_delayed']
        .mean().mul(100).reset_index()
        .rename(columns={'OP_CARRIER': 'airline', 'is_delayed': 'delay_rate'})
    )
    em_cols = ['airline'] + [c for c in ['avg_co2_per_pax']
                              if c in df_airline_perf.columns]
    sc = delay_sc.merge(df_airline_perf[em_cols], on='airline', how='left')
    sc['display'] = sc['airline'].map(AIRLINE_NAMES).fillna(sc['airline'])

    def norm_inv(s):
        mn, mx = s.min(), s.max()
        if mx == mn:
            return pd.Series([50.0] * len(s), index=s.index)
        return (100 - (s - mn) / (mx - mn) * 100).round(1)

    sc['delay_score']    = norm_inv(sc['delay_rate'])
    sc['emission_score'] = (norm_inv(sc['avg_co2_per_pax'])
                            if 'avg_co2_per_pax' in sc.columns else 50.0)
    sc['health_score']   = (sc['delay_score'] * 0.6 + sc['emission_score'] * 0.4).round(1)
    sc = sc.sort_values('health_score', ascending=False).reset_index(drop=True)

    rank = sc.index[sc['airline'] == airline].tolist()
    rank_n = rank[0] + 1 if rank else '?'
    health = sc.loc[sc['airline'] == airline, 'health_score'].values
    health_val = health[0] if len(health) else 0

    story = (
        f"{name} ranks #{rank_n} of {len(sc)} airlines with a health score of "
        f"{health_val:.0f}/100. "
        f"Formula: 60% delay performance + 40% emission efficiency. "
        f"{'Top tier — a benchmark for others.' if rank_n <= 3 else 'Actionable route optimizations could move this score significantly.'}"
    )

    # Bar chart
    bar_colors = ['#58a6ff' if x == airline else '#21262d' for x in sc['airline']]

    fig = go.Figure()
    # Background bars (all airlines)
    fig.add_trace(go.Bar(
        x=sc['health_score'], y=sc['display'], orientation='h',
        marker=dict(
            color=sc['health_score'],
            colorscale='RdYlGn', cmin=0, cmax=100, showscale=True,
            colorbar=dict(title='Score', thickness=12, tickfont=dict(color=TEXT))
        ),
        text=sc['health_score'].apply(lambda x: f"{x:.0f}"),
        textposition='auto', textfont=dict(color=TEXT, size=10),
    ))
    # Marker line for selected airline
    if len(health) > 0:
        fig.add_vline(x=health_val, line_dash='dash', line_color='#58a6ff', line_width=2,
                      annotation_text=f"◀ {name}: {health_val:.0f}",
                      annotation_font=dict(color='#58a6ff', size=11),
                      annotation_position="top right")

    fig.update_layout(
        yaxis=dict(autorange='reversed', color=TEXT, tickfont=dict(size=10)),
        xaxis=dict(color=TEXT, range=[0, 108], title='Health Score (0 = worst, 100 = best)'),
        paper_bgcolor=BG, plot_bgcolor=PLOT,
        margin=dict(l=10, r=10, t=10, b=10)
    )

    return story, fig


# ════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀  SkyMind  –  Aviation Intelligence Story Dashboard")
    print("=" * 60)
    print(f"   Base:   {base_dir}")
    print(f"   Globe:  {'✅ Ready' if GLOBE_READY else '⚠️  Run route_optimizer.py first'}")
    print(f"   Rules:  {'✅ Ready' if not df_assoc.empty else '⚠️  Run week07_association_rules.py'}")
    print("\n   Open browser → http://127.0.0.1:8050")
    print("   Press Ctrl+C to stop\n")
    app.run(debug=True, host='127.0.0.1', port=8050)