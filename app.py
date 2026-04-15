"""
app.py — Flask API untuk DSS Dashboard
=======================================
Endpoints:
  GET  /                          → redirect ke dashboard
  GET  /api/dates                 → daftar tanggal tersedia
  POST /api/run                   → jalankan optimizer
  GET  /api/baseline/<date>       → data baseline 1 hari
  GET  /api/dc                    → info semua DC
"""

from flask import Flask, jsonify, request, send_from_directory
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from dss_optimizer_v2 import DSSPipeline, Evaluator, DataLoader
import sqlite3, pandas as pd, numpy as np

app     = Flask(__name__, static_folder='static', template_folder='templates')
DB_PATH = os.path.join(os.path.dirname(__file__), 'data.db')

# ── Cache pipeline (init sekali, bukan per request) ───────────────────────
_pipeline  = None
_evaluator = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = DSSPipeline(DB_PATH, alpha=0.6, beta=0.4)
    return _pipeline

def get_evaluator():
    global _evaluator
    if _evaluator is None:
        _evaluator = Evaluator(DB_PATH)
    return _evaluator


# ── Helper ────────────────────────────────────────────────────────────────
def _dc_info():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql("SELECT * FROM dc", conn)
    conn.close()
    return df.to_dict(orient='records')

def _safe(val):
    """Convert numpy types to Python native for JSON."""
    if isinstance(val, (np.integer,)):  return int(val)
    if isinstance(val, (np.floating,)): return float(val)
    if isinstance(val, np.ndarray):     return val.tolist()
    return val


# ── ROUTES ────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/assignment')
def assignment_page():
    return send_from_directory('templates', 'assignment.html')

@app.route('/routes')
def routes_page():
    return send_from_directory('templates', 'routes.html')


@app.route('/api/dc')
def api_dc():
    return jsonify(_dc_info())


@app.route('/api/dates')
def api_dates():
    conn  = sqlite3.connect(DB_PATH)
    dates = pd.read_sql(
        "SELECT DISTINCT delivery_date FROM orders ORDER BY delivery_date",
        conn
    )['delivery_date'].tolist()
    conn.close()
    return jsonify(dates)


@app.route('/api/run', methods=['POST'])
def api_run():
    """
    Body JSON: { "start_date": "2026-01-01", "horizon": 3, "alpha": 0.6, "beta": 0.4 }
    Returns: hasil optimasi lengkap + comparison vs baseline
    """
    body       = request.get_json(force=True)
    start_date = body.get('start_date', '2026-01-01')
    horizon    = int(body.get('horizon', 1))
    alpha      = float(body.get('alpha', 0.6))
    beta       = float(body.get('beta', 0.4))

    # Re-init pipeline jika bobot berubah
    pipeline  = DSSPipeline(DB_PATH, alpha=alpha, beta=beta)
    evaluator = get_evaluator()

    results    = pipeline.run(start_date, horizon, verbose=False)
    comparison = evaluator.compare(results)
    veh_report = evaluator.vehicle_utilization_report(results)

    # ── Build response ────────────────────────────────────────────────────
    days_out = []
    for date, res in results.items():
        if res.get('skipped'):
            continue

        # Stage 1 assignment table
        asgn = res['assignment'][['order_id','customer_id','dc_id',
                                   'dc_city','distance_to_dc','demand',
                                   'cust_lat','cust_lon']].copy()

        # Stage 2 routes per DC
        routes_out = {}
        for dc_id, s2 in res['s2_results'].items():
            routes_out[dc_id] = {
                'dc_city'      : s2['dc_city'],
                'n_routes'     : s2['n_routes'],
                'idle_vehicles': s2['idle_vehicles'],
                'total_dist_km': s2['total_dist_km'],
                'routes': [{
                    'vehicle_id'   : r['vehicle_id'],
                    'n_stops'      : r['n_stops'],
                    'total_load'   : r['total_load'],
                    'vehicle_cap'  : r['vehicle_cap'],
                    'load_pct'     : r['load_pct'],
                    'route_dist_km': r['route_dist_km'],
                    'order_ids'    : r['order_ids'],
                    'customer_ids' : r['customer_ids'],
                } for r in s2['routes']]
            }

        # Comparison row for this date
        comp_row = {}
        if not comparison.empty:
            row = comparison[comparison['date'] == date]
            if not row.empty:
                comp_row = {k: _safe(v) for k, v in row.iloc[0].to_dict().items()}

        days_out.append({
            'date'       : date,
            'n_orders'   : res['n_orders'],
            'total_demand': res['total_demand'],
            's1_metrics' : {k: _safe(v) for k, v in res['s1_metrics'].items()},
            'assignment' : asgn.to_dict(orient='records'),
            'routes'     : routes_out,
            'comparison' : comp_row,
            'solve_time' : res['solve_time_total'],
        })

    return jsonify({
        'status' : 'ok',
        'days'   : days_out,
        'dc_info': _dc_info(),
    })


@app.route('/api/baseline/<date>')
def api_baseline(date):
    """Kembalikan data baseline eksisting untuk satu tanggal."""
    conn     = sqlite3.connect(DB_PATH)
    baseline = pd.read_sql(f"""
        SELECT a.order_id, a.dc_id, a.distance_to_dc,
               a.nearest_distance, a.efficiency_ratio,
               a.demand, a.assignment_type,
               c.latitude AS cust_lat, c.longitude AS cust_lon,
               c.city AS cust_city, d.city AS dc_city
        FROM assignment_baseline a
        JOIN orders   o ON a.order_id   = o.order_id
        JOIN customer c ON a.customer_id = c.customer_id
        JOIN dc       d ON a.dc_id       = d.dc_id
        WHERE o.delivery_date = '{date}'
    """, conn)
    dc_df = pd.read_sql("SELECT * FROM dc", conn)
    conn.close()

    if baseline.empty:
        return jsonify({'date': date, 'records': [], 'metrics': {}})

    dc_load = baseline.groupby('dc_id')['demand'].sum().reset_index()
    dc_load = dc_load.merge(dc_df[['dc_id','capacity']], on='dc_id', how='left')
    dc_load['utilization'] = dc_load['demand'] / dc_load['capacity']

    utils   = dc_load['utilization'].values
    metrics = {
        'total_distance'  : round(float(baseline['distance_to_dc'].sum()), 2),
        'avg_efficiency'  : round(float(baseline['efficiency_ratio'].mean()), 3),
        'ineff_ratio'     : round(float((baseline['efficiency_ratio'] > 1.5).mean() * 100), 1),
        'wrong_assign_pct': round(float((baseline['assignment_type'] == 'wrong_far').mean() * 100), 1),
        'util_cv'         : round(float(utils.std() / utils.mean()), 4) if utils.mean() > 0 else 0,
        'util_per_dc'     : dc_load.set_index('dc_id')['utilization'].round(3).to_dict(),
        'overloaded_dc'   : dc_load[dc_load['utilization'] > 1.0]['dc_id'].tolist(),
    }

    return jsonify({
        'date'   : date,
        'records': baseline.to_dict(orient='records'),
        'metrics': metrics,
    })


if __name__ == '__main__':
    print("DSS Dashboard running at http://localhost:5000")
    app.run(debug=True, port=5000)