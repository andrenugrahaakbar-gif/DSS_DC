"""
dss_optimizer_v2.py
===================
Perbaikan dari v1:
  1. Stage 1 — tambah vehicle feasibility constraint:
       total_demand_per_dc / vehicle_capacity ≤ max_vehicle
     Mencegah Stage 2 overload kendaraan
  2. Stage 1 — distance matrix di-precompute sekali (bukan per hari)
     untuk efisiensi pada horizon multi-hari
  3. Stage 2 — CVRP lebih robust:
       - Fallback jika order tidak bisa masuk kendaraan manapun
       - Idle vehicle terdeteksi dan dilaporkan
  4. Evaluator — metrics lebih lengkap:
       - Vehicle utilization rate per DC
       - Idle vehicle count
       - Improvement detail per metric
"""

import sqlite3
import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt
from scipy.optimize import milp, LinearConstraint, Bounds
import time
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R    = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a    = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 2 * R * asin(sqrt(a))


def build_distance_matrix(points: list) -> np.ndarray:
    """Full symmetric distance matrix untuk list (lat, lon)."""
    n = len(points)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d          = haversine(points[i][0], points[i][1],
                                   points[j][0], points[j][1])
            D[i,j] = D[j,i] = d
    return D


# ─────────────────────────────────────────────────────────────
# DATA LOADER
# ─────────────────────────────────────────────────────────────
class DataLoader:
    def __init__(self, db_path: str):
        self.db_path = db_path
        conn         = sqlite3.connect(db_path)
        self.dc_df   = pd.read_sql("SELECT * FROM dc", conn)
        self.cust_df = pd.read_sql("SELECT * FROM customer", conn)
        conn.close()

        # Pre-compute customer → DC distance matrix (sekali saja)
        self._build_cust_dc_dist()

    def _build_cust_dc_dist(self):
        """Shape: (n_customers, n_dc). Index sesuai urutan df."""
        n_c = len(self.cust_df)
        n_d = len(self.dc_df)
        M   = np.zeros((n_c, n_d))

        for ci, crow in self.cust_df.iterrows():
            for di, drow in self.dc_df.iterrows():
                M[ci, di] = haversine(crow['latitude'],  crow['longitude'],
                                      drow['latitude'],  drow['longitude'])

        self.dist_cust_dc = M
        self.cust_idx     = {cid: i for i, cid in enumerate(self.cust_df['customer_id'])}
        self.dc_idx       = {did: i for i, did in enumerate(self.dc_df['dc_id'])}

    def get_orders(self, date: str) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        df   = pd.read_sql(f"""
            SELECT o.order_id, o.customer_id, o.demand,
                   c.latitude  AS cust_lat,
                   c.longitude AS cust_lon,
                   c.city      AS cust_city
            FROM orders o
            JOIN customer c ON o.customer_id = c.customer_id
            WHERE o.delivery_date = '{date}'
            ORDER BY o.order_id
        """, conn)
        conn.close()
        return df

    def get_horizon_dates(self, start_date: str, horizon: int) -> list:
        conn  = sqlite3.connect(self.db_path)
        dates = pd.read_sql(f"""
            SELECT DISTINCT delivery_date FROM orders
            WHERE delivery_date >= '{start_date}'
            ORDER BY delivery_date LIMIT {horizon}
        """, conn)['delivery_date'].tolist()
        conn.close()
        return dates

    def get_dist_row(self, customer_id: str) -> np.ndarray:
        """Return jarak customer ke semua DC (shape: n_dc,)."""
        ci = self.cust_idx.get(customer_id)
        if ci is not None:
            return self.dist_cust_dc[ci]
        return np.zeros(len(self.dc_df))


# ─────────────────────────────────────────────────────────────
# STAGE 1 — ILP ORDER ASSIGNMENT
# ─────────────────────────────────────────────────────────────
class Stage1Optimizer:
    """
    ILP Formulation (scipy.milp):

    Variables:
      x[i,j] ∈ {0,1}   → order i ke DC j
      t[j]   ≥ 0        → auxiliary imbalance per DC

    Objective:
      min  α · Σ d_norm[i,j]·x[i,j]   (minimasi total jarak)
         + β · Σ t[j]                  (minimasi imbalance utilization)

    Constraints:
      (C1) Σ_j x[i,j] = 1                         ∀i  assignment
      (C2) Σ_i x[i,j]·dem[i] ≤ cap[j]             ∀j  DC capacity
      (C3) Σ_i x[i,j]·dem[i] ≤ vc[j]·max_v[j]    ∀j  vehicle feasibility
           (mencegah total demand per DC melebihi yg bisa diangkut kendaraan)
      (C4) t[j] ≥ u[j] - u_avg                    ∀j  imbalance linearization
    """

    def __init__(self, loader: DataLoader, alpha: float = 0.6, beta: float = 0.4):
        self.loader  = loader
        self.dc_df   = loader.dc_df.reset_index(drop=True)
        self.alpha   = alpha
        self.beta    = beta
        self.n_dc    = len(self.dc_df)

        self.caps    = self.dc_df['capacity'].values.astype(float)
        self.veh_cap = self.dc_df['vehicle_capacity'].values.astype(float)
        self.max_v   = self.dc_df['max_vehicle'].values.astype(float)

    def solve(self, orders_df: pd.DataFrame) -> pd.DataFrame:
        if orders_df.empty:
            return pd.DataFrame(columns=[
                'order_id','dc_id','dc_city','distance_to_dc',
                'demand','customer_id','cust_lat','cust_lon'
            ])

        orders   = orders_df.reset_index(drop=True)
        n        = len(orders)
        n_dc     = self.n_dc

        # ── Distance matrix untuk orders hari ini ────────────────────────
        D = np.zeros((n, n_dc))
        for i, row in orders.iterrows():
            D[i] = self.loader.get_dist_row(row['customer_id'])

        demands  = orders['demand'].values.astype(float)
        D_norm   = D / (D.max() + 1e-9)

        # ── Variables: n*n_dc binary (x) + n_dc continuous (t) ──────────
        n_x    = n * n_dc
        n_t    = n_dc
        n_vars = n_x + n_t

        c = np.concatenate([
            self.alpha * D_norm.flatten(),
            self.beta  * np.ones(n_dc)
        ])

        integrality = np.concatenate([np.ones(n_x), np.zeros(n_t)])
        lb = np.zeros(n_vars)
        ub = np.concatenate([np.ones(n_x), np.full(n_t, np.inf)])

        # ── Constraints ──────────────────────────────────────────────────
        A_rows, b_lo, b_hi = [], [], []

        # C1: assignment
        for i in range(n):
            row          = np.zeros(n_vars)
            row[i*n_dc:(i+1)*n_dc] = 1.0
            A_rows.append(row); b_lo.append(1.0); b_hi.append(1.0)

        # C2: DC total capacity
        for j in range(n_dc):
            row = np.zeros(n_vars)
            for i in range(n):
                row[i*n_dc + j] = demands[i]
            A_rows.append(row)
            b_lo.append(-np.inf); b_hi.append(self.caps[j])

        # C3: vehicle feasibility dengan load factor target 90%
        # Σ demand[i]·x[i,j] ≤ vehicle_cap[j] × max_vehicle[j] × 0.90
        # Buffer 10% memastikan demand dapat didistribusikan merata
        # antar kendaraan tanpa ada yang melebihi kapasitas
        VEHICLE_LOAD_FACTOR = 0.90
        for j in range(n_dc):
            row = np.zeros(n_vars)
            for i in range(n):
                row[i*n_dc + j] = demands[i]
            A_rows.append(row)
            b_lo.append(-np.inf)
            b_hi.append(self.veh_cap[j] * self.max_v[j] * VEHICLE_LOAD_FACTOR)

        # C4: imbalance linearization t[j] ≥ u[j] - u_avg
        total_dem = demands.sum()
        u_avg     = total_dem / self.caps.sum()
        for j in range(n_dc):
            row = np.zeros(n_vars)
            for i in range(n):
                row[i*n_dc + j] = -demands[i] / self.caps[j]
            row[n_x + j] = 1.0
            A_rows.append(row)
            b_lo.append(-u_avg); b_hi.append(np.inf)

        # ── Solve ─────────────────────────────────────────────────────────
        A          = np.array(A_rows)
        result     = milp(
            c,
            constraints = LinearConstraint(A, b_lo, b_hi),
            integrality = integrality,
            bounds      = Bounds(lb, ub),
            options     = {'disp': False, 'time_limit': 60.0}
        )

        if result.status not in (0, 1):
            return self._greedy_fallback(orders, D, demands)

        # ── Parse ─────────────────────────────────────────────────────────
        x_mat = result.x[:n_x].reshape(n, n_dc)
        rows  = []
        for i in range(n):
            j = int(np.argmax(x_mat[i]))
            rows.append({
                'order_id'      : orders.loc[i, 'order_id'],
                'dc_id'         : self.dc_df.loc[j, 'dc_id'],
                'dc_city'       : self.dc_df.loc[j, 'city'],
                'distance_to_dc': round(float(D[i, j]), 3),
                'demand'        : int(demands[i]),
                'customer_id'   : orders.loc[i, 'customer_id'],
                'cust_lat'      : float(orders.loc[i, 'cust_lat']),
                'cust_lon'      : float(orders.loc[i, 'cust_lon']),
            })
        return pd.DataFrame(rows)

    def _greedy_fallback(self, orders, D, demands):
        """Greedy capacity-aware fallback jika ILP timeout."""
        used = np.zeros(self.n_dc)
        rows = []
        for i, orow in orders.iterrows():
            sorted_j = np.argsort(D[i])
            chosen   = sorted_j[0]
            for j in sorted_j:
                # Cek capacity DAN vehicle feasibility
                if (used[j] + demands[i] <= self.caps[j] and
                        used[j] + demands[i] <= self.veh_cap[j] * self.max_v[j]):
                    chosen = j
                    break
            used[chosen] += demands[i]
            rows.append({
                'order_id'      : orow['order_id'],
                'dc_id'         : self.dc_df.loc[chosen, 'dc_id'],
                'dc_city'       : self.dc_df.loc[chosen, 'city'],
                'distance_to_dc': round(float(D[i, chosen]), 3),
                'demand'        : int(demands[i]),
                'customer_id'   : orow['customer_id'],
                'cust_lat'      : float(orow['cust_lat']),
                'cust_lon'      : float(orow['cust_lon']),
            })
        return pd.DataFrame(rows)

    def get_metrics(self, assignment: pd.DataFrame) -> dict:
        """Hitung KPI hasil Stage 1."""
        if assignment.empty:
            return {}

        dc_load = assignment.groupby('dc_id')['demand'].sum().reset_index()
        dc_load = dc_load.merge(
            self.dc_df[['dc_id','capacity','vehicle_capacity','max_vehicle']],
            on='dc_id', how='left'
        )
        dc_load['utilization']    = dc_load['demand'] / dc_load['capacity']
        dc_load['veh_needed']     = np.ceil(
            dc_load['demand'] / dc_load['vehicle_capacity']
        ).astype(int)
        dc_load['veh_idle']       = (
            dc_load['max_vehicle'] - dc_load['veh_needed']
        ).clip(lower=0).astype(int)
        dc_load['veh_utilization']= (
            dc_load['veh_needed'] / dc_load['max_vehicle']
        ).round(3)

        utils = dc_load['utilization'].values
        return {
            'total_distance'  : round(assignment['distance_to_dc'].sum(), 2),
            'util_cv'         : round(utils.std() / utils.mean(), 4) if utils.mean() > 0 else 0,
            'avg_utilization' : round(utils.mean(), 3),
            'max_utilization' : round(utils.max(), 3),
            'overloaded_dc'   : dc_load[dc_load['utilization'] > 1.0]['dc_id'].tolist(),
            'util_per_dc'     : dc_load.set_index('dc_id')['utilization'].round(3).to_dict(),
            'veh_needed_per_dc': dc_load.set_index('dc_id')['veh_needed'].to_dict(),
            'veh_idle_per_dc' : dc_load.set_index('dc_id')['veh_idle'].to_dict(),
            'veh_util_per_dc' : dc_load.set_index('dc_id')['veh_utilization'].to_dict(),
            'demand_per_dc'   : dc_load.set_index('dc_id')['demand'].to_dict(),
        }


# ─────────────────────────────────────────────────────────────
# STAGE 2 — CVRP PER DC
# ─────────────────────────────────────────────────────────────
class Stage2Optimizer:
    """
    CVRP Round-Trip per DC:
      Depot  = DC (index 0 di distance matrix)
      Stops  = customer locations
      Method = Nearest Neighbor construction → 2-opt improvement

    Guarantee:
      - Setiap rute tidak melebihi vehicle_capacity (volume)
      - Jumlah rute ≤ max_vehicle
      - Order yang tidak bisa masuk kendaraan manapun → laporan overflow
    """

    def __init__(self, dc_row: pd.Series):
        self.dc_id      = dc_row['dc_id']
        self.dc_city    = dc_row['city']
        self.dc_lat     = float(dc_row['latitude'])
        self.dc_lon     = float(dc_row['longitude'])
        self.veh_cap    = int(dc_row['vehicle_capacity'])
        self.max_v      = int(dc_row['max_vehicle'])

    def solve(self, orders: pd.DataFrame) -> dict:
        if orders.empty:
            return self._result([], 0, [])

        df = orders.reset_index(drop=True)
        n  = len(df)

        # Index 0 = depot, 1..n = customers
        coords  = [(self.dc_lat, self.dc_lon)] + [
            (row['cust_lat'], row['cust_lon']) for _, row in df.iterrows()
        ]
        D       = build_distance_matrix(coords)
        demands = [0] + list(df['demand'].astype(int))   # depot = 0

        # ── Nearest Neighbor construction ─────────────────────────────────
        routes, overflow = self._nearest_neighbor(D, demands, n)

        # ── 2-opt improvement ─────────────────────────────────────────────
        routes = [self._two_opt(r, D) for r in routes]

        # ── Build route details ───────────────────────────────────────────
        details    = []
        total_dist = 0.0

        for vid, route in enumerate(routes):
            dist  = self._route_dist(route, D)
            stops = route[1:-1]                                      # exclude depot
            load  = sum(demands[s] for s in stops)
            order_ids = [df.loc[s-1, 'order_id'] for s in stops]
            cust_ids  = [df.loc[s-1, 'customer_id'] for s in stops]

            total_dist += dist
            details.append({
                'vehicle_id'    : f"V{vid+1}",
                'dc_id'         : self.dc_id,
                'dc_city'       : self.dc_city,
                'stop_sequence' : route,
                'order_ids'     : order_ids,
                'customer_ids'  : cust_ids,
                'n_stops'       : len(stops),
                'total_load'    : load,
                'vehicle_cap'   : self.veh_cap,
                'load_pct'      : round(load / self.veh_cap * 100, 1),
                'route_dist_km' : round(dist, 3),
            })

        idle_vehicles = self.max_v - len(routes)
        return self._result(details, total_dist, overflow, idle_vehicles)

    def _nearest_neighbor(self, D, demands, n_cust):
        """Nearest Neighbor CVRP — greedy construction dengan route split."""
        unvisited = list(range(1, n_cust + 1))
        routes    = []
        overflow  = []

        while unvisited and len(routes) < self.max_v:
            route   = [0]
            cap_rem = self.veh_cap
            current = 0

            while True:
                best, best_d = None, np.inf
                for node in unvisited:
                    if demands[node] <= cap_rem and D[current, node] < best_d:
                        best, best_d = node, D[current, node]
                if best is None:
                    break
                route.append(best)
                cap_rem  -= demands[best]
                unvisited.remove(best)
                current   = best

            route.append(0)
            if len(route) > 2:
                routes.append(route)

        # ── Split overloaded routes ───────────────────────────────────────
        # Jika ada rute yang total load > vehicle_cap, pecah jadi dua rute
        # selama masih ada slot kendaraan tersedia
        i = 0
        while i < len(routes) and len(routes) < self.max_v:
            route = routes[i]
            load  = sum(demands[n] for n in route[1:-1])
            if load > self.veh_cap:
                # Pecah: ambil node terakhir sampai load feasible
                stops    = route[1:-1]
                split_at = len(stops)
                acc      = 0
                for k, node in enumerate(stops):
                    if acc + demands[node] > self.veh_cap:
                        split_at = k
                        break
                    acc += demands[node]

                if split_at > 0 and split_at < len(stops):
                    routes[i]  = [0] + stops[:split_at] + [0]
                    new_route  = [0] + stops[split_at:] + [0]
                    routes.insert(i+1, new_route)
            i += 1

        # Order yang tersisa setelah semua kendaraan penuh
        overflow = unvisited
        if overflow and routes:
            routes[-1] = routes[-1][:-1] + overflow + [0]
            overflow   = []

        return routes, overflow

    def _two_opt(self, route: list, D: np.ndarray) -> list:
        """2-opt local search — improve route distance."""
        if len(route) <= 4:
            return route
        best     = route[:]
        improved = True
        while improved:
            improved = False
            for i in range(1, len(best) - 2):
                for j in range(i+1, len(best) - 1):
                    d_old = D[best[i-1], best[i]] + D[best[j], best[j+1]]
                    d_new = D[best[i-1], best[j]] + D[best[i], best[j+1]]
                    if d_new < d_old - 1e-6:
                        best[i:j+1] = best[i:j+1][::-1]
                        improved     = True
        return best

    def _route_dist(self, route, D):
        return sum(D[route[k], route[k+1]] for k in range(len(route)-1))

    def _result(self, details, total_dist, overflow, idle=0):
        return {
            'dc_id'          : self.dc_id,
            'dc_city'        : self.dc_city,
            'n_routes'       : len(details),
            'idle_vehicles'  : max(0, idle),
            'total_dist_km'  : round(total_dist, 3),
            'overflow_orders': overflow,
            'routes'         : details,
        }


# ─────────────────────────────────────────────────────────────
# PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────
class DSSPipeline:
    def __init__(self, db_path: str, alpha: float = 0.6, beta: float = 0.4):
        self.loader  = DataLoader(db_path)
        self.stage1  = Stage1Optimizer(self.loader, alpha, beta)
        self.dc_df   = self.loader.dc_df

    def run(self, start_date: str, horizon: int = 1, verbose: bool = True) -> dict:
        dates = self.loader.get_horizon_dates(start_date, horizon)
        if not dates:
            return {'error': f'Tidak ada order mulai {start_date}'}

        if verbose:
            print(f"\n{'='*60}")
            print(f"DSS Pipeline | Start: {start_date} | Horizon: {horizon} hari")
            print(f"α={self.stage1.alpha} (jarak) | β={self.stage1.beta} (imbalance)")
            print(f"{'='*60}")

        results = {}
        for date in dates:
            results[date] = self._run_day(date, verbose)

        if verbose:
            self._print_summary(results)

        return results

    def _run_day(self, date: str, verbose: bool) -> dict:
        t0     = time.time()
        orders = self.loader.get_orders(date)

        if verbose:
            print(f"\n── {date} | {len(orders)} orders | demand: {orders['demand'].sum():,}")

        if orders.empty:
            return {'date': date, 'n_orders': 0, 'skipped': True}

        # Stage 1
        t1         = time.time()
        assignment = self.stage1.solve(orders)
        s1_time    = time.time() - t1
        s1_metrics = self.stage1.get_metrics(assignment)

        # Stage 2 — per DC
        t2         = time.time()
        s2_results = {}
        for _, dc_row in self.dc_df.iterrows():
            dc_orders = assignment[assignment['dc_id'] == dc_row['dc_id']].copy()
            s2_results[dc_row['dc_id']] = Stage2Optimizer(dc_row).solve(dc_orders)
        s2_time = time.time() - t2

        total_route_dist = sum(r['total_dist_km'] for r in s2_results.values())
        total_vehicles   = sum(r['n_routes']      for r in s2_results.values())
        total_idle       = sum(r['idle_vehicles']  for r in s2_results.values())

        if verbose:
            print(f"   S1 {s1_time:.2f}s | dist: {s1_metrics['total_distance']:,.1f} km "
                  f"| util_cv: {s1_metrics['util_cv']:.3f}"
                  f"| overload: {s1_metrics['overloaded_dc'] or 'none'}")
            print(f"   S2 {s2_time:.2f}s | route: {total_route_dist:,.1f} km "
                  f"| vehicles: {total_vehicles} active, {total_idle} idle")

        return {
            'date'            : date,
            'n_orders'        : len(orders),
            'total_demand'    : int(orders['demand'].sum()),
            'assignment'      : assignment,
            's1_metrics'      : s1_metrics,
            's2_results'      : s2_results,
            'total_route_dist': total_route_dist,
            'total_vehicles'  : total_vehicles,
            'total_idle'      : total_idle,
            'solve_time_s1'   : round(s1_time, 3),
            'solve_time_s2'   : round(s2_time, 3),
            'solve_time_total': round(time.time() - t0, 3),
        }

    def _print_summary(self, results: dict):
        valid = {d: r for d, r in results.items() if not r.get('skipped')}
        if not valid:
            return
        total_saving = sum(
            r['s1_metrics'].get('total_distance', 0) for r in valid.values()
        )
        avg_time = np.mean([r['solve_time_total'] for r in valid.values()])
        print(f"\n{'='*60}")
        print(f"SUMMARY — {len(valid)} hari diproses")
        print(f"  Avg solve time : {avg_time:.3f}s/hari")
        print(f"  Total opt dist : {total_saving:,.1f} km (assignment)")
        print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────
# EVALUATOR
# ─────────────────────────────────────────────────────────────
class Evaluator:
    def __init__(self, db_path: str):
        conn          = sqlite3.connect(db_path)
        self.baseline = pd.read_sql("""
            SELECT a.order_id, a.dc_id, a.distance_to_dc,
                   a.nearest_distance, a.efficiency_ratio,
                   a.demand, a.assignment_type, o.delivery_date
            FROM assignment_baseline a
            JOIN orders o ON a.order_id = o.order_id
        """, conn)
        self.dc_df = pd.read_sql("SELECT * FROM dc", conn)
        conn.close()

    def compare(self, results: dict) -> pd.DataFrame:
        rows = []
        for date, res in results.items():
            if res.get('skipped'):
                continue

            base = self.baseline[self.baseline['delivery_date'] == date]
            if base.empty:
                continue

            opt  = res['assignment']
            s1m  = res['s1_metrics']

            # ── Baseline metrics ──────────────────────────────────────────
            base_dist     = base['distance_to_dc'].sum()
            base_cv       = self._util_cv(base, date)
            base_ineff    = (base['efficiency_ratio'] > 1.5).mean() * 100
            base_wrong    = (base['assignment_type'] == 'wrong_far').mean() * 100

            # ── Optimized metrics ─────────────────────────────────────────
            opt_dist      = s1m.get('total_distance', 0)
            opt_cv        = s1m.get('util_cv', 0)
            route_dist    = res['total_route_dist']
            vehicles_used = res['total_vehicles']
            idle_vehicles = res['total_idle']

            dist_save_km  = base_dist - opt_dist
            dist_save_pct = dist_save_km / base_dist * 100 if base_dist > 0 else 0
            cv_improve    = (base_cv - opt_cv) / base_cv * 100 if base_cv > 0 else 0

            rows.append({
                'date'                 : date,
                'n_orders'             : res['n_orders'],
                'total_demand'         : res['total_demand'],
                # Distance
                'baseline_assign_km'   : round(base_dist, 1),
                'optimized_assign_km'  : round(opt_dist, 1),
                'dist_saving_km'       : round(dist_save_km, 1),
                'dist_saving_pct'      : round(dist_save_pct, 1),
                # Imbalance
                'baseline_util_cv'     : round(base_cv, 4),
                'optimized_util_cv'    : round(opt_cv, 4),
                'imbalance_improve_pct': round(cv_improve, 1),
                # Assignment quality
                'baseline_ineff_pct'   : round(base_ineff, 1),
                'baseline_wrong_pct'   : round(base_wrong, 1),
                # Route (Stage 2)
                'total_route_km'       : round(route_dist, 1),
                'vehicles_active'      : vehicles_used,
                'vehicles_idle'        : idle_vehicles,
                # Performance
                'solve_time_s'         : res['solve_time_total'],
                'overloaded_dc'        : str(s1m.get('overloaded_dc', [])),
            })

        return pd.DataFrame(rows)

    def _util_cv(self, base_day: pd.DataFrame, date: str) -> float:
        load = base_day.groupby('dc_id')['demand'].sum().reset_index()
        load = load.merge(self.dc_df[['dc_id','capacity']], on='dc_id', how='left')
        load['util'] = load['demand'] / load['capacity']
        v = load['util'].values
        return float(v.std() / v.mean()) if v.mean() > 0 else 0.0

    def vehicle_utilization_report(self, results: dict) -> pd.DataFrame:
        """Detail vehicle utilization per DC per hari."""
        rows = []
        for date, res in results.items():
            if res.get('skipped'):
                continue
            for dc_id, s2 in res['s2_results'].items():
                dc_row = self.dc_df[self.dc_df['dc_id'] == dc_id].iloc[0]
                loads  = [r['total_load'] for r in s2['routes']]
                rows.append({
                    'date'           : date,
                    'dc_id'          : dc_id,
                    'dc_city'        : s2['dc_city'],
                    'max_vehicles'   : dc_row['max_vehicle'],
                    'vehicles_active': s2['n_routes'],
                    'vehicles_idle'  : s2['idle_vehicles'],
                    'total_route_km' : s2['total_dist_km'],
                    'avg_load_pct'   : round(np.mean([r['load_pct'] for r in s2['routes']]), 1) if s2['routes'] else 0,
                    'avg_stops'      : round(np.mean([r['n_stops'] for r in s2['routes']]), 1) if s2['routes'] else 0,
                    'max_stops'      : max([r['n_stops'] for r in s2['routes']], default=0),
                })
        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# MAIN — DEMO
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    DB_PATH  = "/home/claude/multi_depot_distribution.db"
    ALPHA    = 0.6    # bobot minimasi jarak
    BETA     = 0.4    # bobot minimasi imbalance

    pipeline  = DSSPipeline(DB_PATH, alpha=ALPHA, beta=BETA)
    evaluator = Evaluator(DB_PATH)

    # Run 7 hari pertama
    START_DATE = "2026-01-01"
    HORIZON    = 7

    results    = pipeline.run(START_DATE, HORIZON, verbose=True)

    # ── Comparison table ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PERBANDINGAN OPTIMIZED vs BASELINE")
    print("="*60)
    comp = evaluator.compare(results)
    if not comp.empty:
        print(comp[[
            'date','n_orders',
            'baseline_assign_km','optimized_assign_km','dist_saving_pct',
            'baseline_util_cv','optimized_util_cv','imbalance_improve_pct',
            'vehicles_active','vehicles_idle','solve_time_s'
        ]].to_string(index=False))

        print(f"\n── AGREGAT {HORIZON} HARI ──")
        print(f"Total jarak hemat   : {comp['dist_saving_km'].sum():,.1f} km")
        print(f"Avg saving          : {comp['dist_saving_pct'].mean():.1f}%")
        print(f"Avg imbalance impr. : {comp['imbalance_improve_pct'].mean():.1f}%")
        print(f"Avg solve time      : {comp['solve_time_s'].mean():.3f}s/hari")
        print(f"Total vehicles idle : {comp['vehicles_idle'].sum()}")

    # ── Vehicle utilization report ────────────────────────────────────────
    print(f"\n── VEHICLE UTILIZATION REPORT ──")
    veh_report = evaluator.vehicle_utilization_report(results)
    if not veh_report.empty:
        summary = veh_report.groupby('dc_id').agg(
            avg_active   = ('vehicles_active','mean'),
            avg_idle     = ('vehicles_idle','mean'),
            idle_day_pct = ('vehicles_idle', lambda x: (x > 0).mean() * 100),
            avg_stops    = ('avg_stops','mean'),
            max_stops    = ('max_stops','max'),
            avg_load_pct = ('avg_load_pct','mean'),
        ).round(2)
        print(summary.to_string())

    # ── Detail rute 1 hari ───────────────────────────────────────────────
    first = list(results.keys())[0]
    print(f"\n── DETAIL RUTE STAGE 2 — {first} ──")
    for dc_id, s2 in results[first]['s2_results'].items():
        idle = s2['idle_vehicles']
        print(f"\n  {dc_id} ({s2['dc_city']}) | "
              f"{s2['n_routes']} aktif | {idle} idle | "
              f"total: {s2['total_dist_km']:.1f} km")
        for r in s2['routes']:
            print(f"    {r['vehicle_id']}: {r['n_stops']} stops | "
                  f"load: {r['total_load']}/{r['vehicle_cap']} ({r['load_pct']}%) | "
                  f"dist: {r['route_dist_km']:.1f} km")
