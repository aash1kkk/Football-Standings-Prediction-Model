import io, math, sys
import pandas as pd
import numpy as np
from tqdm.notebook import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split


def norm_name(s):
    return str(s).strip().lower()

def find_last5_cols(df):
    if df.shape[1] >= 5:
        return list(df.columns[-5:])
    return list(df.columns)

# === 1) UPLOAD SEASONS ===
print("Upload  season files.")
uploaded = files.upload()
if len(uploaded) == 0:
    raise SystemExit("No files uploaded.")

season_dfs = []
for fname, raw in uploaded.items():
    try:
        if fname.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw))
        else:
            df = pd.read_excel(io.BytesIO(raw))
        df = df.copy()
        df.columns = df.columns.str.strip()
        # identify last 5 columns - user said last 5 are W,D,L,Pts,Rnk
        last5 = find_last5_cols(df)
        df['_last5'] = ",".join(last5)  # diagnostic
        season_dfs.append(df)
        print(f"  Loaded {fname}: shape={df.shape}, last5={last5}")
    except Exception as e:
        print(f"  Failed to read {fname}: {e}")

# 2) ALIGN & MERGE HISTORICAL DATA
all_cols = sorted(set().union(*[set(df.columns) for df in season_dfs]))
aligned = []
for df in season_dfs:
    for c in all_cols:
        if c not in df.columns:
            df[c] = np.nan
    aligned.append(df[all_cols])
train_df = pd.concat(aligned, ignore_index=True, sort=False)
print(f"\nCombined training shape: {train_df.shape}")

def detect_col(df, candidates):
    cols = list(df.columns)
    for cand in candidates:
        for c in cols:
            if c.lower()==cand: return c
    for cand in candidates:
        for c in cols:
            if cand in c.lower(): return c
    return None

w_col = detect_col(train_df, ["w","wins"])
d_col = detect_col(train_df, ["d","draws","ties"])
l_col = detect_col(train_df, ["l","losses"])
pts_col = detect_col(train_df, ["pts","points"])
rnk_col = detect_col(train_df, ["rnk","rank","position","pos"])

print("\nDetected columns (train):", dict(W=w_col, D=d_col, L=l_col, Pts=pts_col, Rnk=rnk_col))
if pts_col is None:
    raise SystemExit("Couldn't detect 'Pts' column in historical data. Ensure final points column exists.")

# === 4) Compute Matches Played (MP) and target = Points per Match (ppm) ===
# Use W+D+L if present; else try a 'MP' column; else assume 38.
mp_col = detect_col(train_df, ["mp","matches","matches played","played"])
if mp_col is None:
    if w_col and d_col and l_col:
        train_df['_MP'] = pd.to_numeric(train_df[w_col], errors='coerce').fillna(0) + \
                          pd.to_numeric(train_df[d_col], errors='coerce').fillna(0) + \
                          pd.to_numeric(train_df[l_col], errors='coerce').fillna(0)
    else:
        train_df['_MP'] = 38.0
else:
    train_df['_MP'] = pd.to_numeric(train_df[mp_col], errors='coerce').fillna(38.0)

train_df['_Pts'] = pd.to_numeric(train_df[pts_col], errors='coerce')
train_df = train_df[train_df['_Pts'].notna()].copy()
train_df['_ppm'] = train_df['_Pts'] / train_df['_MP']   # target: points per match

# === 5) Convert non-team numeric columns to numeric where possible and drop extremely sparse columns ===
# convert object-like columns to numeric where relevant (skip team-like columns)
possible_team = detect_col(train_df, ["squad","team","club","name"])
for c in train_df.columns:
    if train_df[c].dtype == object and c not in [possible_team,'_last5']:
        train_df[c] = pd.to_numeric(train_df[c].astype(str).str.replace(",",""), errors='coerce')

# drop cols with >70% missing
miss_frac = train_df.isna().mean().sort_values(ascending=False)
drop_cols = list(miss_frac[miss_frac>0.70].index)
if drop_cols:
    print(f"Dropping {len(drop_cols)} very-sparse columns (>70% missing).")
    train_df.drop(columns=drop_cols, inplace=True)

# === 6) Build per-match features (normalize count-stats by MP) ===
num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
# exclude internal/target cols
exclude = ['_MP','_Pts','_ppm']
num_cols = [c for c in num_cols if c not in exclude]
# create per_mp features for all numeric columns (these include stats and also W,D,L,Pts etc.)
per_mp_cols = []
for c in num_cols:
    per_name = f"{c}_per_mp"
    train_df[per_name] = train_df[c] / train_df['_MP'].replace(0, np.nan)
    per_mp_cols.append(per_name)

# remove per_mp cols with near-zero variance
var = train_df[per_mp_cols].var().fillna(0)
use_feats = var[var>1e-8].index.tolist()
print(f"Using {len(use_feats)} per-match features (examples): {use_feats[:10]}")

# fill missing in features with column mean
train_df[use_feats] = train_df[use_feats].fillna(train_df[use_feats].mean())

# === 7) TRAIN/VAL/TEST SPLIT (75/10/15) ===
# shuffle first
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
X_all = train_df[use_feats].values
y_all = train_df['_ppm'].values

# first split off test 15%
X_rem, X_test, y_rem, y_test = train_test_split(X_all, y_all, test_size=0.15, random_state=42)
# from remaining, split validation 10/(75+10) = 0.117647 of rem to get overall 10%
val_frac_of_rem = 0.10 / 0.85  # = ~0.117647
X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=val_frac_of_rem, random_state=42)

print(f"Splits -> train: {X_train.shape[0]}, val: {X_val.shape[0]}, test: {X_test.shape[0]}")

# scale features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)# === 8) TRAIN XGBOOST (predict points-per-match) ===
model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                     subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(X_train_s, y_train,
          eval_set=[(X_val_s, y_val)],
          verbose=False)

# evaluation
mse_train = mean_squared_error(y_train, model.predict(X_train_s)); rmse_train = np.sqrt(mse_train)
mse_val = mean_squared_error(y_val, model.predict(X_val_s)); rmse_val = np.sqrt(mse_val)
mse_test = mean_squared_error(y_test, model.predict(X_test_s)); rmse_test = np.sqrt(mse_test)
print(f"\nRMSE (ppm): train={rmse_train:.4f}, val={rmse_val:.4f}, test={rmse_test:.4f}")

# === 9) UPLOAD current season stats, fixtures, and current points table ===
print("\nUpload current season stats file (after 9 matches):")
uploaded_cur = files.upload()
if len(uploaded_cur)==0:
    raise SystemExit("No current season file uploaded.")
cur_name = list(uploaded_cur.keys())[0]
if cur_name.lower().endswith(".csv"):
    cur_df = pd.read_csv(io.BytesIO(uploaded_cur[cur_name]))
else:
    cur_df = pd.read_excel(io.BytesIO(uploaded_cur[cur_name]))
cur_df.columns = cur_df.columns.str.strip()
print("Current shape:", cur_df.shape)

print("\nUpload fixtures (home,away):")
uploaded_fx = files.upload()
fx_name = list(uploaded_fx.keys())[0]
fixtures = pd.read_csv(io.BytesIO(uploaded_fx[fx_name]))
fixtures.columns = fixtures.columns.str.strip().str.lower()
if not {'home','away'}.issubset(set(fixtures.columns)):
    raise SystemExit("Fixtures CSV must have 'home' and 'away' columns.")
fixtures = fixtures.dropna(subset=['home','away']).reset_index(drop=True)
print("Fixtures loaded:", len(fixtures))

print("\nUpload current points table")
uploaded_pts = files.upload()
pts_name = list(uploaded_pts.keys())[0]
if pts_name.lower().endswith(".csv"):
    pts_df = pd.read_csv(io.BytesIO(uploaded_pts[pts_name]))
else:
    pts_df = pd.read_excel(io.BytesIO(uploaded_pts[pts_name]))
pts_df.columns = pts_df.columns.str.strip()
print("Points table shape:", pts_df.shape)


# === 10) PREPARE current season features aligned with training features ===
# normalize team names in current and points table and fixtures
team_col_cur = detect_col(cur_df, ["Squad","squad","team","club","name"])
if team_col_cur is None:
    raise SystemExit("Couldn't detect team column in current season file.")

cur_df['_team_norm'] = cur_df[team_col_cur].astype(str).apply(norm_name)
pts_team_col = detect_col(pts_df, ["Squad","squad","team","club","name"])
if pts_team_col is None:
    # fallback first col
    pts_team_col = pts_df.columns[0]
pts_df['_team_norm'] = pts_df[pts_team_col].astype(str).apply(norm_name)

fixtures['_home_norm'] = fixtures['home'].astype(str).apply(norm_name)
fixtures['_away_norm'] = fixtures['away'].astype(str).apply(norm_name)

# matches played for current rows (if not present assume 9)
mp_col_cur = detect_col(cur_df, ["mp","matches","Played"])
if mp_col_cur is None:
    cur_df['_MP'] = 9.0
else:
    cur_df['_MP'] = pd.to_numeric(cur_df[mp_col_cur], errors='coerce').fillna(9.0)

# build per_mp features in cur_df for same numeric source columns used in training
# the training per_mp features were named like "<orig>_per_mp". derive source names:
train_per_sources = [c[:-7] for c in use_feats if c.endswith("_per_mp")]
for src in train_per_sources:
    per_name = f"{src}_per_mp"
    # attempt to find exact match or case-insensitive match for src in current
    matched = None
    for c in cur_df.columns:
        if c.lower() == src.lower():
            matched = c; break
    if matched:
        cur_df[per_name] = pd.to_numeric(cur_df[matched], errors='coerce').fillna(0.0) / cur_df['_MP'].replace(0, np.nan)
    else:
        # if source not present in current season, fill 0 (neutral)
        cur_df[per_name] = 0.0

# ensure all use_feats exist in cur_df; if not add zeros
for f in use_feats:
    if f not in cur_df.columns:
        cur_df[f] = 0.0

# build feature matrix for current teams in exact order use_feats
cur_X = cur_df[use_feats].fillna(0.0).values
cur_X_s = scaler.transform(cur_X)
cur_df['_pred_ppm'] = model.predict(cur_X_s)   # predicted points-per-match (strength)
print("\nSample predicted ppm for current teams:")
print(cur_df[[team_col_cur,'_pred_ppm']].head(20))

# build mapping normalized team -> predicted ppm
team_strength = dict(zip(cur_df['_team_norm'].values, cur_df['_pred_ppm'].values))

# build mapping normalized team -> current points and played
pts_col_cur = detect_col(pts_df, ["Pts","points"])
if pts_col_cur is None:
    # fallback numeric column
    numeric_cols_pts = pts_df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols_pts)==0:
        raise SystemExit("Couldn't detect points column in provided points table.")
    pts_col_cur = numeric_cols_pts[0]
pts_df['_pts_val'] = pd.to_numeric(pts_df[pts_col_cur], errors='coerce').fillna(0).astype(float)
played_col = detect_col(pts_df, ["Played","mp","matches"])
if played_col is None:
    pts_df['_played'] = pts_df.get('Played', np.nan).fillna(9).astype(float) if 'Played' in pts_df.columns else 9.0
else:
    pts_df['_played'] = pd.to_numeric(pts_df[played_col], errors='coerce').fillna(9).astype(float)

team_current_points = dict(zip(pts_df['_team_norm'].values, pts_df['_pts_val'].values))
team_current_played = dict(zip(pts_df['_team_norm'].values, pts_df['_played'].values))

# diagnostics: check name mismatches between fixtures and current strengths
all_fixture_teams = set(fixtures['_home_norm']).union(set(fixtures['_away_norm']))
missing_strength = sorted([t for t in all_fixture_teams if t not in team_strength])
if missing_strength:
    print("\nWARNING: these fixture team names not found in current stats (after normalization). First examples:", missing_strength[:10])
    print("If names differ (e.g., 'man city' vs 'manchester city'), provide a mapping or edit inputs to match.")


N_SIM = 1000
print(f"Running full-season Monte Carlo ({N_SIM} simulations).")

# prepare fixture pairs where both teams have strength and are in points table mapping
fixture_pairs = []
for _, r in fixtures.iterrows():
    h = r['_home_norm']; a = r['_away_norm']
    if (h in team_strength) and (a in team_strength):
        fixture_pairs.append((h, a))

# starting team list
teams_norm = sorted(list(set(list(team_strength.keys()) + list(team_current_points.keys()))))

# initialize per-simulation results
final_points_sims = {t: np.zeros(N_SIM, dtype=float) for t in teams_norm}
final_wins_sims   = {t: np.zeros(N_SIM, dtype=float) for t in teams_norm}
final_draws_sims  = {t: np.zeros(N_SIM, dtype=float) for t in teams_norm}
final_losses_sims = {t: np.zeros(N_SIM, dtype=float) for t in teams_norm}

# simulation hyperparameters (tunable)
baseline_goal = 0.95
scale = 2.15
home_adv = 0.20
noise_strength_sd = 0.17
noise_expgoals_sd = 0.15

for sim in tqdm(range(N_SIM), desc="sims"):
    # start from current points
    sim_points = {t: float(team_current_points.get(t, 0.0)) for t in teams_norm}
    sim_wins   = {t: 0 for t in teams_norm}
    sim_draws  = {t: 0 for t in teams_norm}
    sim_losses = {t: 0 for t in teams_norm}

    # simulate every remaining fixture (order randomized per sim)
    np.random.shuffle(fixture_pairs)
    for (h, a) in fixture_pairs:
        sh = team_strength[h] + np.random.normal(0, noise_strength_sd)
        sa = team_strength[a] + np.random.normal(0, noise_strength_sd)
        diff = sh - sa
        exp_h = max(0.01, baseline_goal + scale * diff + home_adv)
        exp_a = max(0.01, baseline_goal - scale * diff)
        exp_h *= max(0.01, 1 + np.random.normal(0, noise_expgoals_sd))
        exp_a *= max(0.01, 1 + np.random.normal(0, noise_expgoals_sd))
        gh = np.random.poisson(lam=exp_h)
        ga = np.random.poisson(lam=exp_a)

        if gh > ga:
            sim_points[h] += 3
            sim_wins[h] += 1
            sim_losses[a] += 1
        elif gh < ga:
            sim_points[a] += 3
            sim_wins[a] += 1
            sim_losses[h] += 1
        else:
            sim_points[h] += 1
            sim_points[a] += 1
            sim_draws[h] += 1
            sim_draws[a] += 1

    # store simulated season totals
    for t in teams_norm:
        final_points_sims[t][sim] = sim_points.get(t, 0.0)
        final_wins_sims[t][sim]   = sim_wins.get(t, 0)
        final_draws_sims[t][sim]  = sim_draws.get(t, 0)
        final_losses_sims[t][sim] = sim_losses.get(t, 0)

results = []
for t in teams_norm:
    arr = final_points_sims[t]
    wins = final_wins_sims[t]
    draws = final_draws_sims[t]
    losses = final_losses_sims[t]
    name = next((x for x in cur_df[team_col_cur].values if norm_name(x) == t), t)
    results.append({
        'team_norm': t,
        'team': name,
        'mean_final_points': float(arr.mean()),
        'std_final_points': float(arr.std()),
        'median_final_points': float(np.median(arr)),
        'mean_wins': float(wins.mean()),
        'mean_draws': float(draws.mean()),
        'mean_losses': float(losses.mean())
    })

results_df = pd.DataFrame(results).sort_values('mean_final_points', ascending=False).reset_index(drop=True)
results_df.index += 1
print("\nTop teams by mean simulated final points:")
print(results_df.head(20)[['team','mean_final_points','mean_wins','mean_draws','mean_losses']])

