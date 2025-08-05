#!/usr/bin/env python3
import pandas as pd
pd.options.display.max_rows = 10
import os
from datetime import datetime
from math import radians, cos, sin, asin, sqrt
import pickle
import numpy as np
from tqdm import tqdm

def read_raw_pickle(file_name='train_data.pkl') -> dict:
    """Load raw trajectories dict from a pickle."""
    base = os.path.dirname(os.path.realpath(__file__))
    path = os.path.join(base, file_name)
    return pd.read_pickle(path)

def get_time_code(dt: datetime) -> float:
    """0–8h→0.0, 8–16h→0.5, 16–24h→1.0."""
    h = dt.hour
    return 0.0 if h < 8 else 0.5 if h < 16 else 1.0

def area_block(lon: float, lat: float) -> float:
    """Map (lon,lat) into a 6×6 grid block index or –1 if outside."""
    if lon < 113.8 or lat < 22.45 or lon > 114.3 or lat > 22.85:
        return -1
    lon_idx = int((lon - 113.8) / 0.1)
    lat_idx = int((lat - 22.45) / 0.1)
    return (lon_idx + lat_idx * 6) / 30

def haversine(lon1, lat1, lon2, lat2):
    """Great-circle distance (km) between two points."""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * asin(sqrt(a)) * 6371

def calculate_distance_and_speed(df: pd.DataFrame) -> pd.DataFrame:
    df['longitude_shift'] = df['longitude'].shift()
    df['latitude_shift'] = df['latitude'].shift()
    df['distance'] = df.apply(
        lambda r: haversine(r.longitude, r.latitude, r.longitude_shift, r.latitude_shift),
        axis=1
    )
    df['time_diff'] = df['time'].diff().dt.total_seconds().fillna(1)
    df['speed'] = df['distance'] / df['time_diff'] * 3600 / 60
    return df

def feature_engineer(raw_lists: 'list[np.ndarray]') -> 'list[pd.DataFrame]':
    cols = ['plate','longitude','latitude','second_since_midnight','status','time']
    out = []
    for recs in raw_lists:
        df = pd.DataFrame(recs, columns=cols)
        df['time'] = pd.to_datetime(df['time'])
        df['time_code'] = df['time'].apply(get_time_code)
        df['is_workday'] = df['time'].dt.weekday.lt(5).astype(int)
        df['area_block'] = df.apply(lambda r: area_block(r.longitude, r.latitude), axis=1)
        df = calculate_distance_and_speed(df)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        df.drop(['plate','longitude_shift','latitude_shift'], axis=1, inplace=True, errors='ignore')
        out.append(df)
    return out

def slice_dataframe(dfs: 'list[pd.DataFrame]', seq_len=100):
    sequences = []
    for df in dfs:
        vals = df[['distance','speed','status','time_code','is_workday','area_block']].values.tolist()
        while vals:
            if len(vals) >= seq_len:
                sequences.append(vals[:seq_len])
                vals = vals[seq_len:]
            else:
                pad = [[-1.0]*6] * (seq_len - len(vals))
                sequences.append(vals + pad)
                break
    return sequences

if __name__ == '__main__':
    raw = read_raw_pickle()  # expects train_data.pkl
    all_traj = {}
    for drv, recs in tqdm(raw.items(), desc="Drivers"):
        try:
            feats = feature_engineer(recs)
            seqs = slice_dataframe(feats, seq_len=100)
            all_traj[drv] = seqs
        except Exception as e:
            print(f"Error {drv}: {e}")
    out_path = os.path.join(os.path.dirname(__file__), 'train400_feature_all.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(all_traj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote {len(all_traj)} drivers → {out_path}")
