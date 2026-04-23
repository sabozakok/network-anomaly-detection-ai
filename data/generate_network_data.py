import os
import numpy as np
import pandas as pd

np.random.seed(42)

OUT_FILE = os.path.join(os.path.dirname(__file__), "network_traffic.csv")

protocols = ["tcp", "udp", "icmp"]
services = ["http", "https", "dns", "ssh", "smtp", "ftp", "rdp", "snmp"]
flags = ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"]

N_NORMAL = 7000
N_ANOM = 1500

def clip(a, low=None, high=None):
    if low is not None:
        a = np.maximum(a, low)
    if high is not None:
        a = np.minimum(a, high)
    return a

def make_normal(n):
    df = pd.DataFrame({
        "duration": clip(np.random.exponential(scale=8, size=n), 0, 120),
        "src_bytes": clip(np.random.lognormal(mean=7.4, sigma=0.9, size=n), 20, 120000),
        "dst_bytes": clip(np.random.lognormal(mean=7.0, sigma=0.95, size=n), 20, 100000),
        "wrong_fragment": np.random.binomial(1, 0.01, size=n),
        "urgent": np.random.binomial(1, 0.005, size=n),
        "hot": np.random.poisson(1.5, size=n),
        "num_failed_logins": np.random.binomial(3, 0.02, size=n),
        "logged_in": np.random.binomial(1, 0.92, size=n),
        "count": clip(np.random.normal(loc=28, scale=11, size=n).round(), 1, 180),
        "srv_count": clip(np.random.normal(loc=22, scale=10, size=n).round(), 1, 170),
        "serror_rate": np.random.beta(1, 18, size=n),
        "srv_serror_rate": np.random.beta(1, 16, size=n),
        "same_srv_rate": np.random.beta(8, 2.5, size=n),
        "diff_srv_rate": np.random.beta(2, 10, size=n),
        "dst_host_count": clip(np.random.normal(loc=120, scale=45, size=n).round(), 1, 255),
        "dst_host_srv_count": clip(np.random.normal(loc=90, scale=40, size=n).round(), 1, 255),
        "dst_host_same_srv_rate": np.random.beta(7, 3, size=n),
        "dst_host_diff_srv_rate": np.random.beta(2, 9, size=n),
        "protocol_type": np.random.choice(protocols, size=n, p=[0.72, 0.20, 0.08]),
        "service": np.random.choice(services, size=n, p=[0.28,0.22,0.14,0.11,0.08,0.05,0.07,0.05]),
        "flag": np.random.choice(flags, size=n, p=[0.84, 0.05, 0.03, 0.03, 0.03, 0.02]),
        "label": 0
    })
    return df

def make_anomalies(n):
    protocol = np.random.choice(protocols, size=n, p=[0.55, 0.25, 0.20])
    service = np.random.choice(services, size=n, p=[0.07,0.05,0.08,0.10,0.08,0.16,0.18,0.28])
    flag = np.random.choice(flags, size=n, p=[0.24,0.24,0.18,0.12,0.12,0.10])

    df = pd.DataFrame({
        "duration": clip(np.random.exponential(scale=40, size=n), 0, 300),
        "src_bytes": clip(np.random.lognormal(mean=9.0, sigma=1.3, size=n), 0, 1500000),
        "dst_bytes": clip(np.random.lognormal(mean=5.0, sigma=1.5, size=n), 0, 120000),
        "wrong_fragment": np.random.binomial(3, 0.18, size=n),
        "urgent": np.random.binomial(2, 0.10, size=n),
        "hot": np.random.poisson(5.5, size=n),
        "num_failed_logins": np.random.binomial(8, 0.25, size=n),
        "logged_in": np.random.binomial(1, 0.35, size=n),
        "count": clip(np.random.normal(loc=115, scale=45, size=n).round(), 5, 300),
        "srv_count": clip(np.random.normal(loc=100, scale=42, size=n).round(), 5, 300),
        "serror_rate": np.random.beta(6, 2, size=n),
        "srv_serror_rate": np.random.beta(6, 2, size=n),
        "same_srv_rate": np.random.beta(2, 7, size=n),
        "diff_srv_rate": np.random.beta(7, 3, size=n),
        "dst_host_count": clip(np.random.normal(loc=220, scale=30, size=n).round(), 20, 255),
        "dst_host_srv_count": clip(np.random.normal(loc=180, scale=35, size=n).round(), 10, 255),
        "dst_host_same_srv_rate": np.random.beta(2, 8, size=n),
        "dst_host_diff_srv_rate": np.random.beta(7, 2, size=n),
        "protocol_type": protocol,
        "service": service,
        "flag": flag,
        "label": 1
    })

    # enrich anomalies with specialized patterns
    idx = np.random.choice(df.index, size=max(1, n // 3), replace=False)
    df.loc[idx, "num_failed_logins"] += np.random.randint(3, 10, size=len(idx))
    df.loc[idx, "serror_rate"] = clip(df.loc[idx, "serror_rate"] + np.random.uniform(0.1, 0.4, size=len(idx)), 0, 1)
    df.loc[idx, "srv_serror_rate"] = clip(df.loc[idx, "srv_serror_rate"] + np.random.uniform(0.1, 0.4, size=len(idx)), 0, 1)
    df.loc[idx, "src_bytes"] *= np.random.uniform(1.5, 5.0, size=len(idx))
    df.loc[idx, "count"] += np.random.randint(20, 120, size=len(idx))
    df.loc[idx, "srv_count"] += np.random.randint(15, 100, size=len(idx))

    return df

normal_df = make_normal(N_NORMAL)
anom_df = make_anomalies(N_ANOM)
df = pd.concat([normal_df, anom_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv(OUT_FILE, index=False)
print(f"Saved synthetic dataset to: {OUT_FILE}")
print(df["label"].value_counts())
