import argparse
import os
import sys
import time
import joblib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# ─── Optional Scapy ─── #
try:
    from scapy.all import rdpcap, IP, TCP, UDP, ARP, ICMP
    SCAPY_AVAILABLE = True
except ImportError:
    rdpcap = IP = TCP = UDP = ARP = ICMP = None
    SCAPY_AVAILABLE = False

warnings.filterwarnings("ignore")

# ─── CONFIG ─── #
RANDOM_STATE = 42
TEST_SPLIT = 0.2
MODEL_DIR = "models"
LOG_FILE = "detection_log.csv"

ATTACK_LABELS = {
    0: "Normal Traffic",
    1: "ARP Spoofing",
    2: "Packet Sniffing",
    3: "Deauthentication",
    4: "DoS / Flooding",
    5: "Data Exfiltration",
    6: "Rogue Access Point",
    7: "Man-in-the-Middle",
}

# ─────────────────────────────────────────────
# LAYER 1: FEATURE EXTRACTION
# ─────────────────────────────────────────────
def extract_features_from_pcap(pcap_path):
    if not SCAPY_AVAILABLE:
        raise RuntimeError("Install scapy: pip install scapy")

    packets = rdpcap(pcap_path)
    rows = []

    for pkt in packets:
        row = {"pkt_len": len(pkt)}

        if IP and pkt.haslayer(IP):
            ip = pkt[IP]
            row["src_ip"] = ip.src
            row["dst_ip"] = ip.dst
        else:
            row["src_ip"] = "unknown"
            row["dst_ip"] = "unknown"

        proto = "OTHER"

        if TCP and pkt.haslayer(TCP):
            proto = "TCP"
        elif UDP and pkt.haslayer(UDP):
            proto = "UDP"
        elif ARP and pkt.haslayer(ARP):
            proto = "ARP"
        elif ICMP and pkt.haslayer(ICMP):
            proto = "ICMP"

        row["protocol"] = proto
        rows.append(row)

    df = pd.DataFrame(rows)

    df["flow_id"] = df["src_ip"] + "_" + df["dst_ip"] + "_" + df["protocol"]

    features = df.groupby("flow_id").agg({
        "pkt_len": ["count", "sum", "mean"]
    }).reset_index()

    features.columns = ["flow_id", "pkt_count", "byte_count", "avg_pkt"]

    return features


# ─────────────────────────────────────────────
# LAYER 2: PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df, fit=False, scaler=None, pca=None):
    df = df.copy()

    if "label" in df.columns:
        y = df["label"]
        df = df.drop("label", axis=1)
    else:
        y = None

    df = df.drop("flow_id", axis=1, errors="ignore")
    df = df.fillna(0)

    for col in df.select_dtypes(include="object"):
        df[col] = LabelEncoder().fit_transform(df[col])

    X = df.values

    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        pca = PCA(n_components=min(5, X.shape[1]))
        X = pca.fit_transform(X)
    else:
        X = scaler.transform(X)
        X = pca.transform(X)

    return X, y, scaler, pca


# ─────────────────────────────────────────────
# LAYER 3: TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(csv_path):
    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain 'label' column")

    X, y, scaler, pca = preprocess(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=RANDOM_STATE
    )

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    print("\nRandom Forest Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

    # Isolation Forest
    iso = IsolationForest(contamination=0.05)
    iso.fit(X)

    # KMeans
    km = KMeans(n_clusters=5)
    km.fit(X)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(rf, f"{MODEL_DIR}/rf.pkl")
    joblib.dump(iso, f"{MODEL_DIR}/iso.pkl")
    joblib.dump(km, f"{MODEL_DIR}/km.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(pca, f"{MODEL_DIR}/pca.pkl")

    print("\nModels saved!")


# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
def load_models():
    rf = joblib.load(f"{MODEL_DIR}/rf.pkl")
    iso = joblib.load(f"{MODEL_DIR}/iso.pkl")
    km = joblib.load(f"{MODEL_DIR}/km.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    pca = joblib.load(f"{MODEL_DIR}/pca.pkl")

    return rf, iso, km, scaler, pca


# ─────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────
def score(df):
    rf, iso, km, scaler, pca = load_models()

    X, _, _, _ = preprocess(df, scaler=scaler, pca=pca)

    rf_pred = rf.predict(X)
    iso_pred = iso.predict(X)

    df["prediction"] = rf_pred
    df["anomaly"] = iso_pred

    return df


# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
def run_dashboard():
    import streamlit as st
    import plotly.express as px

    st.title("🛡 WiFi Threat Detection Dashboard")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)
        df = score(df)

        st.write(df.head())

        fig = px.histogram(df, x="prediction")
        st.plotly_chart(fig)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", help="Train model", type=str)
    parser.add_argument("--dashboard", action="store_true")

    args = parser.parse_args()

    if args.train:
        train_models(args.train)

    elif args.dashboard:
        run_dashboard()