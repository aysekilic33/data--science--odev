"""Hem notebook'ta hem Flask API'de kullanılan ortak özellik dönüşümü."""
import pandas as pd

DROPPED_MACRO = ["euribor3m", "nr.employed", "emp.var.rate", "cons.price.idx", "cons.conf.idx"]
AGE_BINS = [0, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def build_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    # 999 = müşteri daha önce hiç aranmamış
    X["never_contacted"] = (X["pdays"] == 999).astype(int)
    X["age_group"] = pd.cut(X["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    X["many_calls"] = (X["campaign"] > 3).astype(int)
    # pdays artık never_contacted ile temsil ediliyor; makro sütunlar zamanla kayıyor
    return X.drop(columns=["pdays"] + [c for c in DROPPED_MACRO if c in X.columns])
