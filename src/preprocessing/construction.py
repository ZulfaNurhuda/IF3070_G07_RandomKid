import numpy as np
import pandas as pd

from models.knn import KNN

MONEY = ["nilai_pasar", "gaji", "klausul_pelepasan"]
ATTRIBUTES = [
    "umpan_silang",
    "penyelesaian",
    "akurasi_sundulan",
    "umpan_pendek",
    "tendangan_voli",
    "skill_dribel",
    "lengkung_bola",
    "akurasi_tendangan_bebas",
    "umpan_panjang",
    "kontrol_bola",
    "akselerasi",
    "kecepatan_sprint",
    "kelincahan",
    "reaksi",
    "keseimbangan",
    "kekuatan_tembakan",
    "lompatan",
    "stamina",
    "kekuatan",
    "tembakan_jarak_jauh",
    "agresivitas",
    "intersepsi",
    "posisi_mental",
    "visi",
    "penalti",
    "ketenangan",
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]
SKILLS = [
    "reaksi",
    "ketenangan",
    "umpan_pendek",
    "kontrol_bola",
    "kiper_menyelam",
    "kiper_refleks",
    "kesadaran_menjaga",
    "penyelesaian",
]


class PositionImputer:
    def __init__(self, n_neighbors=25):
        self.n_neighbors = n_neighbors

    def fit(self, frame, y=None):
        known = frame["posisi_utama"].notna()
        X = self._features(frame[known])
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        self.model_ = KNN(self.n_neighbors, weights="distance").fit((X - self.mean_) / self.scale_, frame.loc[known, "posisi_utama"].to_numpy())
        return self

    def transform(self, frame):
        missing = frame["posisi_utama"].isna()
        if not missing.any():
            return frame
        frame = frame.copy()
        X = (self._features(frame[missing]) - self.mean_) / self.scale_
        frame.loc[missing, "posisi_utama"] = self.model_.predict(X)
        return frame

    def _features(self, frame):
        left = (frame["kaki_dominan"] == "Kiri").to_numpy(float)
        return np.column_stack([frame[ATTRIBUTES].to_numpy(float), left])


class PlayerFeatures:
    def __init__(self, skills=SKILLS, by_position=False):
        self.skills = skills
        self.by_position = by_position

    def fit(self, frame, y=None):
        logged = self._log_money(frame)
        self.numeric_ = [
            c for c in logged.columns if pd.api.types.is_numeric_dtype(logged[c]) and not c.endswith("_kosong")
        ]
        self.mean_ = logged[self.numeric_].mean()
        self.scale_ = logged[self.numeric_].std(ddof=0).replace(0, 1)
        self.positions_ = sorted(frame["posisi_utama"].unique())
        self.position_mean_, self.position_scale_ = {}, {}
        for position in self.positions_:
            member = logged.loc[logged["posisi_utama"] == position, self.skills]
            self.position_mean_[position] = member.mean() if self.by_position else self.mean_[self.skills]
            self.position_scale_[position] = member.std(ddof=0).replace(0, 1) if self.by_position else self.scale_[self.skills]
        return self

    def transform(self, frame):
        logged = self._log_money(frame)
        standard = (logged[self.numeric_] - self.mean_) / self.scale_
        youth = np.maximum(25 - logged["usia"], 0)
        extra = {f"{c}^2": standard[c] ** 2 for c in self.numeric_}
        extra["muda"] = youth
        extra["muda_x_potensi"] = youth * logged["potensi"]
        for position in self.positions_:
            member = (logged["posisi_utama"] == position).astype(float)
            scaled = (logged[self.skills] - self.position_mean_[position]) / self.position_scale_[position]
            for skill in self.skills:
                extra[f"{skill}@{position}"] = scaled[skill] * member
        return pd.concat([logged, pd.DataFrame(extra, index=frame.index)], axis=1)

    def _log_money(self, frame):
        frame = frame.copy()
        for column in MONEY:
            frame[column] = np.log1p(frame[column])
        return frame
