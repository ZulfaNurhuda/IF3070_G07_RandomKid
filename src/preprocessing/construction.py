import numpy as np
import pandas as pd

MONEY = ["nilai_pasar", "gaji", "klausul_pelepasan"]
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


class PlayerFeatures:
    def fit(self, frame, y=None):
        logged = self._log_money(frame)
        self.numeric_ = [
            c for c in logged.columns if pd.api.types.is_numeric_dtype(logged[c]) and not c.endswith("_kosong")
        ]
        self.mean_ = logged[self.numeric_].mean()
        self.scale_ = logged[self.numeric_].std(ddof=0).replace(0, 1)
        self.positions_ = sorted(frame["posisi_utama"].unique())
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
            for skill in SKILLS:
                extra[f"{skill}@{position}"] = standard[skill] * member
        return pd.concat([logged, pd.DataFrame(extra, index=frame.index)], axis=1)

    def _log_money(self, frame):
        frame = frame.copy()
        for column in MONEY:
            frame[column] = np.log1p(frame[column])
        return frame
