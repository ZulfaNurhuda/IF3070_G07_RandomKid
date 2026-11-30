class PhishingCleaner:
    def fit(self, frame, y=None):
        return self

    def transform(self, frame):
        frame = frame.copy()
        frame["laporan_statistik"] = frame["laporan_statistik"].clip(upper=1)
        for column in ["usia_domain", "durasi_registrasi_domain"]:
            frame[column] = frame[column].mask(frame[column] < 0)
        return frame


class PlayerCleaner:
    def fit(self, frame, y=None):
        return self

    def transform(self, frame):
        frame = frame.copy()
        frame["level_liga"] = frame["level_liga"].round()
        frame["tipe_badan"] = frame["tipe_badan"].str.replace(r" \(.*\)$", "", regex=True)
        return frame
