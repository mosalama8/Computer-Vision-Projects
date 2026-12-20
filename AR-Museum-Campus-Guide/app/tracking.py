import numpy as np

class PoseSmoother:
    def __init__(self, alpha=0.35):
        self.alpha = float(alpha)
        self.rvec = None
        self.tvec = None

    def update(self, rvec, tvec):
        rvec = np.asarray(rvec, dtype=np.float64)
        tvec = np.asarray(tvec, dtype=np.float64)
        if self.rvec is None:
            self.rvec, self.tvec = rvec.copy(), tvec.copy()
        else:
            self.rvec = self.alpha * rvec + (1.0 - self.alpha) * self.rvec
            self.tvec = self.alpha * tvec + (1.0 - self.alpha) * self.tvec
        return self.rvec, self.tvec

    def reset(self):
        self.rvec = None
        self.tvec = None
