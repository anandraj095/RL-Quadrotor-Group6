class SyncLogger:
    def __init__(self, scf, lc):
        self.lc = lc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for i in range(40):  # variance settles after a few samples
            v = 0.5 / (i + 1) ** 3
            yield (i * 500, {f"kalman.{k}": v for k in ("varPX", "varPY", "varPZ")}, self.lc)
