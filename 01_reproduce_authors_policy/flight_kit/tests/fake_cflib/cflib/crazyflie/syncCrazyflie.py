class SyncCrazyflie:
    def __init__(self, uri, cf=None):
        self.cf = cf
        cf._world.start()

    def open_link(self):
        pass

    def close_link(self):
        self.cf._world.stop()
