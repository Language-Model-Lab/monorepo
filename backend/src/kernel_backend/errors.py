class InvalidLayerError(ValueError):
    pass


class InvalidHeadError(ValueError):
    pass


class UnsupportedPrecisionError(ValueError):
    pass


class GenerationCancelledError(RuntimeError):
    pass


class WorkerClosedError(RuntimeError):
    pass
