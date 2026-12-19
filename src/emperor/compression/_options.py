from emperor.config import BaseOptions


class CompressionAxisOptions(BaseOptions):
    SEQUENCE = 1
    FEATURE = 2


class CompressionOptions(BaseOptions):
    SOFT_SLOT = 1
    TOKEN_MIXER = 2


class RestorationOptions(BaseOptions):
    DECOMPRESS = 1
    PRESERVE_AND_APPEND = 2
