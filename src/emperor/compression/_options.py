from emperor.config import BaseOptions


class CompressionAxisOptions(BaseOptions):
    SEQUENCE = 1
    FEATURE = 2


class CompressionOptions(BaseOptions):
    SOFT_SLOT = 1
    TOKEN_MIXER = 2
    SOFT_CLUSTER = 3
    LOCAL_POOL = 4
    LOCAL_PROJECTION = 5
    SUPER_TOKEN = 6
    LATENT_RESAMPLER = 7
    TOKEN_MERGE = 8
    SPECTRAL = 9
    OPTIMAL_TRANSPORT = 10
    DYNAMIC_CHUNK = 11

    @property
    def supports_features(self) -> bool:
        return self not in (self.SUPER_TOKEN, self.LATENT_RESAMPLER, self.DYNAMIC_CHUNK)

    @property
    def uses_patch_layout(self) -> bool:
        return self in (self.SUPER_TOKEN, self.TOKEN_MERGE, self.SPECTRAL)

    @property
    def uses_scorer(self) -> bool:
        return self in (self.SOFT_SLOT, self.SOFT_CLUSTER, self.OPTIMAL_TRANSPORT)


class LocalPoolOptions(BaseOptions):
    MEAN = 1
    MAX = 2
    LEARNED = 3


class DecoderOptions(BaseOptions):
    CROSS_ATTENTION = 1
    TOKEN_FUSER = 2


class DecoderQueryOptions(BaseOptions):
    INPUT = 1
    POSITIONAL = 2
    LEARNED = 3


class RestorationOptions(BaseOptions):
    DECOMPRESS = 1
    PRESERVE_AND_APPEND = 2
