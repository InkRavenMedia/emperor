from emperor.supervision._predictor import RepresentationSupervision


class EmbeddingReconstructionSupervision(RepresentationSupervision):
    """Recover the aligned clean features at masked positions in the student."""

    clean_reference = True
