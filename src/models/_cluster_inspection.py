from model_runtime.packages import (
    InspectionConstructionLimits,
    InspectionFieldProductLimit,
)


def cluster_field_product_limits(
    enabled_when: str | None = None,
) -> tuple[InspectionFieldProductLimit, ...]:
    return (
        InspectionFieldProductLimit(
            label="initial neuron count",
            factors=(
                (
                    "CLUSTER_INITIAL_X_AXIS_TOTAL_NEURONS",
                    "CLUSTER_X_AXIS_TOTAL_NEURONS",
                ),
                (
                    "CLUSTER_INITIAL_Y_AXIS_TOTAL_NEURONS",
                    "CLUSTER_Y_AXIS_TOTAL_NEURONS",
                ),
                (
                    "CLUSTER_INITIAL_Z_AXIS_TOTAL_NEURONS",
                    "CLUSTER_Z_AXIS_TOTAL_NEURONS",
                ),
            ),
            maximum=4_096,
            repeats_dense_parameter_estimate=True,
            enabled_when=enabled_when,
        ),
        InspectionFieldProductLimit(
            label="neuron capacity",
            factors=(
                ("CLUSTER_X_AXIS_TOTAL_NEURONS",),
                ("CLUSTER_Y_AXIS_TOTAL_NEURONS",),
                ("CLUSTER_Z_AXIS_TOTAL_NEURONS",),
            ),
            maximum=4_096,
            enabled_when=enabled_when,
        ),
    )


CLUSTER_INSPECTION_LIMITS = InspectionConstructionLimits(
    field_product_limits=cluster_field_product_limits(enabled_when="CLUSTER_FLAG"),
)
