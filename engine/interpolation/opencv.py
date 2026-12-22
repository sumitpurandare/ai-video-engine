"""CPU-friendly bidirectional optical-flow frame interpolation."""

from __future__ import annotations

import cv2
import numpy as np

from engine.core.exceptions import MotionError
from engine.core.media import validate_image_array
from engine.interpolation.base import FrameInterpolator
from engine.motion.flow import FlowConfig, compute_optical_flow


class OpenCVFrameInterpolator(FrameInterpolator):
    """Generate an approximate midpoint using bidirectional OpenCV optical flow.

    This is a classical computer-vision baseline, not a neural video model.
    It can produce ghosting or holes around occlusions and large/deforming motion.
    """

    def __init__(self, flow_config: FlowConfig | None = None) -> None:
        self.flow_config = flow_config or FlowConfig(scale=0.5)

    def interpolate_pair(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Return a uint8 RGB midpoint between two same-sized uint8 RGB frames."""
        for index, frame in enumerate((first, second)):
            try:
                validate_image_array(frame, allowed_channels=(3,))
            except Exception as exc:
                raise MotionError(f"Invalid interpolation frame {index}: {exc}") from exc
            if frame.dtype != np.uint8:
                raise MotionError(f"Interpolation frame {index} must use uint8 pixels.")
        if first.shape != second.shape:
            raise MotionError(
                f"Interpolation frames must have identical shapes: {first.shape} vs {second.shape}."
            )

        forward = compute_optical_flow(first, second, config=self.flow_config).flow
        backward = compute_optical_flow(second, first, config=self.flow_config).flow
        height, width = first.shape[:2]
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )

        # Approximate inverse warps toward the temporal midpoint.
        map_first_x = grid_x - 0.5 * forward[:, :, 0]
        map_first_y = grid_y - 0.5 * forward[:, :, 1]
        map_second_x = grid_x - 0.5 * backward[:, :, 0]
        map_second_y = grid_y - 0.5 * backward[:, :, 1]

        warped_first = cv2.remap(
            first, map_first_x, map_first_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        warped_second = cv2.remap(
            second, map_second_x, map_second_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        midpoint = cv2.addWeighted(warped_first, 0.5, warped_second, 0.5, 0.0)
        return np.ascontiguousarray(midpoint, dtype=np.uint8)
