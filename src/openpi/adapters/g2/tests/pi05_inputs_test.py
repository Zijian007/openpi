import numpy as np
from openpi.adapters.g2.pi05_inputs import image_contact_sheet, latest_image


def test_contact_sheet_keeps_history_order_and_letterboxes_without_distortion():
    frames = np.zeros((2, 224, 224, 3), np.uint8)
    frames[0, ..., 0] = 255
    frames[1, ..., 2] = 255
    result = image_contact_sheet(frames)
    assert result.shape == (224, 224, 3)
    np.testing.assert_array_equal(result[:56], 0)
    np.testing.assert_array_equal(result[168:], 0)
    np.testing.assert_array_equal(result[70, 30], [255, 0, 0])
    np.testing.assert_array_equal(result[70, 190], [0, 0, 255])
    np.testing.assert_array_equal(image_contact_sheet(frames[0]), frames[0])
    np.testing.assert_array_equal(image_contact_sheet(frames.astype(np.float32) / 255), result)


def test_latest_image_keeps_only_newest_frame_at_full_resolution():
    frames = np.zeros((2, 224, 224, 3), np.uint8)
    frames[0, ..., 0] = 255
    frames[1, ..., 2] = 255
    result = latest_image(frames)
    assert result.shape == (224, 224, 3)
    np.testing.assert_array_equal(result, frames[1])
    np.testing.assert_array_equal(latest_image(frames[1]), frames[1])
    np.testing.assert_array_equal(latest_image(frames.astype(np.float32) / 255), frames[1])
