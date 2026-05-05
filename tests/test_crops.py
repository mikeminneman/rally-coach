from rally_coach.models import CropConfig


def test_normalized_crop_to_pixels():
    crop = CropConfig(x=0.5, y=0.25, w=0.25, h=0.5)
    assert crop.to_pixels(1920, 1080) == (960, 270, 480, 540)


def test_crop_clamps_to_frame():
    crop = CropConfig(x=0.9, y=0.9, w=0.5, h=0.5)
    assert crop.to_pixels(100, 100) == (90, 90, 10, 10)

