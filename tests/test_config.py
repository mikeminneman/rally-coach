from rally_coach.config import load_config


def test_default_config_loads():
    config = load_config()
    assert config.video.segment_seconds == 15
    assert config.crops.inputs_overlay.w == 0.30
    assert config.telemetry.enabled is True
    assert config.video.adaptive_second_pass_enabled is True
    assert config.video.second_pass_sample_fps == 4
    assert config.telemetry.hud_geometry.gear.to_box() == (760, 270, 865, 410)
