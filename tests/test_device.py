import moloverlay


def test_device_name_reports_an_apple_gpu():
    assert moloverlay.device_name().startswith("Apple")
