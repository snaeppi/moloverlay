import metalrocs


def test_device_name_reports_an_apple_gpu():
    assert metalrocs.device_name().startswith("Apple")
