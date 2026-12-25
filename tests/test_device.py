from importlib.metadata import version

import moloverlay


def test_device_name_reports_an_apple_gpu():
    assert moloverlay.device_name().startswith("Apple")


def test_package_exposes_version():
    assert moloverlay.__version__ == version("moloverlay")
