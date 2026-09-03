import base64
import unittest
from unittest.mock import patch

from src.vision import balance_reader_simple


class FakeCameraManager:
    def __init__(self):
        self.frames = [
            ("serial-1", "monitor1", b"raw-monitor-1-jpeg"),
            ("serial-2", "monitor2", b"raw-monitor-2-jpeg"),
        ]

    def get_latest_jpegs(self):
        return list(self.frames)

    def get_cameras_info(self):
        return [
            {"name": name, "serial": serial, "online": True}
            for serial, name, _ in self.frames
        ]


class BalanceReaderCameraTests(unittest.TestCase):
    def test_named_camera_returns_original_jpeg_without_bottle_preprocessing(
        self,
    ):
        jpeg = balance_reader_simple.capture_manager_jpeg(
            "monitor1",
            manager_factory=FakeCameraManager,
        )

        self.assertEqual(jpeg, b"raw-monitor-1-jpeg")

    @patch("src.vision.balance_reader_simple.ask_model")
    @patch("src.vision.balance_reader_simple.capture_balance_jpeg")
    def test_read_balance_sends_independent_raw_jpeg(self, capture_jpeg, ask_model):
        capture_jpeg.return_value = b"balance-raw-jpeg"
        ask_model.return_value = "12.345"

        value = balance_reader_simple.read_balance(camera_name="monitor1")

        self.assertEqual(value, 12.345)
        capture_jpeg.assert_called_once_with(None, camera_name="monitor1")
        sent_url = ask_model.call_args.args[0]
        self.assertEqual(
            base64.b64decode(sent_url.split(",", 1)[1]),
            b"balance-raw-jpeg",
        )


if __name__ == "__main__":
    unittest.main()
