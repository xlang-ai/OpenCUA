import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src import extract_raw


class TestFrameExtraction(unittest.TestCase):
    def test_no_image_preserves_termination_time_without_extracting_frames(self):
        with tempfile.TemporaryDirectory() as root:
            episode = Path(root) / "episode"
            episode.mkdir()
            (episode / "screen.mp4").touch()
            (episode / "task_name.json").write_text('{"task_name":"example"}')
            (episode / "metadata.json").write_text('{"video_start_timestamp":0}')
            event = dict(
                action="click",
                description="click (1,1)",
                start_time=2,
                end_time=3,
                pre_move={"start_time": 1},
            )
            for name in ("complete", "vis"):
                (episode / f"reduced_events_{name}.jsonl").write_text(json.dumps(event))

            with (
                patch.object(extract_raw, "get_duration", return_value=5) as duration,
                patch.object(
                    extract_raw, "find_loading_complete_time", return_value=(1, 2)
                ) as loading,
                patch.object(extract_raw, "find_terminate_time", return_value=(4, 5)),
                patch.object(
                    extract_raw,
                    "extract_frame_at_timestamp",
                    return_value=Image.new("RGB", (2, 2)),
                ) as read,
            ):
                without = extract_raw.process_single_directory(
                    root, "episode", load_image=False
                )
                duration.assert_called_once()
                read.assert_not_called()
                loading.assert_not_called()
                self.assertEqual(without["events"][-1]["time_stamp"], 4)
                with_images = extract_raw.process_single_directory(
                    root, "episode", load_image=True
                )
                self.assertEqual(read.call_count, 2)
                for item in with_images["events"]:
                    self.assertTrue(item["frame"].startswith("data:image/png;base64,"))
                    item["frame"] = None
                self.assertEqual(with_images, without)
