from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nsight_capture
from performance_reports import summary


class NsightReportTest(unittest.TestCase):
    def test_both_arms_reach_report_without_entering_performance_measurements(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "serve-ssd" / "nsight"
            folder.mkdir(parents=True)
            arms = {}
            for side, duration in (("baseline", 21), ("candidate", 15)):
                prefix = folder / f"1-{side}"
                prefix.with_suffix(".nsys-rep").touch()
                with closing(sqlite3.connect(prefix.with_suffix(".sqlite"))) as database, database:
                    database.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end)")
                    database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?)", (duration,))
                with patch("nsight_capture.subprocess.run"):
                    arms[side] = nsight_capture.collect("nsys", prefix)
            (folder / "report.json").write_text(json.dumps({
                "diagnostic_only": True,
                "nsight_systems": {"version": "2025.3", "rounds": [{"round": 1, "arms": arms}]},
            }))

            result = summary(root, ["serve-ssd"])
            self.assertEqual(result["measurements"], [])
            profiles = result["nsight_systems"]["serve-ssd"]["rounds"][0]["arms"]
            self.assertEqual(profiles["baseline"]["activities"]["kernels"]["summed_duration_ns"], 21)
            self.assertEqual(profiles["candidate"]["activities"]["kernels"]["summed_duration_ns"], 15)

    def test_graph_execution_is_reported_without_individual_kernel_records(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory) / "graph"
            prefix.with_suffix(".nsys-rep").touch()
            with closing(sqlite3.connect(prefix.with_suffix(".sqlite"))) as database, database:
                database.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start, end)")
                database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (2, 12)")
            with patch("nsight_capture.subprocess.run"):
                profile = nsight_capture.collect("nsys", prefix)
            self.assertEqual(profile["activities"], {"graphs": {"count": 1, "summed_duration_ns": 10}})
