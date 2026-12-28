"""Exercise the same partition files through business analytics and cumulative recall."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    from pyspark.sql import SparkSession
except ImportError:
    SparkSession = None


@unittest.skipIf(SparkSession is None, "requires pyspark")
class AnalyticsEventsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder.master("local[2]").appName("analytics-events").getOrCreate()
        cls.spark.sparkContext.setLogLevel("WARN")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_shared_traces_retries_and_scene_changes(self):
        from jobs.spark.analytics.job import parser, run
        from jobs.spark.common.io import read_events

        def event(identity, user="u", item="i", kind="click", scene="home", stamp=1):
            data = dict(eventId=identity, userId=user, itemId=item, traceId="same",
                        time=100, type=kind, scene=scene)
            return dict(schemaVersion=1, occurredAt=stamp, operation="INSERT", data=data)

        rows = [
            event("exposure", kind="expose"), event("first"), event("second"),
            event("first", stamp=2),  # retry
            event("third", user="v"),
            event(None, item="j"), event(None, item="j"), event("", item="k"),
            event("moved"), event("moved", scene="other", stamp=2),
            event("removed"),
            dict(schemaVersion=1, occurredAt=1, operation="DELETE", data={"eventId": "removed"}),
        ]
        with TemporaryDirectory() as directory:
            day = "2026-12-27"
            partition = Path(directory) / ("dt=" + day)
            partition.mkdir()
            (partition / "part-0").write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = parser().parse_args(["--date-from", day, "--date-to", day,
                                        "--event-path", directory, "--scene", "home"])
            metrics = run(args, self.spark)
            events = read_events(self.spark, date=day, cumulative=True, path=directory)
            self.assertNotIn("dt", events.columns)
            self.assertEqual(events.filter("scene = 'home' AND type = 'click'").count(), 5)
        self.assertEqual(metrics["summary"]["clicks"], 5)
        self.assertEqual(metrics["summary"]["click_users"], 2)
        self.assertEqual(metrics["summary"]["exposes"], 1)
        self.assertEqual(metrics["daily"][0]["clicks"], 5)
        self.assertEqual(metrics["daily"][0]["dt"], day)


if __name__ == "__main__":
    unittest.main()
