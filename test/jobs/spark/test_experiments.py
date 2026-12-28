"""Cross-day actions, retractions, user denominators and list-position integrity."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jobs.spark.analytics.command import analytics_command

try:
    from pyspark.sql import SparkSession
except ImportError:
    SparkSession = None

IDENTITY = "0a1b2c3d"


class ExperimentTest(unittest.TestCase):
    def test_command(self):
        payload = dict(date_from="2026-12-27", date_to="2026-12-28", ab_id=IDENTITY, revision=1)
        for identifier in (IDENTITY, "00000001", "EX-" + "f" * 32):
            self.assertIn(identifier, analytics_command({**payload, "ab_id": identifier}))
        for invalid in ({"revision": -1}, {"ab_id": "bad"}, {"ab_id": "123456789"},
                        {"ab_id": "1234567g"}, {"ab_id": "EX-" + IDENTITY}, {"ab_id": 12345678}):
            with self.assertRaises(ValueError):
                analytics_command({**payload, **invalid})

    @unittest.skipIf(SparkSession is None, "requires pyspark")
    def test_first_list(self):
        from jobs.spark.analytics.job import parser, run

        spark = (SparkSession.builder.master("local[2]").appName("experiment-report")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        self.addCleanup(spark.stop)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def write(folder, date, rows):
                target = root / folder / ("dt=" + date)
                target.mkdir(parents=True)
                (target / "part-0").write_text("\n".join(map(json.dumps, rows)))

            day, tomorrow = "2026-12-27", "2026-12-28"
            common = dict(schema=1, ab_id=IDENTITY, revision=1, scene="s", requestId="r",
                          graphVersion="v", runtime="default", checksum="c")
            facts = []
            for trace, user, group in [("t1", "u", "A"), ("t2", "u", "A"), ("t3", "v", "B")]:
                values = dict(common, traceId=trace, group_id=group, loggedAt=100000 + len(facts))
                facts.append(dict(values, kind="decision", subject=hashlib.sha256(user.encode()).hexdigest()))
                if trace != "t3":
                    facts.append(dict(values, kind="outcome", status="ok", items=["x"], elapsedMs=17,
                                      timedOut=False, degraded=False))
            write("exp", day, facts + facts)
            def event(key, kind, pos=1):
                return dict(eventId=key, type=kind, time=101 if kind == "expose" else 102,
                            requestId="r", traceId="t1", position=pos, scene="s", itemId="x", userId="u")
            write("events", day, [event("e", "expose"), event("c", "click"), event("c", "click"),
                                  event("x", "click", 2), event("d", "dislike")])
            write("events", tomorrow, [dict(schemaVersion=1, operation="DELETE", occurredAt=200000,
                                             data=dict(eventId="d"))])
            args = parser().parse_args(["--date-from", day, "--date-to", tomorrow, "--event-path",
                                       str(root / "events"), "--experiment-path", str(root / "exp"),
                                       "--ab-id", IDENTITY, "--revision", "1"])
            result = run(args, spark)["groups"]
            self.assertEqual([result["A"][key] for key in
                              ("users", "requests", "cards", "clicked", "converters",
                               "invalid", "dislikes", "items", "p99")], [1, 2, 1, 1, 1, 1, 0, 1, 17])
            self.assertEqual(result["B"]["users"], result["B"]["missing"])
            self.assertEqual(result["B"]["users"], 1)
