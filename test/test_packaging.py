"""Exercise the distribution build in isolation from local build and dist directories."""

import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

from packaging.version import Version


def test_wheel_contains_only_runtime_packages(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in ("setup.py", "package.sh", "VERSION", "MANIFEST.in"):
        shutil.copy(root / name, tmp_path)
    packages = {"algorithm", "spark", "tool"}
    for name in packages:
        shutil.copytree(root / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    # Reproduce both unwanted package discovery and stale files from an older build.
    for path in ("test", "build/lib/jobs"):
        (tmp_path / path).mkdir(parents=True)
        (tmp_path / path / "__init__.py").touch()

    subprocess.run(["bash", "package.sh"], cwd=tmp_path, check=True)
    wheel, = (tmp_path / "dist").glob("*.whl")
    version = Version((root / "VERSION").read_text().strip())
    metadata = f"rec_algorithm-{version}.dist-info"
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert {name.split("/")[0] for name in names} == packages | {metadata}
        assert {"spark/runner.py", "spark/publisher/recall.py", "spark/publisher/embedding.py",
                "algorithm/feature/definitions/feature.catalog.json"} <= names
        assert b"openrec-spark-recall = spark.recall.job:main" in archive.read(
            f"{metadata}/entry_points.txt"
        )
