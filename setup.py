from pathlib import Path

from setuptools import find_packages, setup

setup(
    name='rec-algorithm',
    version=Path(__file__).with_name("VERSION").read_text(encoding="utf-8").strip(),
    packages=find_packages(include=("algorithm", "algorithm.*", "spark", "spark.*", "tool", "tool.*")),
    include_package_data=True,
    package_data={'algorithm.feature.definitions': ['*.json']},
    author='xsank',
    author_email='xsank@foxmail.com',
    extras_require={
        'text': ['transformers>=4.51,<5', 'torch>=2.6', 'numpy', 'pandas'],
        'lightgbm': ['lightgbm>=4.3,<5'],
        'spark': ['pyspark==4.0.4'],
        'publish': ['redis>=5,<9', 'elasticsearch>=8,<9'],
        'cluster': [
            'pyspark==4.0.4', 'redis>=5,<9', 'elasticsearch>=8,<9',
            'pydantic>=2.7,<3', 'lightgbm>=4.3,<5',
        ],
    },
    entry_points={
        'console_scripts': [
            'openrec-spark-recall=spark.recall.job:main',
        ],
    },
)
