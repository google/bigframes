# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import io
import itertools
import os
from typing import Dict

import setuptools

# Package metadata.

name = "bigframes"
description = (
    "BigQuery DataFrames -- scalable analytics and machine learning with BigQuery"
)

# Should be one of:
# 'Development Status :: 3 - Alpha'
# 'Development Status :: 4 - Beta'
# 'Development Status :: 5 - Production/Stable'
release_status = "Development Status :: 5 - Production/Stable"
dependencies = [
    # please keep these in sync with the minimum versions in testing/constraints-3.11.txt
    "aiohttp >=3.14.4",
    "certifi >=2026.10.18",
    "cloudpickle >= 2.1.0",
    "cryptography >=50.0.2",
    "fsspec >=2023.3.0",
    "gcsfs >=2023.3.0, !=2025.5.0, !=2026.2.0, !=2026.3.0",
    "geopandas >=1.0.0",
    "google-auth[pyopenssl] >=2.56.3,<3.0",
    "google-cloud-bigquery[bqstorage,pandas] >=3.47.0",
    # 2.30 needed for arrow support.
    "google-cloud-bigquery-storage >= 2.43.0, < 3.0.0",
    "google-cloud-functions >=1.25.0",
    "google-cloud-bigquery-connection >=1.23.0",
    "google-cloud-resource-manager >=1.19.0",
    "google-cloud-run >=0.16.3",
    "google-cloud-storage >=2.19.0",
    "google-crc32c >=1.8.0,<2.0.0",
    "grpc-google-iam-v1 >= 0.14.6",
    "idna >=3.15",
    "numpy >=1.24.1",
    "pandas >=1.5.3",
    "pandas-gbq >=0.26.1",
    "pillow >=13.0.0",
    "pyarrow >=23.0.1",
    "pyasn1 >=0.6.5",
    "pydata-google-auth >=1.9.1",
    "pygments >=2.20.0",
    "requests >=2.34.2",
    "setuptools >=84.1.0",
    "shapely >=2.0.0",
    "tabulate >=0.9",
    "urllib3 >=2.8.0",
    "humanize >=4.6.0",
    "matplotlib >=3.7.1",
    "db-dtypes >=1.9.0",
    # For vendored ibis-framework.
    "atpublic>=5.1,<6",
    "python-dateutil>=2.8.2,<3",
    "pytz>=2022.7",
    "toolz>=0.11,<2",
    "typing-extensions>=4.6.1,<5",
    "rich>=13.9.4,<14",
]
extras = {
    # Optional test dependencies packages. If they're missed, may skip some tests.
    "tests": [
        "freezegun >=1.5.5",
        "pytest-snapshot >=0.9.0",
        "google-cloud-bigtable >=2.30.0",
        "google-cloud-pubsub >=2.29.0",
        "opentelemetry-api >=1.45.1",
        "tzdata >=2025.2",
        "zipp >=3.19.1",
    ],
    # used for local engine
    # TODO(b/556839614): Support Polars 2.0+ once GA and breaking changes are addressed.
    "polars": ["polars >= 1.21.0, < 2.0.0"],
    "scikit-learn": ["scikit-learn>=1.8.0"],
    # Packages required for basic development flow.
    "dev": [
        "pytest >=8.4.2",
        "pre-commit >=4.6.2",
        "nox >=2026.10.20",
        "google-cloud-testutils >=1.10.1",
        "virtualenv >=21.14.13",
        "filelock >=4.2.1",
    ],
    # install anywidget for SQL
    "anywidget": [
        "anywidget>=0.9.21",
        "bleach>=6.4.0",
        "jinja2>=3.1.6",
        "jupyter-core>=5.8.1",
        "mistune>=3.3.4",
        "nbconvert>=7.17.2",
        "traitlets>=5.3.0",
    ],
}
extras["all"] = list(sorted(frozenset(itertools.chain.from_iterable(extras.values()))))

# Setup boilerplate below this line.

package_root = os.path.abspath(os.path.dirname(__file__))

readme_filename = os.path.join(package_root, "README.rst")
with io.open(readme_filename, encoding="utf-8") as readme_file:
    readme = readme_file.read()

version: Dict[str, str] = {}
with open(os.path.join(package_root, "bigframes/version.py")) as fp:
    exec(fp.read(), version)
version_id = version["__version__"]

# Only include packages under the 'bigframes' namespace. Do not include tests,
# benchmarks, etc.
packages = [
    package
    for package in setuptools.find_namespace_packages()
    if package.startswith("bigframes")
] + [
    package
    for package in setuptools.find_namespace_packages("third_party")
    if package.startswith("bigframes_vendored")
]

setuptools.setup(
    name=name,
    version=version_id,
    description=description,
    download_url="https://github.com/google/bigframes/releases",
    long_description=readme,
    long_description_content_type="text/x-rst",
    author="Google LLC",
    author_email="bigframes-feedback@google.com",
    license="Apache 2.0",
    url="https://dataframes.bigquery.dev",
    project_urls={
        "Source": "https://github.com/google/bigframes",
        "Changelog": "https://dataframes.bigquery.dev/changelog.html",
        "Issues": "https://github.com/google/bigframes/issues",
    },
    classifiers=[
        release_status,
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Operating System :: OS Independent",
        "Topic :: Internet",
    ],
    install_requires=dependencies,
    extras_require=extras,
    platforms="Posix; MacOS X; Windows",
    package_dir={
        "bigframes": "bigframes",
        "bigframes_vendored": "third_party/bigframes_vendored",
    },
    packages=packages,
    python_requires=">=3.11",
    include_package_data=True,
    zip_safe=False,
)
