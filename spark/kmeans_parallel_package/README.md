# kmeans_parallel

A from-scratch, PySpark-based implementation of **k-means‖** (scalable
k-means++ initialization) followed by distributed **Lloyd's iteration**.

The package deliberately avoids any pre-built clustering routine (e.g.
`pyspark.ml.clustering.KMeans`): every step of the algorithm — oversampling,
weighting, local reduction, and the distributed refinement — is implemented
directly on top of RDD primitives (`map`, `filter`, `reduceByKey`, broadcast
variables).

## Package layout

```
kmeans_parallel/
├── distances.py     # shared distance utilities (used by every stage)
├── oversampling.py  # steps 1-6: build an oversampled candidate center set
├── weighting.py     # step 7: weight each candidate by points represented
├── reduction.py     # step 8: reduce candidates to k centers (local)
├── lloyd.py         # distributed Lloyd's iteration (assignment + update)
└── validation.py    # inertia computation + best-of-N runner
```

Every public function takes a Spark RDD as input (plus, where relevant,
plain numpy arrays for the local reduction step) and holds no hidden global
state. This means the exact same code works unchanged regardless of *where*
the RDD came from — a local session, a Dockerized cluster, or a multi-node
cluster — since only the way the `SparkSession` is created differs across
those environments.

## Installation

From the project root (the folder containing `pyproject.toml`):

```bash
pip install -e .
```

This installs the package in "editable" mode: changes to the source files
are picked up immediately without reinstalling, which is convenient during
development.

## Basic usage

```python
from pyspark.sql import SparkSession
from kmeans_parallel import kmeans_parallel_best_of_n, compute_inertia

spark = SparkSession.builder.appName("demo").master("local[*]").getOrCreate()
sc = spark.sparkContext

data_rdd = sc.parallelize(my_list_of_numpy_points, numSlices=8)

best_centers, best_inertia, all_inertias = kmeans_parallel_best_of_n(
    data_rdd, k=8, n_tries=10, n_rounds=5
)
print("Best inertia found:", best_inertia)
```

## Running in Docker or on a multi-node cluster

The package code itself never changes across environments. What *does*
need attention is making sure the package is importable on every executor,
not just on the driver:

* **Local mode (`local[*]`)**: no extra step needed. The driver and the
  "workers" are threads in the same process, so anything importable by the
  driver is automatically importable everywhere.

* **Dockerized standalone cluster**: if the driver (e.g. a Jupyter
  container) and the Spark workers share a mounted volume, the simplest
  approach is to install the package inside every container from that
  shared path (`pip install -e /path/to/kmeans_parallel`), or to add the
  package's parent directory to `PYTHONPATH` on every node.

* **Multi-node cluster (e.g. cloud VMs)**: the most robust option is to ship
  the package to every executor explicitly, using Spark's built-in
  mechanism for distributing Python code:

  ```python
  sc.addPyFile("kmeans_parallel.zip")
  ```

  where `kmeans_parallel.zip` is a zip archive of the `kmeans_parallel/`
  directory (e.g. produced with `zip -r kmeans_parallel.zip kmeans_parallel`
  from the project root). This ships the package to every executor's working
  directory before any job runs, so `import kmeans_parallel` succeeds on the
  workers exactly as it does on the driver. The equivalent option for
  `spark-submit` is the `--py-files kmeans_parallel.zip` command-line flag.

## Validating results

There is no single "correct" clustering to compare against exactly, since
k-means-family algorithms are randomized. The recommended way to sanity
check the implementation is to compare the inertia obtained by
`kmeans_parallel_best_of_n` (run with `n_tries` attempts) against
`sklearn.cluster.KMeans(n_init=n_tries)` on the same dataset: with the same
number of attempts, the two should reach comparable, though not
necessarily identical, final costs.
