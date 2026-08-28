# Cluster Spark & Dask

> **Guida all'utilizzo del cluster distribuito per il progetto MAPD**

Il cluster è composto da:

| Ruolo | Hostname |
|---|---|
| 🖥️ **Master** | `mapd-meneguzzo-master` |
| ⚙️ **Worker 1** | `mapd-meneguzzo-worker1` |
| ⚙️ **Worker 2** | `mapd-meneguzzo-worker2` |

Sono disponibili due framework per il calcolo distribuito:

- **Apache Spark**
- **Dask**

L'ambiente Python utilizzato è l'ambiente Conda `mapd`, basato su **Python 3.12**.

> [!TIP]
> Per il normale utilizzo del cluster, partire dalla sezione **Workflow quotidiano**. Le sezioni successive descrivono l'architettura e la configurazione effettuata.

## Indice

- [1. Workflow quotidiano](#1-workflow-quotidiano)
  - [1.1 Accesso al master](#11-accesso-al-master)
  - [1.2 Avvio di Spark](#12-avvio-di-spark)
  - [1.3 Avvio di Jupyter Lab](#13-avvio-di-jupyter-lab)
  - [1.4 Utilizzo di Spark da Jupyter](#14-utilizzo-di-spark-da-jupyter)
  - [1.5 Utilizzo di Dask](#15-utilizzo-di-dask)
  - [1.6 Chiusura del lavoro](#16-chiusura-del-lavoro)
- [2. Informazioni sul cluster](#2-informazioni-sul-cluster)
  - [2.1 Architettura Spark](#21-architettura-spark)
  - [2.2 Architettura Dask](#22-architettura-dask)
  - [2.3 Nodi](#23-nodi)
  - [2.4 Porte principali](#24-porte-principali)
- [3. Ambiente Python](#3-ambiente-python)
  - [3.1 PySpark](#31-pyspark)
- [4. Spark](#4-spark)
  - [4.1 Installazione](#41-installazione)
  - [4.2 Verifica Spark](#42-verifica-spark)
- [5. Configurazione e verifiche effettuate](#5-configurazione-e-verifiche-effettuate)
  - [5.1 Cluster](#51-cluster)
  - [5.2 Ambiente Conda](#52-ambiente-conda)
  - [5.3 Spark](#53-spark)
  - [5.4 Configurazione del cluster Spark](#54-configurazione-del-cluster-spark)
  - [5.5 Verifica PySpark](#55-verifica-pyspark)
  - [5.6 Jupyter](#56-jupyter)

---

# 1. Workflow quotidiano

Questa sezione contiene la procedura da seguire normalmente per utilizzare il cluster.

## 1.1 Accesso al master

Una volta connessi al master, attivare l'ambiente Conda:

```bash
conda activate mapd
```

Controllare l'ambiente *(facoltativo)*:

```bash
echo $CONDA_DEFAULT_ENV
python --version
```

Risultato atteso:

```text
mapd
Python 3.12.x
```

---

## 1.2 Avvio di Spark

### 🖥️ Sul master

Avviare lo Spark Master:

```bash
/opt/spark/sbin/start-master.sh
```

### ⚙️ Avvio dei worker

Dal master, entrare nel primo worker:

```bash
ssh worker1
```

Sul `worker1`:

```bash
conda activate mapd
/opt/spark/sbin/start-worker.sh spark://master:7077
```

Tornare al master:

```bash
exit
```

Entrare nel secondo worker:

```bash
ssh worker2
```

Sul `worker2`:

```bash
conda activate mapd
/opt/spark/sbin/start-worker.sh spark://master:7077
```

Tornare al master:

```bash
exit
```

A questo punto dovreste essere di nuovo nel master.

> **Nota:** `ssh worker1` e `ssh worker2` servono semplicemente a spostarsi nelle VM dei worker. Dopo aver avviato il processo, `exit` permette di tornare al master.

### 🔎 Controllare che siano attivi

Dal master:

```bash
jps && ssh worker1 jps && ssh worker2 jps
```

Output atteso:

```text
xxxxx  Master
xxxxx  Worker
xxxxx  Worker
```

---

## 1.3 Avvio di Jupyter Lab

### 🖥️ Sul master

È possibile utilizzare l'alias:

```bash
jplab
```

oppure utilizzare direttamente il comando:

```bash
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

Jupyter ascolta sulla porta:

```text
8888
```

### 🌐 Apertura del tunnel SSH

Dal **computer locale**, aprire il tunnel SSH:

```bash
ssh -L 4444:10.67.22.10:8888 nmeneguz@gate.cloudveneto.it
```

Una volta aperto il tunnel, nel browser locale utilizzare:

```text
localhost:4444
```

Il percorso della connessione è quindi:

```text
Computer locale
      │
      │ SSH tunnel :4444
      ▼
gate.cloudveneto.it
      │
      ▼
10.67.22.10:8888
      │
      ▼
Jupyter sul master
```

---

## 1.4 Utilizzo di Spark da Jupyter

Nel notebook:

```python
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("NomeApplicazione")
    .master("spark://master:7077")
    .getOrCreate()
)

sc = spark.sparkContext
```

Per utilizzare il cluster è importante usare:

```python
.master("spark://master:7077")
```

e non:

```python
.master("local[*]")
```

`local[*]` esegue Spark localmente sulla macchina che sta eseguendo il driver.

Con:

```python
.master("spark://master:7077")
```

invece, il driver comunica con lo Spark Master, che coordina l'esecuzione del lavoro sugli executor presenti sui worker.

---

## 1.5 Utilizzo di Dask

Quando attivate Scheduler e Worker dovete lasciare le relative shell aperte.

Potete quindi:

- aprire più shell/terminali;
- oppure utilizzare `Ctrl+Z` e successivamente `bg` per mettere il processo in background e continuare a utilizzare la stessa shell.

### 🖥️ Scheduler sul master

Sul master:

```bash
conda activate mapd
dask scheduler
```

### ⚙️ Worker

I worker vengono avviati all'interno delle rispettive VM.

Sul `worker1`:

```bash
conda activate mapd
dask worker tcp://master:8786
```

Sul `worker2`:

```bash
conda activate mapd
dask worker tcp://master:8786
```

### 🐍 Collegamento dal notebook

Nel notebook:

```python
from dask.distributed import Client

client = Client("tcp://master:8786")
```

---

## 1.6 Chiusura del lavoro

### Dask

Per terminare lo Scheduler o un Worker Dask, se avete lasciato le shell aperte:

```text
Ctrl+C
```

Se invece avete messo i processi in background, potete utilizzare `jobs` per vedere i processi associati alla shell:

```bash
jobs
```

Un output possibile è:

```text
[1]+  Running    dask scheduler &
```

Per terminare il lavoro:

```bash
kill %1
```

dove `1` è il numero del lavoro mostrato da `jobs`.

In generale:

```bash
jobs
kill %n
```

dove `n` è il numero del lavoro.

> **Nota:** `Ctrl+Z` non termina il processo. Lo sospende. Il comando `bg` lo rimette in esecuzione in background. Per terminarlo è quindi necessario utilizzare `kill` oppure riportarlo in primo piano con `fg` e successivamente utilizzare `Ctrl+C`.

Non è necessario chiudere manualmente Dask prima di spegnere le VM: lo Scheduler e i Worker vengono terminati quando le relative VM vengono spente.

### Spark

Per terminare Spark è possibile utilizzare:

**Sul master:**

```bash
/opt/spark/sbin/stop-master.sh
```

**Sui worker:**

```bash
/opt/spark/sbin/stop-worker.sh
```

Anche i processi Spark si spengono se si spengono le VM, quindi non è necessario spegnerli ogni volta.

> **Nota:** spegnendo la VM vengono terminati i processi Spark e Dask che erano in esecuzione su quella macchina. Non è necessario eseguire ogni volta i comandi di arresto se la VM deve comunque essere spenta.

---

# 2. Informazioni sul cluster

## 2.1 Architettura Spark

```text
                    Spark Cluster
                         |
                 +-------+-------+
                 |               |
              Worker 1        Worker 2
                 |               |
             Executor        Executor
                 \               /
                  \             /
                   Spark Master
                      :7077
```

Il programma Python/Jupyter agisce come **driver**.

Il driver comunica con lo Spark Master, che assegna il lavoro agli executor presenti sui worker.

---

## 2.2 Architettura Dask

```text
                     Dask Cluster
                          |
                 +--------+--------+
                 |                 |
              Worker 1          Worker 2
                 \                 /
                  \               /
                   Dask Scheduler
                       :8786
```

Il Dask Scheduler coordina l'esecuzione del lavoro sui worker.

---

## 2.3 Nodi

| Ruolo | Hostname |
|---|---|
| **Master** | `mapd-meneguzzo-master` |
| **Worker 1** | `mapd-meneguzzo-worker1` |
| **Worker 2** | `mapd-meneguzzo-worker2` |

---

## 2.4 Porte principali

| Servizio | Porta | Nodo |
|---|---:|---|
| Spark Master | `7077` | master |
| Spark Master Web UI | `8080` | master |
| Spark Worker | `7078` | worker |
| Spark Worker Web UI | `8081` | worker |
| Dask Scheduler | `8786` | master |
| Dask Dashboard | `8787` | master |
| Jupyter Lab | `8888` | master |

---

# 3. Ambiente Python

Il progetto utilizza l'ambiente Conda:

```text
mapd
```

L'ambiente deve essere disponibile sui tre nodi e utilizzare:

```text
Python 3.12.x
```

### Verifica della versione python

```bash
conda activate mapd
python --version
```

Tutti i nodi devono utilizzare Python 3.12.

---

## 3.1 PySpark

Per PySpark vengono utilizzate le variabili:

```bash
PYSPARK_PYTHON
PYSPARK_DRIVER_PYTHON
```

Devono puntare al Python dell'ambiente `mapd`.

È possibile verificarle con:

```bash
echo $PYSPARK_PYTHON
echo $PYSPARK_DRIVER_PYTHON
```

Se necessario:

```bash
export PYSPARK_PYTHON=$(which python)
export PYSPARK_DRIVER_PYTHON=$(which python)
```

Queste variabili servono a evitare che il driver e i worker utilizzino versioni Python differenti.

PySpark richiede che driver e worker utilizzino la stessa **versione minor** di Python.

Ad esempio:

```text
Driver: Python 3.12
Worker: Python 3.12
```

è corretto, mentre:

```text
Driver: Python 3.12
Worker: Python 3.14
```

può causare:

```text
PYTHON_VERSION_MISMATCH
```

---

# 4. Spark

## 4.1 Installazione

Spark è installato in:

```text
/opt/spark
```

Le variabili d'ambiente sono configurate nel `.bashrc`:

```bash
export SPARK_HOME=/opt/spark
export PATH=$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH
```

`SPARK_HOME` indica la directory di installazione di Spark.

Il `PATH` permette di utilizzare direttamente comandi come:

```bash
spark-submit
spark-shell
pyspark
```

e gli script presenti in:

```text
/opt/spark/sbin
```

---

## 4.2 Verifica Spark

Sul master:

```bash
jps
```

Deve comparire:

```text
Master
```

Sui worker:

```bash
ssh worker1 jps
ssh worker2 jps
```

Deve comparire:

```text
Worker
```

È possibile controllare la Spark Master Web UI sulla porta:

```text
8080
```

---

# 5. Configurazione e verifiche effettuate

Questa sezione raccoglie le configurazioni effettuate e le verifiche eseguite durante la preparazione del cluster che possono tornare utili.

## 5.1 Cluster

Configurati i tre nodi:

```text
mapd-meneguzzo-master
mapd-meneguzzo-worker1
mapd-meneguzzo-worker2
```

---

## 5.2 Ambiente Conda

Configurato l'ambiente:

```text
mapd
```

con:

```text
Python 3.12
```

L'obiettivo è mantenere la stessa versione Python su master e worker.

---

## 5.3 Spark

Spark è installato manualmente in `/opt/spark` — convenzione standard su Linux per software di terze parti. L'installazione manuale ci dà anche un controllo diretto sulla versione in uso:

```text
Spark 4.0.4
```

Per le esigenze del progetto, questa è la soluzione più semplice: nessun layer aggiuntivo oltre agli script standalone (`start-master.sh`/`start-worker.sh`, vedi §1.2).

Configurate nel `.bashrc`:

```bash
export SPARK_HOME=/opt/spark
export PATH=$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH
```

Verificato il funzionamento di:

```bash
spark-submit
```

direttamente sui worker.

---

## 5.4 Configurazione del cluster Spark

Il Master Spark utilizza:

```text
spark://master:7077
```

I worker vengono collegati al Master tramite:

```bash
/opt/spark/sbin/start-worker.sh spark://master:7077
```

---

## 5.5 Verifica PySpark

Durante il setup abbiamo effettivamente incontrato il problema descritto in §3.1. La situazione era:

```text
Driver/master → Python 3.12
Worker        → Python 3.14
```

Spark partiva correttamente (gli Executor comparivano regolarmente sui worker), ma non appena doveva eseguire codice Python compariva:

```text
[PYTHON_VERSION_MISMATCH]
Python in worker has different version: 3.14
than that in driver: 3.12
```

Causa: sul worker era attivo l'ambiente Conda `base` (Python 3.14.6) invece dell'ambiente dedicato `mapd` (Python 3.12.x) — bastava non aver attivato `mapd` prima di avviare il worker.

**Soluzione:**

```bash
conda activate mapd
export PYSPARK_PYTHON=$(which python)
export PYSPARK_DRIVER_PYTHON=$(which python)
```

che punta esplicitamente a:

```text
/home/ubuntu/miniconda3/envs/mapd/bin/python
```

Infine abbiamo uniformato tutti i nodi su Python `3.12.14` esatto.

---

## 5.6 Jupyter

Jupyter Lab viene eseguito sul master con:

```bash
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

L'accesso dal computer locale avviene tramite SSH port forwarding:

```bash
ssh -L 4444:10.67.22.10:8888 nmeneguz@gate.cloudveneto.it
```

Nel browser:

```text
localhost:4444
```
