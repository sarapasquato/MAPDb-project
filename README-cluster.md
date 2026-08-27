# MAPD-B — Cluster locale condiviso

Setup Docker Compose per prototipare in locale con Spark, Dask e Kafka, prima di
passare (se necessario) a un vero cluster su CloudVeneto.

## Prerequisiti

- Docker + Docker Compose installati (`docker compose version` deve funzionare)
- Almeno 6-8 GB di RAM liberi se avviate più servizi insieme

## Avvio rapido

Avviate solo quello che vi serve, usando i `--profile`:

```bash
# Solo Spark (1 master + 2 worker)
docker compose --profile spark up -d

# Solo Dask (1 scheduler + 2 worker)
docker compose --profile dask up -d

# Solo Kafka (1 broker + UI web per ispezionare i topic)
docker compose --profile kafka up -d

# Ambiente di sviluppo con Jupyter (include Spark via PySpark)
docker compose --profile jupyter up -d

# Tutto insieme (Spark + Dask + Kafka + Jupyter)
docker compose --profile all up -d
```

Per fermare tutto e ripulire i volumi:

```bash
docker compose --profile all down -v
```

## Interfacce web disponibili

| Servizio | URL | Note |
|---|---|---|
| Spark master UI | http://localhost:8080 | stato del cluster, job in corso |
| Dask dashboard | http://localhost:8787 | task graph, uso memoria/CPU |
| Kafka UI | http://localhost:8081 | ispeziona topic e messaggi |
| Jupyter Lab | http://localhost:8888 | token: `mapd` |

## Come connettersi dal codice Python

**Spark:**
```python
from pyspark.sql import SparkSession
spark = SparkSession.builder \
    .master("spark://localhost:7077") \
    .appName("MAPD-project") \
    .getOrCreate()
```
Se il codice gira *dentro* al container Jupyter (stessa rete Docker), usate
`spark://spark-master:7077` invece di `localhost`.

**Dask:**
```python
from dask.distributed import Client
client = Client("localhost:8786")   # o "dask-scheduler:8786" da dentro Jupyter
```

**Kafka (producer/consumer, es. con `kafka-python` o `confluent-kafka`):**
```python
bootstrap_servers = "localhost:9092"   # dall'host
# bootstrap_servers = "kafka:9094"      # da dentro un altro container
```

## Note

- Le immagini usano Spark `4.2`: se il vostro ambiente locale/pip usa
  `pyspark==4.1.1` (come indicato nel PDF del corso), verificate la
  compatibilità delle API usate — per il prototipo va comunque bene, ma
  tenetelo a mente se qualcosa si comporta in modo diverso da quanto
  documentato a lezione.
- Il broker Kafka gira in modalità **KRaft** (senza Zookeeper), più semplice
  da gestire.
- Questo setup è pensato per la fase di **prototipazione locale**. Per il
  deployment finale su CloudVeneto, fate riferimento alla guida ufficiale
  (VM singole o cluster Kubernetes con Spark/Kafka già pronti).
- La cartella `./notebooks` viene montata dentro Jupyter (`/home/jovyan/work`):
  mettete lì i vostri notebook così restano persistenti anche se il
  container viene ricreato.

## Struttura consigliata del repo

```
.
├── docker-compose.yaml
├── README.md
├── notebooks/          # notebook di prototipazione
├── src/
│   ├── producer/        # (se streaming) script che pubblica su Kafka
│   ├── processing/       # logica Spark/Dask
│   └── consumer/          # (se streaming) dashboard/consumer
└── data/                # dati locali di test (non committare dataset grandi!)
```
