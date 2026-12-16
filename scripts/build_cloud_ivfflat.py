import os
import time
import psycopg2
from dotenv import load_dotenv

load_dotenv(r'd:\WORK\VScode\Medicompare\.env')

dbname = os.getenv('PGVECTOR_DATABASE')
print(f"Connecting to database {dbname} on {os.getenv('PGVECTOR_HOST')}...")

conn = psycopg2.connect(
    host=os.getenv('PGVECTOR_HOST'),
    port=int(os.getenv('PGVECTOR_PORT', 5432)),
    dbname=dbname,
    user=os.getenv('PGVECTOR_USER'),
    password=os.getenv('PGVECTOR_PASSWORD'),
    sslmode=os.getenv('PGVECTOR_SSLMODE', 'require'),
    connect_timeout=30,
    keepalives=1,
    keepalives_idle=20,
    keepalives_interval=10,
    keepalives_count=5,
)
conn.autocommit = True
cur = conn.cursor()

print("Setting maintenance_work_mem to 256MB for fast indexing...")
cur.execute("SET maintenance_work_mem = '256MB';")

print("Starting IVFFlat index creation (lists = 2000, cosine distance) on us_label_chunks...")
start_time = time.time()

# Drop any previous partial index
cur.execute("DROP INDEX IF EXISTS us_label_chunks_embedding_ivfflat;")

# Build IVFFlat concurrently
cur.execute("""
    CREATE INDEX CONCURRENTLY IF NOT EXISTS us_label_chunks_embedding_ivfflat
    ON us_label_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 2000);
""")

elapsed = time.time() - start_time
print(f"SUCCESS: IVFFlat index built in {elapsed / 60:.2f} minutes ({elapsed:.1f} seconds)!")

cur.close()
conn.close()
