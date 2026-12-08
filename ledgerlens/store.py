import json
import os
import sqlite3
import re
from contextlib import contextmanager,nullcontext
from pathlib import Path

DB_PATH=os.environ.get('LEDGERLENS_DB','data/ledgerlens.db')
DATABASE_URL=os.environ.get('LEDGERLENS_DATABASE_URL','')
DB_SCHEMA=os.environ.get('LEDGERLENS_DB_SCHEMA','ledgerlens')

def backend():return 'postgresql' if DATABASE_URL else 'sqlite'

class PostgresConnection:
    """Use the repository's positional SQL with psycopg's parameter binding."""
    def __init__(self,connection):self.connection=connection
    def execute(self,query,params=None):
        return self.connection.execute(query.replace('?','%s'),params)

@contextmanager
def connect():
    if DATABASE_URL:
        import psycopg
        from psycopg.rows import dict_row
        from psycopg import sql
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,62}',DB_SCHEMA) or DB_SCHEMA=='public':
            raise ValueError('Use a dedicated, non-public LedgerLens schema')
        with psycopg.connect(DATABASE_URL,row_factory=dict_row,connect_timeout=15) as conn:
            conn.execute(sql.SQL('SET LOCAL search_path TO {}').format(sql.Identifier(DB_SCHEMA)))
            yield PostgresConnection(conn)
        return
    Path(DB_PATH).parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB_PATH); conn.row_factory=sqlite3.Row
    try:
        conn.execute('PRAGMA foreign_keys=ON')
        yield conn
        conn.commit()
    except Exception:
        conn.rollback(); raise
    finally: conn.close()

def init():
    if os.environ.get('RENDER')=='true' and not DATABASE_URL:
        raise RuntimeError('Set LEDGERLENS_DATABASE_URL to the dedicated Neon database before starting on Render')
    if DATABASE_URL:
        _init_postgres()
        return
    with connect() as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS statements(id TEXT PRIMARY KEY, filename TEXT NOT NULL, source_path TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS corrections(id INTEGER PRIMARY KEY, statement_id TEXT NOT NULL REFERENCES statements(id), transaction_id TEXT NOT NULL, old_category TEXT NOT NULL, new_category TEXT NOT NULL, reason TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY, statement_id TEXT NOT NULL REFERENCES statements(id), transaction_id TEXT, signal_key TEXT UNIQUE NOT NULL, signal_type TEXT NOT NULL, severity TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open', resolution TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS incident_events(id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL REFERENCES incidents(id), old_status TEXT NOT NULL, new_status TEXT NOT NULL, note TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS aml_assessments(statement_id TEXT NOT NULL REFERENCES statements(id), transaction_id TEXT NOT NULL, model_version TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(statement_id,transaction_id,model_version));
        ''')
        columns={r['name'] for r in c.execute('PRAGMA table_info(statements)')}
        if 'customer_id' not in columns:
            c.execute('ALTER TABLE statements ADD COLUMN customer_id TEXT REFERENCES customers(id)')
        if c.execute('SELECT 1 FROM statements WHERE customer_id IS NULL LIMIT 1').fetchone():
            c.execute("INSERT OR IGNORE INTO customers(id) VALUES('UNASSIGNED')")
            c.execute("UPDATE statements SET customer_id='UNASSIGNED' WHERE customer_id IS NULL")
        c.execute('CREATE INDEX IF NOT EXISTS statements_customer_idx ON statements(customer_id)')
        c.execute('CREATE TABLE IF NOT EXISTS statement_files(statement_id TEXT PRIMARY KEY REFERENCES statements(id),content BLOB NOT NULL)')

def database_version():
    with connect() as c:
        if DATABASE_URL:return c.execute('SHOW server_version').fetchone()['server_version']
        return c.execute('SELECT sqlite_version() AS version').fetchone()['version']

def _init_postgres():
    from psycopg import sql
    timestamp="TEXT DEFAULT to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC','YYYY-MM-DD HH24:MI:SS')"
    ddl=[
        f'CREATE TABLE IF NOT EXISTS customers(id TEXT PRIMARY KEY,created_at {timestamp})',
        f'CREATE TABLE IF NOT EXISTS statements(id TEXT PRIMARY KEY,filename TEXT NOT NULL,source_path TEXT NOT NULL,payload TEXT NOT NULL,created_at {timestamp},customer_id TEXT REFERENCES customers(id))',
        f'CREATE TABLE IF NOT EXISTS corrections(id BIGSERIAL PRIMARY KEY,statement_id TEXT NOT NULL REFERENCES statements(id),transaction_id TEXT NOT NULL,old_category TEXT NOT NULL,new_category TEXT NOT NULL,reason TEXT NOT NULL,actor TEXT NOT NULL,created_at {timestamp})',
        f"CREATE TABLE IF NOT EXISTS incidents(id BIGSERIAL PRIMARY KEY,statement_id TEXT NOT NULL REFERENCES statements(id),transaction_id TEXT,signal_key TEXT UNIQUE NOT NULL,signal_type TEXT NOT NULL,severity TEXT NOT NULL,reason TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'open',resolution TEXT,created_at {timestamp},updated_at {timestamp})",
        f'CREATE TABLE IF NOT EXISTS incident_events(id BIGSERIAL PRIMARY KEY,incident_id BIGINT NOT NULL REFERENCES incidents(id),old_status TEXT NOT NULL,new_status TEXT NOT NULL,note TEXT NOT NULL,actor TEXT NOT NULL,created_at {timestamp})',
        f'CREATE TABLE IF NOT EXISTS aml_assessments(assessment_id BIGSERIAL UNIQUE,statement_id TEXT NOT NULL REFERENCES statements(id),transaction_id TEXT NOT NULL,model_version TEXT NOT NULL,payload TEXT NOT NULL,created_at {timestamp},PRIMARY KEY(statement_id,transaction_id,model_version))',
        'CREATE INDEX IF NOT EXISTS statements_customer_idx ON statements(customer_id)',
        'CREATE TABLE IF NOT EXISTS statement_files(statement_id TEXT PRIMARY KEY REFERENCES statements(id),content BYTEA NOT NULL)',
    ]
    with connect() as c:
        c.connection.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(sql.Identifier(DB_SCHEMA)))
        # Serialize concurrent starts while creating the application's own schema.
        c.execute('SELECT pg_advisory_xact_lock(hashtext(?))',(DB_SCHEMA,))
        for query in ddl:c.execute(query)

def save_source(sid,body,connection):
    connection.execute('INSERT INTO statement_files(statement_id,content) VALUES(?,?) ON CONFLICT DO NOTHING',(sid,body))

def load_source(sid):
    with connect() as c:
        row=c.execute('SELECT content FROM statement_files WHERE statement_id=?',(sid,)).fetchone()
    return bytes(row['content']) if row else None

def load(sid):
    with connect() as c:
        row=c.execute('SELECT * FROM statements WHERE id=?',(sid,)).fetchone()
        if not row: raise KeyError(sid)
        result=json.loads(row['payload']);result['customer_id']=row['customer_id']
        changes=c.execute('SELECT * FROM corrections WHERE statement_id=? ORDER BY id',(sid,)).fetchall()
    byid={t['id']:t for t in result['transactions']}
    for change in changes:
        t=byid.get(change['transaction_id'])
        if t: t.update(category=change['new_category'],corrected=True,needs_review=False,correction_reason=change['reason'])
    result['corrections']=[dict(r) for r in changes]
    return result

def save_aml(sid,assessments,connection=None):
    with (connect() if connection is None else nullcontext(connection)) as c:
        for assessment in assessments:
            tid=assessment['transaction_id'];version=assessment['model_version']
            c.execute('INSERT INTO aml_assessments(statement_id,transaction_id,model_version,payload) VALUES(?,?,?,?) ON CONFLICT DO NOTHING',(sid,tid,version,json.dumps(assessment)))
            if assessment['flagged']:
                reason=f'Potential AML risk — analyst review required. XGBoost score {assessment["model_score"]:.6f} ≥ threshold {assessment["threshold"]:.6f}. Source-currency statement inputs; not confirmed fraud. Model {version[:12]}.'
                key=f'{sid}:potential_aml_risk:{tid}:{version}'
                c.execute('INSERT INTO incidents(statement_id,transaction_id,signal_key,signal_type,severity,reason) VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING',(sid,tid,key,'potential_aml_risk','high',reason))

def load_aml(sid):
    order='assessment_id' if DATABASE_URL else 'rowid'
    with connect() as c:rows=c.execute(f'SELECT payload FROM aml_assessments WHERE statement_id=? ORDER BY {order}',(sid,)).fetchall()
    latest={}
    for row in rows:
        payload=json.loads(row['payload']);latest[payload['transaction_id']]=payload
    return latest
