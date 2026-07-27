import json
import sqlite3
from typing import Dict, List, Optional
from langchain_core.documents import Document
from langchain_community.docstore.base import Docstore, AddableMixin

class SQLiteDocstore(Docstore, AddableMixin):
    """
    SQLite-based docstore to keep the RAM footprint low.
    Optimized with PRAGMA settings for faster indexing.
    """
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = None
        self._connect()

    def _connect(self):
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            # GREEN TIP: Optimization for speed/energy efficiency during batch writes
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
            self._init_db()

    def _init_db(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                page_content TEXT,
                metadata TEXT
            )
        ''')
        self.conn.commit()

    def search(self, search_term: str) -> Optional[Document]:
        self._connect()
        cursor = self.conn.cursor()
        cursor.execute('SELECT page_content, metadata FROM documents WHERE doc_id = ?', (search_term,))
        result = cursor.fetchone()
        if result:
            page_content, metadata_json = result
            return Document(page_content=page_content, metadata=json.loads(metadata_json))
        return None

    def add(self, texts: Dict[str, Document]) -> None:
        self._connect()
        cursor = self.conn.cursor()
        data = [(d_id, d.page_content, json.dumps(d.metadata)) for d_id, d in texts.items()]
        cursor.executemany('INSERT OR REPLACE INTO documents VALUES (?, ?, ?)', data)
        self.conn.commit()

    def delete(self, ids: List[str]) -> None:
        self._connect()
        self.conn.executemany('DELETE FROM documents WHERE doc_id = ?', [(i,) for i in ids])
        self.conn.commit()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['conn'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._connect()