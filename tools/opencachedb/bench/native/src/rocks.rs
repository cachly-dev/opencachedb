//! RocksDB, im Prozess. Werte sind gepackt wie bei openCacheDB. Eingestellt wie `optimize_for_point_lookup`: Bloom-Filter,
//! Hash-Index im Block und ein Block-Cache, hier so groß wie die Grenze des Index von openCacheDB. Drei Dinge sind besser
//! als dort, weil sie in Vorversuchen schneller waren: der HyperClockCache (viele Leser), `pipelined_write` und
//! wiederverwendete WAL-Dateien (viele Schreiber). Nach dem Laden wird verdichtet, dann liest jeder Zugriff nur eine Ebene.

use opencachedb_hot::{Record, TenantId, UsageEvent};
use rocksdb::{
    BlockBasedOptions, Cache, DBCompressionType, DataBlockIndexType, IteratorMode, Options, WriteBatch, WriteOptions,
    DB,
};

use crate::{codec, Client, System};

pub struct Rocks {
    db: DB,
    strict: bool,
}

pub struct RocksClient<'a> {
    db: &'a DB,
    write: WriteOptions,
}

/// In `tenant_id` ist kein `:` erlaubt, der Schlüssel ist also eindeutig.
pub fn key(tenant: &TenantId, id: &str) -> Vec<u8> {
    [tenant.as_str().as_bytes(), b":", id.as_bytes()].concat()
}

impl System for Rocks {
    type Client<'a> = RocksClient<'a>;
    fn open(target: &str, strict: bool) -> Self {
        let mut o = Options::default();
        o.create_if_missing(true);
        let mut b = BlockBasedOptions::default();
        b.set_block_cache(&Cache::new_hyper_clock_cache(1 << 30, 0));
        b.set_bloom_filter(10.0, false);
        b.set_data_block_index_type(DataBlockIndexType::BinaryAndHash);
        b.set_data_block_hash_ratio(0.75);
        o.set_block_based_table_factory(&b);
        o.set_memtable_whole_key_filtering(true);
        o.set_memtable_prefix_bloom_ratio(0.02);
        o.set_enable_pipelined_write(true);
        o.set_recycle_log_file_num(4);
        o.set_compression_type(DBCompressionType::Lz4);
        o.increase_parallelism(std::thread::available_parallelism().map_or(1, |n| n.get() as i32));
        Rocks {
            db: DB::open_cf_with_opts(&o, target, [("default", o.clone())]).unwrap(),
            strict,
        }
    }
    fn client(&self) -> RocksClient<'_> {
        let mut write = WriteOptions::default();
        write.set_sync(self.strict);
        RocksClient { db: &self.db, write }
    }
    fn flush(&self) -> bool {
        self.db.flush().unwrap();
        true
    }
    fn settle(&self) {
        self.db.compact_range(None::<&[u8]>, None::<&[u8]>);
    }
    fn warm(&self) {
        assert!(self.db.iterator(IteratorMode::Start).all(|r| r.is_ok()));
    }
}

impl Client for RocksClient<'_> {
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]) {
        let mut b = WriteBatch::default();
        for r in rows {
            b.put(key(tenant, &r.id), codec::encode(&r.event).unwrap());
        }
        self.db.write_opt(b, &self.write).unwrap();
    }
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]) {
        self.insert(tenant, rows);
    }
    fn put(&mut self, tenant: &TenantId, id: &str, event: &UsageEvent) {
        let value = codec::encode(event).unwrap();
        self.db.put_opt(key(tenant, id), value, &self.write).unwrap();
    }
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent> {
        let v = self.db.get_pinned(key(tenant, id)).unwrap()?;
        Some(codec::decode(&v).unwrap())
    }
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent> {
        let keys: Vec<_> = ids.iter().map(|id| key(tenant, id)).collect();
        let cf = self.db.cf_handle("default").unwrap();
        // `ids` sind sortiert; das erspart RocksDB das Sortieren.
        let found = self.db.batched_multi_get_cf(cf, &keys, true);
        found
            .into_iter()
            .filter_map(|v| Some(codec::decode(&v.unwrap()?).unwrap()))
            .collect()
    }
    fn delete(&mut self, tenant: &TenantId, id: &str) {
        self.db.delete_opt(key(tenant, id), &self.write).unwrap();
    }
}
