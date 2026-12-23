//! openCacheDB, im Prozess.

use std::path::Path;

use opencachedb_hot::{Config, HotStore, Record, TenantId, UsageEvent};
use serde_json::{json, Value};

use crate::{Client, System};

pub struct Ocdb(HotStore);

impl System for Ocdb {
    type Client<'a> = &'a HotStore;
    fn open(target: &str, strict: bool) -> Self {
        assert!(strict, "openCacheDB bestätigt immer erst nach dem fsync");
        let mut cfg = Config::default();
        if let Ok(n) = std::env::var("OCDB_WAL_LANES") {
            cfg.wal_lanes = n.parse().unwrap();
        }
        Ocdb(HotStore::open(Path::new(target), cfg).unwrap())
    }
    fn client(&self) -> &HotStore {
        &self.0
    }
    fn flush(&self) -> bool {
        self.0.flush().unwrap();
        true
    }
    fn info(&self) -> Value {
        let s = self.0.stats();
        json!({"index_bytes": s.index_bytes, "entries": s.entries})
    }
}

impl Client for &HotStore {
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]) {
        self.put_batch(tenant, rows).unwrap();
    }
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]) {
        self.put_batch(tenant, rows).unwrap();
    }
    fn put(&mut self, tenant: &TenantId, id: &str, event: &UsageEvent) {
        HotStore::put(self, tenant, id, event).unwrap();
    }
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent> {
        HotStore::get(self, tenant, id)
    }
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent> {
        HotStore::get_many(self, tenant, ids).into_iter().flatten().collect()
    }
    fn delete(&mut self, tenant: &TenantId, id: &str) {
        HotStore::delete(self, tenant, id).unwrap();
    }
}
