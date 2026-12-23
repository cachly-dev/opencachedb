//! Valkey und Redis über einen Unix-Socket, mit `redis-rs`. Werte sind gepackt wie bei openCacheDB, das ist kleiner und
//! schneller als JSON oder ein Hash. Ein Paket ist ein `MSET`, mehrere Schlüssel liest ein `MGET`: ein Befehl kostet den
//! Server weniger als eine Pipeline mit einzelnen, und `MSET` ist ganz oder gar nicht.

use opencachedb_hot::{Record, TenantId, UsageEvent};
use redis::{cmd, Connection};

use crate::rocks::key;
use crate::{codec, Client, System};

pub struct Resp(redis::Client);

impl System for Resp {
    type Client<'a> = Connection;
    fn open(target: &str, strict: bool) -> Self {
        let c = redis::Client::open(format!("redis+unix://{target}")).unwrap();
        let mode = if strict { "always" } else { "everysec" };
        let mut con = c.get_connection().unwrap();
        cmd("CONFIG")
            .arg("SET")
            .arg("appendfsync")
            .arg(mode)
            .exec(&mut con)
            .unwrap();
        Resp(c)
    }
    fn client(&self) -> Connection {
        self.0.get_connection().unwrap()
    }
    /// Schreibt das AOF neu, dann ist es so klein wie möglich.
    fn settle(&self) {
        let mut con = self.client();
        cmd("BGREWRITEAOF").exec(&mut con).unwrap();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let info: String = cmd("INFO").arg("persistence").query(&mut con).unwrap();
            if info.contains("aof_rewrite_in_progress:0") && info.contains("aof_rewrite_scheduled:0") {
                assert!(info.contains("aof_last_bgrewrite_status:ok"));
                return;
            }
        }
    }
}

impl Client for Connection {
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]) {
        let mut c = cmd("MSET");
        for r in rows {
            c.arg(key(tenant, &r.id)).arg(codec::encode(&r.event).unwrap());
        }
        c.exec(self).unwrap();
    }
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]) {
        self.insert(tenant, rows);
    }
    fn put(&mut self, tenant: &TenantId, id: &str, event: &UsageEvent) {
        let value = codec::encode(event).unwrap();
        cmd("SET").arg(key(tenant, id)).arg(value).exec(self).unwrap();
    }
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent> {
        let v: Option<Vec<u8>> = cmd("GET").arg(key(tenant, id)).query(self).unwrap();
        v.map(|v| codec::decode(&v).unwrap())
    }
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent> {
        let mut c = cmd("MGET");
        for id in ids {
            c.arg(key(tenant, id));
        }
        let found: Vec<Option<Vec<u8>>> = c.query(self).unwrap();
        found
            .into_iter()
            .flatten()
            .map(|v| codec::decode(&v).unwrap())
            .collect()
    }
    fn delete(&mut self, tenant: &TenantId, id: &str) {
        cmd("DEL").arg(key(tenant, id)).exec(self).unwrap();
    }
}
