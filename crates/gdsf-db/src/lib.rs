//! The `gdsfactory10` store: persistence for layouts.
//!
//! Owns the columnar encoding, the durable substrate, sessions and
//! transactions, versioning, and indexes. It operates on the domain types
//! from `gdsf-types`.

pub mod encode;
pub mod spatial;
pub mod store;
pub mod wire;

mod backend;

pub use backend::{Batch, MemoryHost, Rows, TableHost, TableRead};
pub use encode::{decode_cell, encode_cell, encode_cell_with, EncodeError};
pub use spatial::SpatialIndex;
pub use store::{
    clear_table_host, set_table_host, DbError, HostFactory, InsertPolicy, Session, Store,
    StoreInit, StoredCell, WriteTxn,
};
