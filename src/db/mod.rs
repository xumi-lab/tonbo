//! Dynamic Arrow-first database surface (`DB`, `DbBuilder`) and runtime wiring.
//!
//! The database is now specialised to the dynamic Arrow `RecordBatch` layout;
//! the earlier `Mode` trait indirection has been removed to simplify the core
//! engine while we focus on a single runtime representation.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use aisle::Pruner;
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};
use fusio::{
    DynFs,
    executor::{Executor, Instant as ExecInstant, Timer},
    mem::fs::InMemoryFs,
    path::Path,
};
use futures::lock::Mutex as AsyncMutex;
use lockable::LockableHashMap;

use crate::compaction::{CompactionHandle, MinorCompactor, metrics::CompactionBackpressureSignal};
mod builder;
mod compaction;
mod error;
pub(crate) mod scan;
mod super_version;
#[cfg(all(test, feature = "tokio"))]
mod tests;
mod wal;

pub use builder::{
    AwsCreds, AwsCredsError, CasBackoffConfig, CascadeConfig, CompactionOptions, DbBuildError,
    DbBuilder, L0BackpressureConfig, ObjectSpec, S3Spec, WalConfig, wal_tuning,
};
pub use error::DBError;
pub use scan::{DEFAULT_SCAN_BATCH_ROWS, ScanBuilder, ScanSetupProfile};
pub(crate) use super_version::{SuperVersion, SuperVersionHub};
pub(crate) use wal::{TxnWalPublishContext, WalFrameRange};

#[cfg(not(test))]
use crate::observability::log_warn;
pub use crate::{
    compaction::{
        metrics::{
            CompactionMetrics, CompactionMetricsSnapshot, SstGcInspection, SstGcStatus,
            SstSweepSummary,
        },
        planner::{CompactionStrategy, LeveledPlannerConfig},
    },
    inmem::policy::{BatchesThreshold, NeverSeal, SealPolicy},
    manifest::{ManifestError, ManifestFs, ManifestReadPolicy, TableId, TableMeta, TonboManifest},
    mode::DynModeConfig,
    query::{Expr, ScalarValue},
    schema::SchemaBuilder,
    transaction::{CommitAckMode, Snapshot, SnapshotError, Transaction},
    wal::WalSyncPolicy,
};
use crate::{
    extractor::{KeyExtractError, KeyProjection},
    id::FileId,
    inmem::mutable::DynMem,
    key::KeyOwned,
    manifest::{SstEntry, VersionEdit, VersionState, WalSegmentRef},
    mvcc::{CommitClock, CommitLease, ReadView, Timestamp},
    ondisk::{
        bloom::{BloomFilterCache, default_bloom_cache},
        metadata::{ParquetMetadataCache, default_parquet_metadata_cache},
        sstable::{
            SsTable, SsTableBuilder, SsTableConfig, SsTableDescriptor, SsTableError,
            manifest_storage_path,
        },
    },
    transaction::{Snapshot as TxSnapshot, TransactionDurability, TransactionError},
    wal::{
        WalConfig as RuntimeWalConfig, WalHandle, frame::INITIAL_FRAME_SEQ, manifest_ext,
        replay::Replayer, state::WalStateHandle,
    },
};

/// Internal shared handle for the database backed by an `Arc`.
pub(crate) type DynDbHandle<FS, E> = Arc<DbInner<FS, E>>;
type PrunerCache = HashMap<String, Arc<Pruner>>;

/// Metadata about a committed database version.
///
/// Each time data is committed (via transaction or ingest), a new version is created
/// with a unique timestamp. Use [`DB::list_versions`] to enumerate historical versions,
/// and [`DB::snapshot_at`] to query the database state at a specific version.
#[derive(Debug, Clone)]
pub struct Version {
    /// The commit timestamp identifying this version.
    pub timestamp: Timestamp,
    /// Number of SST files in this version.
    pub sst_count: usize,
    /// Sum of manifest-visible SST payload bytes in this version.
    pub sst_bytes: u64,
    /// Number of compaction levels with data.
    pub level_count: usize,
}

/// Write-path timing breakdown for a single ingest operation.
///
/// Values are measured in nanoseconds and cover the major phases of
/// `ingest_with_tombstones` after the caller has already constructed the input
/// `RecordBatch`.
#[derive(Debug, Clone, Copy, Default)]
pub struct WritePathProfile {
    partition_ns: u64,
    wal_append_submit_ns: u64,
    wal_append_wait_ns: u64,
    wal_append_ns: u64,
    wal_commit_submit_ns: u64,
    wal_commit_wait_ns: u64,
    wal_commit_ns: u64,
    mutable_insert_ns: u64,
    seal_ns: u64,
    minor_compaction_ns: u64,
    total_ns: u64,
}

impl WritePathProfile {
    /// Time spent partitioning the incoming batch into upsert/delete payloads.
    pub fn partition_ns(&self) -> u64 {
        self.partition_ns
    }

    /// Time spent submitting WAL append payloads to the writer.
    pub fn wal_append_submit_ns(&self) -> u64 {
        self.wal_append_submit_ns
    }

    /// Time spent waiting for WAL append payload durable acks.
    pub fn wal_append_wait_ns(&self) -> u64 {
        self.wal_append_wait_ns
    }

    /// Time spent appending write payloads to the WAL and waiting for durable acks.
    pub fn wal_append_ns(&self) -> u64 {
        self.wal_append_ns
    }

    /// Time spent submitting the WAL commit marker to the writer.
    pub fn wal_commit_submit_ns(&self) -> u64 {
        self.wal_commit_submit_ns
    }

    /// Time spent waiting for the WAL commit marker durable ack.
    pub fn wal_commit_wait_ns(&self) -> u64 {
        self.wal_commit_wait_ns
    }

    /// Time spent writing the WAL commit marker and waiting for durability.
    pub fn wal_commit_ns(&self) -> u64 {
        self.wal_commit_ns
    }

    /// Time spent applying upserts/deletes into the mutable memtable.
    pub fn mutable_insert_ns(&self) -> u64 {
        self.mutable_insert_ns
    }

    /// Time spent evaluating and executing post-insert sealing.
    pub fn seal_ns(&self) -> u64 {
        self.seal_ns
    }

    /// Time spent in opportunistic minor compaction triggered by the ingest.
    pub fn minor_compaction_ns(&self) -> u64 {
        self.minor_compaction_ns
    }

    /// End-to-end time for the profiled ingest operation.
    pub fn total_ns(&self) -> u64 {
        self.total_ns
    }

    /// Combine two write profiles using saturating addition per field.
    #[must_use]
    pub fn saturating_add(self, other: Self) -> Self {
        Self {
            partition_ns: self.partition_ns.saturating_add(other.partition_ns),
            wal_append_submit_ns: self
                .wal_append_submit_ns
                .saturating_add(other.wal_append_submit_ns),
            wal_append_wait_ns: self
                .wal_append_wait_ns
                .saturating_add(other.wal_append_wait_ns),
            wal_append_ns: self.wal_append_ns.saturating_add(other.wal_append_ns),
            wal_commit_submit_ns: self
                .wal_commit_submit_ns
                .saturating_add(other.wal_commit_submit_ns),
            wal_commit_wait_ns: self
                .wal_commit_wait_ns
                .saturating_add(other.wal_commit_wait_ns),
            wal_commit_ns: self.wal_commit_ns.saturating_add(other.wal_commit_ns),
            mutable_insert_ns: self
                .mutable_insert_ns
                .saturating_add(other.mutable_insert_ns),
            seal_ns: self.seal_ns.saturating_add(other.seal_ns),
            minor_compaction_ns: self
                .minor_compaction_ns
                .saturating_add(other.minor_compaction_ns),
            total_ns: self.total_ns.saturating_add(other.total_ns),
        }
    }
}

fn version_from_state(state: VersionState) -> Version {
    let sst_count = state.ssts.iter().map(|level| level.len()).sum();
    let sst_bytes = state
        .ssts
        .iter()
        .flatten()
        .filter_map(|entry| entry.stats().map(|stats| stats.bytes))
        .fold(0u64, |acc, bytes| {
            acc.saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX))
        });
    Version {
        timestamp: state.commit_timestamp,
        sst_count,
        sst_bytes,
        level_count: state.ssts.iter().filter(|level| !level.is_empty()).count(),
    }
}

#[derive(Debug, Default)]
pub(crate) struct SnapshotPinRegistry {
    pins: parking_lot::Mutex<BTreeMap<Timestamp, usize>>,
}

impl SnapshotPinRegistry {
    pub(crate) fn pin(self: &Arc<Self>, manifest_ts: Timestamp) -> SnapshotPinGuard {
        let mut guard = self.pins.lock();
        let count = guard.entry(manifest_ts).or_insert(0);
        *count = count.saturating_add(1);
        drop(guard);
        SnapshotPinGuard {
            inner: Arc::new(SnapshotPinGuardInner {
                registry: Arc::clone(self),
                manifest_ts,
            }),
        }
    }

    pub(crate) fn pin_for_manifest(
        self: &Arc<Self>,
        manifest_snapshot: &crate::manifest::TableSnapshot,
    ) -> Option<SnapshotPinGuard> {
        manifest_snapshot
            .latest_version
            .as_ref()
            .map(|version| self.pin(version.commit_timestamp()))
    }

    pub(crate) fn active_versions(&self) -> Vec<Timestamp> {
        self.pins.lock().keys().copied().collect()
    }

    fn release(&self, manifest_ts: Timestamp) {
        let mut guard = self.pins.lock();
        let Some(count) = guard.get_mut(&manifest_ts) else {
            return;
        };
        if *count <= 1 {
            guard.remove(&manifest_ts);
        } else {
            *count -= 1;
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SnapshotPinGuard {
    #[allow(dead_code)]
    inner: Arc<SnapshotPinGuardInner>,
}

#[derive(Debug)]
struct SnapshotPinGuardInner {
    registry: Arc<SnapshotPinRegistry>,
    manifest_ts: Timestamp,
}

impl Drop for SnapshotPinGuardInner {
    fn drop(&mut self) {
        self.registry.release(self.manifest_ts);
    }
}

/// State bundle for opportunistic minor compaction.
struct MinorCompactionState {
    compactor: MinorCompactor,
    config: Arc<SsTableConfig>,
    lock: AsyncMutex<()>,
}

impl MinorCompactionState {
    fn new(compactor: MinorCompactor, config: Arc<SsTableConfig>) -> Self {
        Self {
            compactor,
            config,
            lock: AsyncMutex::new(()),
        }
    }

    fn set_schema(&self, schema: SchemaRef) {
        self.config.set_schema(schema);
    }

    async fn maybe_compact<FS, E>(
        &self,
        db: &DbInner<FS, E>,
    ) -> Result<Option<SsTable>, SsTableError>
    where
        FS: ManifestFs<E>,
        E: Executor + Timer + Clone,
        <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
    {
        let _guard = self.lock.lock().await;
        self.compactor
            .maybe_compact(db, Arc::clone(&self.config))
            .await
    }
}

#[derive(Clone, Copy, Debug)]
struct L0Stats {
    file_count: usize,
    total_bytes: Option<usize>,
}

struct L0StatsCache {
    stats: L0Stats,
    last_refresh: ExecInstant,
    valid: bool,
}

impl L0StatsCache {
    fn new(now: ExecInstant) -> Self {
        Self {
            stats: L0Stats {
                file_count: 0,
                total_bytes: Some(0),
            },
            last_refresh: now,
            valid: false,
        }
    }

    fn is_fresh(&self, now: ExecInstant, refresh_interval: Duration) -> bool {
        self.valid && now.saturating_duration_since(self.last_refresh) < refresh_interval
    }

    fn snapshot(&self) -> L0Stats {
        self.stats
    }

    fn update(&mut self, now: ExecInstant, stats: L0Stats) {
        self.stats = stats;
        self.last_refresh = now;
        self.valid = true;
    }
}

struct L0StatsRefreshGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> L0StatsRefreshGuard<'a> {
    fn new(flag: &'a AtomicBool) -> Self {
        Self { flag }
    }
}

impl Drop for L0StatsRefreshGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug)]
enum BackpressureDecision {
    Proceed,
    Slowdown(Duration),
    Stall(Duration),
}

impl L0BackpressureConfig {
    fn decision(&self, stats: L0Stats) -> BackpressureDecision {
        let slowdown_files = stats.file_count >= self.slowdown_files();
        let stop_files = stats.file_count >= self.stop_files();
        let slowdown_bytes = match (self.slowdown_bytes_limit(), stats.total_bytes) {
            (Some(limit), Some(total)) => total >= limit,
            _ => false,
        };
        let stop_bytes = match (self.stop_bytes_limit(), stats.total_bytes) {
            (Some(limit), Some(total)) => total >= limit,
            _ => false,
        };

        if stop_files || stop_bytes {
            return BackpressureDecision::Stall(self.stop_delay_value());
        }
        if slowdown_files || slowdown_bytes {
            return BackpressureDecision::Slowdown(self.slowdown_delay_value());
        }
        BackpressureDecision::Proceed
    }
}

/// Database handle with shared ownership.
///
/// `DB` wraps the internal database state in an `Arc`, allowing cheap cloning
/// and concurrent access. This is the primary type users interact with.
///
/// # Example
/// ```no_run
/// use std::sync::Arc;
///
/// use arrow_schema::{DataType, Field, Schema};
/// use fusio::{executor::tokio::TokioExecutor, mem::fs::InMemoryFs};
/// use tonbo::{db::DB, schema::SchemaBuilder};
///
/// #[tokio::main]
/// async fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
///     let config = SchemaBuilder::from_schema(Arc::clone(&schema))
///         .primary_key("id")
///         .build()?;
///
///     let db: DB<InMemoryFs, TokioExecutor> = DB::<InMemoryFs, TokioExecutor>::builder(config)
///         .in_memory("example-db")?
///         .build()
///         .await?;
///
///     // Clone is cheap (just Arc clone)
///     let _db2 = db.clone();
///
///     // Begin a transaction
///     let _tx = db.begin_transaction().await?;
///     Ok(())
/// }
/// ```
pub struct DB<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    inner: Arc<DbInner<FS, E>>,
}

impl<FS, E> Clone for DB<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<FS, E> DB<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    /// Create a DB from an inner handle.
    #[cfg(test)]
    #[doc(hidden)]
    pub fn from_inner(inner: Arc<DbInner<FS, E>>) -> Self {
        Self { inner }
    }

    #[cfg(not(test))]
    pub(crate) fn from_inner(inner: Arc<DbInner<FS, E>>) -> Self {
        Self { inner }
    }

    /// Access the inner handle (for internal/testing use).
    #[cfg(test)]
    #[doc(hidden)]
    pub fn inner(&self) -> &Arc<DbInner<FS, E>> {
        &self.inner
    }

    /// Consume the DB and return the inner handle (for testing).
    ///
    /// Panics if there are other references to the inner handle.
    #[cfg(test)]
    #[doc(hidden)]
    pub fn into_inner(self) -> DbInner<FS, E> {
        Arc::try_unwrap(self.inner).unwrap_or_else(|_| panic!("DB has multiple references"))
    }

    /// Begin a read-write transaction.
    ///
    /// The transaction captures a snapshot of the current database state and
    /// allows staging mutations (upserts, deletes) before committing atomically.
    pub async fn begin_transaction(&self) -> Result<Transaction<FS, E>, TransactionError> {
        let handle = Arc::clone(&self.inner);
        let snapshot = handle.begin_snapshot().await?;
        let durability = if handle.wal_handle().is_some() {
            TransactionDurability::Durable
        } else {
            TransactionDurability::Volatile
        };
        let schema = handle.current_schema();
        let delete_schema = handle.delete_schema.clone();
        let extractor = Arc::clone(handle.extractor());
        let commit_ack_mode = handle.commit_ack_mode;
        Ok(Transaction::new(
            handle,
            schema,
            delete_schema,
            extractor,
            snapshot,
            commit_ack_mode,
            durability,
        ))
    }

    /// Return the current Arrow schema for this table.
    pub fn schema(&self) -> SchemaRef {
        self.inner.current_schema()
    }

    /// Return the current logical schema version registered in the manifest for this table.
    pub fn schema_version(&self) -> u32 {
        self.inner.current_table_meta().schema_version
    }

    /// Return the table identifier assigned by the manifest catalog.
    pub fn table_id(&self) -> TableId {
        self.inner.manifest_table
    }

    /// Return the latest table metadata registered in the manifest catalog.
    pub fn table_meta(&self) -> TableMeta {
        self.inner.current_table_meta()
    }

    /// Access the underlying manifest handle for this database.
    pub fn manifest(&self) -> &TonboManifest<FS, E> {
        &self.inner.manifest
    }

    /// Returns the active [`ManifestReadPolicy`] governing snapshot reads on this database.
    pub fn manifest_read_policy(&self) -> ManifestReadPolicy {
        self.inner.manifest.read_policy()
    }

    /// Explicitly synchronize the in-memory manifest snapshot from underlying storage.
    ///
    /// When [`ManifestReadPolicy::SingleWriterCached`] is enabled, normal reads reuse the cached
    /// manifest snapshot maintained across local writes and compactions. Call this method to
    /// incorporate manifest updates published externally (for example, by another process or remote
    /// compactor) and update cached table metadata.
    pub async fn refresh_manifest_snapshot(&self) -> Result<(), SnapshotError> {
        self.inner.refresh_manifest_snapshot().await
    }

    /// Evolve the table schema online to a newer `schema_version` without rewriting existing
    /// SSTables.
    ///
    /// Existing primary key columns and their positions must remain unchanged, existing user
    /// columns that remain present must keep their `DataType`, and newly added columns must be
    /// nullable so historical rows and SSTables can be backfilled with `NULL` values on read.
    pub async fn evolve_schema(
        &self,
        new_schema: SchemaRef,
        new_schema_version: u32,
    ) -> Result<TableMeta, DBError> {
        self.inner
            .evolve_schema(new_schema, new_schema_version)
            .await
    }

    /// Begin constructing a DB through the fluent builder API.
    pub fn builder(config: DynModeConfig) -> DbBuilder {
        DbBuilder::new(config)
    }

    /// Begin a read-only snapshot for queries.
    pub async fn begin_snapshot(&self) -> Result<TxSnapshot, SnapshotError> {
        self.inner.begin_snapshot().await
    }

    /// Ingest a RecordBatch into the database (auto-commit mode).
    pub async fn ingest(&self, batch: RecordBatch) -> Result<(), DBError> {
        #[cfg(test)]
        {
            self.inner.ingest(batch).await.map_err(DBError::Key)
        }
        #[cfg(not(test))]
        {
            self.inner
                .ingest_without_minor_compaction(batch)
                .await
                .map_err(DBError::Key)?;
            DbInner::schedule_background_minor_compaction(Arc::clone(&self.inner));
            Ok(())
        }
    }

    /// Ingest a batch along with its tombstone bitmap, routing through the WAL when enabled.
    ///
    /// Each entry in `tombstones` indicates whether the corresponding row should be marked
    /// as deleted (true = delete, false = insert/update).
    pub async fn ingest_with_tombstones(
        &self,
        batch: RecordBatch,
        tombstones: Vec<bool>,
    ) -> Result<(), DBError> {
        #[cfg(test)]
        {
            self.inner
                .ingest_with_tombstones(batch, tombstones)
                .await
                .map_err(DBError::Key)
        }
        #[cfg(not(test))]
        {
            self.inner
                .ingest_with_tombstones_without_minor_compaction(batch, tombstones)
                .await
                .map_err(DBError::Key)?;
            DbInner::schedule_background_minor_compaction(Arc::clone(&self.inner));
            Ok(())
        }
    }

    /// Ingest a batch and return a write-path timing breakdown.
    pub async fn ingest_with_tombstones_with_profile(
        &self,
        batch: RecordBatch,
        tombstones: Vec<bool>,
    ) -> Result<WritePathProfile, DBError> {
        #[cfg(test)]
        {
            self.inner
                .ingest_with_tombstones_with_profile(batch, tombstones)
                .await
                .map_err(DBError::Key)
        }
        #[cfg(not(test))]
        {
            let profile = self
                .inner
                .ingest_with_tombstones_with_profile_without_minor_compaction(batch, tombstones)
                .await
                .map_err(DBError::Key)?;
            DbInner::schedule_background_minor_compaction(Arc::clone(&self.inner));
            Ok(profile)
        }
    }

    /// Start building a scan query.
    pub fn scan(&self) -> ScanBuilder<'_, FS, E> {
        ScanBuilder::new(&self.inner)
    }

    /// Whether a background compaction worker was spawned for this DB.
    #[cfg(test)]
    pub fn has_compaction_worker(&self) -> bool {
        self.inner.has_compaction_worker()
    }

    /// Open a read-only snapshot pinned to a specific historical timestamp.
    ///
    /// This enables "time travel" queries: you can read the database state as it
    /// existed at any previously committed version. Use [`list_versions`](Self::list_versions)
    /// to discover available timestamps.
    ///
    /// # Example
    /// ```ignore
    /// // Get available versions
    /// let versions = db.list_versions(10).await?;
    ///
    /// // Query at an older version
    /// if let Some(old_version) = versions.last() {
    ///     let snapshot = db.snapshot_at(old_version.timestamp).await?;
    ///     let old_data = snapshot.scan(&db).collect().await?;
    /// }
    /// ```
    pub async fn snapshot_at(&self, timestamp: Timestamp) -> Result<TxSnapshot, SnapshotError> {
        self.inner.snapshot_at(timestamp).await
    }

    /// List committed versions of the database, ordered newest-first.
    ///
    /// Each commit (via transaction or ingest) creates a new version with a unique
    /// timestamp. This method returns metadata about up to `limit` recent versions.
    ///
    /// Use the returned timestamps with [`snapshot_at`](Self::snapshot_at) to query
    /// historical data.
    ///
    /// # Example
    /// ```ignore
    /// // List the 5 most recent versions
    /// let versions = db.list_versions(5).await?;
    /// for v in &versions {
    ///     println!("Version {} has {} SSTs", v.timestamp.get(), v.sst_count);
    /// }
    /// ```
    pub async fn list_versions(&self, limit: usize) -> Result<Vec<Version>, ManifestError> {
        self.inner.list_versions(limit).await
    }

    /// Run one authorized SST sweep against the current manifest root set.
    #[doc(hidden)]
    pub async fn sweep_sst_objects(&self) -> Result<SstSweepSummary, DBError> {
        self.inner
            .sweep_manifest_ssts()
            .await
            .map_err(DBError::from)
    }

    /// Snapshot compaction metrics if this DB was configured to collect them.
    #[doc(hidden)]
    pub fn compaction_metrics_snapshot(&self) -> Option<CompactionMetricsSnapshot> {
        self.inner.compaction_metrics_snapshot()
    }

    /// Inspect staged SST GC state for the current table.
    #[doc(hidden)]
    pub async fn sst_gc_status(&self) -> Result<Option<SstGcStatus>, DBError> {
        self.inner.sst_gc_status().await.map_err(DBError::from)
    }

    /// Inspect the exact persisted SST GC plan for the current table.
    #[doc(hidden)]
    pub async fn inspect_sst_gc_plan(&self) -> Result<Option<SstGcInspection>, DBError> {
        self.inner
            .inspect_sst_gc_plan()
            .await
            .map_err(DBError::from)
    }
}

impl<E> DB<InMemoryFs, E>
where
    E: Executor + Timer + Clone + 'static,
{
    /// Create a new in-memory DB with the given configuration.
    ///
    /// This is primarily for testing and prototyping.
    #[cfg(test)]
    pub(crate) async fn new(
        config: DynModeConfig,
        executor: Arc<E>,
    ) -> Result<Self, KeyExtractError> {
        let inner = DbInner::new(config, executor).await?;
        Ok(Self::from_inner(Arc::new(inner)))
    }

    /// Create a new in-memory DB with a custom seal policy.
    #[cfg(test)]
    pub(crate) async fn new_with_policy(
        config: DynModeConfig,
        executor: Arc<E>,
        policy: Arc<dyn crate::inmem::policy::SealPolicy + Send + Sync>,
    ) -> Result<Self, KeyExtractError> {
        let mut inner = DbInner::new(config, executor).await?;
        inner.set_seal_policy(policy);
        Ok(Self::from_inner(Arc::new(inner)))
    }
}

type LockMap<K> = Arc<LockableHashMap<K, ()>>;

fn manifest_error_as_key_extract(err: ManifestError) -> KeyExtractError {
    KeyExtractError::Arrow(ArrowError::ComputeError(format!("manifest error: {err}")))
}

/// Internal database instance bound to a filesystem `FS` and executor `E`.
///
/// Users should interact with [`DB`] instead, which wraps this in an `Arc`.
/// This type is exposed for testing purposes via the `test-helpers` feature.
#[cfg(test)]
#[doc(hidden)]
pub struct DbInner<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    #[allow(dead_code)]
    pub(crate) schema: SchemaRef,
    pub(crate) delete_schema: SchemaRef,
    pub(crate) commit_ack_mode: CommitAckMode,
    /// Coordinates atomic `(mem, immutables, manifest)` SuperVersion snapshots.
    pub(crate) super_version_hub: Arc<SuperVersionHub>,
    /// Serializes seal-and-swap operations on the active mutable memtable.
    pub(crate) seal_op_lock: parking_lot::Mutex<()>,
    extractor: Arc<dyn KeyProjection>,
    delete_projection: Arc<dyn KeyProjection>,
    current_schema: parking_lot::RwLock<SchemaRef>,
    // Sealing policy (pure/lock-free) and last seal timestamp (held inside SuperVersionHub)
    policy: Arc<dyn SealPolicy + Send + Sync>,
    // Executor powering async subsystems such as the WAL.
    pub(crate) executor: Arc<E>,
    /// Unified filesystem access for SSTable reads, WAL, and other I/O operations.
    fs: Arc<dyn DynFs>,
    /// Root directory prefix for SST objects referenced by manifest paths.
    sst_root: Path,
    // Optional WAL handle when durability is enabled.
    wal: Option<WalHandle<E>>,
    /// Pending WAL configuration captured before the writer is installed.
    wal_config: Option<RuntimeWalConfig>,
    /// Static table metadata registered in the manifest (cached to survive transient catalog
    /// misses).
    table_meta: parking_lot::RwLock<TableMeta>,
    /// Monotonic commit timestamp assigned to ingests (autocommit path for now).
    commit_clock: CommitClock,
    /// Manifest handle with concrete filesystem type for static dispatch.
    manifest: TonboManifest<FS, E>,
    manifest_table: TableId,
    /// Cached bloom filters for remote SST pruning.
    bloom_cache: Arc<E::Mutex<BloomFilterCache>>,
    /// Cached Aisle pruners keyed by schema fingerprint.
    pruner_cache: Arc<E::Mutex<PrunerCache>>,
    /// Cached Parquet metadata for SST pruning.
    metadata_cache: Arc<E::Mutex<ParquetMetadataCache>>,
    /// In-process manifest-version pins held by live snapshots.
    snapshot_pins: Arc<SnapshotPinRegistry>,
    /// WAL frame bounds covering the current mutable memtable, if any.
    mutable_wal_range: Arc<Mutex<Option<WalFrameRange>>>,
    /// Per-key transactional locks (wired once transactional writes arrive).
    _key_locks: LockMap<KeyOwned>,
    /// Optional background compaction worker handle.
    compaction_worker: Option<CompactionHandle<E>>,
    /// Optional SSTable configuration shared with the background compaction worker.
    compaction_sst_config: Option<Arc<SsTableConfig>>,
    /// Optional compaction metrics observer.
    compaction_metrics: Option<Arc<crate::compaction::metrics::CompactionMetrics>>,
    /// Async gate to serialize flushes triggered by minor compaction or manual calls.
    flush_lock: AsyncMutex<()>,
    /// Optional minor compaction hook.
    minor_compaction: Option<MinorCompactionState>,
    #[cfg(not(test))]
    /// Single-flight guard for background minor compaction spawned from foreground writes.
    minor_compaction_pending: AtomicBool,
    #[cfg(not(test))]
    /// Sticky rerun flag set when writes arrive while a background minor compaction is active.
    minor_compaction_rerun: AtomicBool,
    /// Optional L0 backpressure configuration for ingest and minor compaction.
    l0_backpressure: Option<L0BackpressureConfig>,
    l0_stats_cache: AsyncMutex<L0StatsCache>,
    l0_stats_refreshing: AtomicBool,
    /// Backoff policy for compaction publish CAS conflicts.
    cas_backoff: CasBackoffConfig,
}

/// Internal database instance bound to a filesystem `FS` and executor `E`.
///
/// Users should interact with [`DB`] instead, which wraps this in an `Arc`.
#[cfg(not(test))]
pub(crate) struct DbInner<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    #[allow(dead_code)]
    pub(crate) schema: SchemaRef,
    pub(crate) delete_schema: SchemaRef,
    pub(crate) commit_ack_mode: CommitAckMode,
    /// Coordinates atomic `(mem, immutables, manifest)` SuperVersion snapshots.
    pub(crate) super_version_hub: Arc<SuperVersionHub>,
    /// Serializes seal-and-swap operations on the active mutable memtable.
    pub(crate) seal_op_lock: parking_lot::Mutex<()>,
    extractor: Arc<dyn KeyProjection>,
    delete_projection: Arc<dyn KeyProjection>,
    current_schema: parking_lot::RwLock<SchemaRef>,
    // Sealing policy (pure/lock-free) and last seal timestamp (held inside SuperVersionHub)
    policy: Arc<dyn SealPolicy + Send + Sync>,
    // Executor powering async subsystems such as the WAL.
    pub(crate) executor: Arc<E>,
    /// Unified filesystem access for SSTable reads, WAL, and other I/O operations.
    fs: Arc<dyn DynFs>,
    /// Root directory prefix for SST objects referenced by manifest paths.
    sst_root: Path,
    // Optional WAL handle when durability is enabled.
    wal: Option<WalHandle<E>>,
    /// Pending WAL configuration captured before the writer is installed.
    wal_config: Option<RuntimeWalConfig>,
    /// Static table metadata registered in the manifest (cached to survive transient catalog
    /// misses).
    table_meta: parking_lot::RwLock<TableMeta>,
    /// Monotonic commit timestamp assigned to ingests (autocommit path for now).
    commit_clock: CommitClock,
    /// Manifest handle with concrete filesystem type for static dispatch.
    manifest: TonboManifest<FS, E>,
    manifest_table: TableId,
    /// Cached bloom filters for remote SST pruning.
    bloom_cache: Arc<E::Mutex<BloomFilterCache>>,
    /// Cached Aisle pruners keyed by schema fingerprint.
    pruner_cache: Arc<E::Mutex<PrunerCache>>,
    /// Cached Parquet metadata for SST pruning.
    metadata_cache: Arc<E::Mutex<ParquetMetadataCache>>,
    /// In-process manifest-version pins held by live snapshots.
    snapshot_pins: Arc<SnapshotPinRegistry>,
    /// WAL frame bounds covering the current mutable memtable, if any.
    mutable_wal_range: Arc<Mutex<Option<WalFrameRange>>>,
    /// Per-key transactional locks (wired once transactional writes arrive).
    _key_locks: LockMap<KeyOwned>,
    /// Optional background compaction worker handle.
    compaction_worker: Option<CompactionHandle<E>>,
    /// Optional SSTable configuration shared with the background compaction worker.
    compaction_sst_config: Option<Arc<SsTableConfig>>,
    /// Optional compaction metrics observer.
    compaction_metrics: Option<Arc<crate::compaction::metrics::CompactionMetrics>>,
    /// Async gate to serialize flushes triggered by minor compaction or manual calls.
    flush_lock: AsyncMutex<()>,
    /// Optional minor compaction hook.
    minor_compaction: Option<MinorCompactionState>,
    #[cfg(not(test))]
    /// Single-flight guard for background minor compaction spawned from foreground writes.
    minor_compaction_pending: AtomicBool,
    #[cfg(not(test))]
    /// Sticky rerun flag set when writes arrive while a background minor compaction is active.
    minor_compaction_rerun: AtomicBool,
    /// Optional L0 backpressure configuration for ingest and minor compaction.
    l0_backpressure: Option<L0BackpressureConfig>,
    l0_stats_cache: AsyncMutex<L0StatsCache>,
    l0_stats_refreshing: AtomicBool,
    /// Backoff policy for compaction publish CAS conflicts.
    cas_backoff: CasBackoffConfig,
}

impl<FS, E> DbInner<FS, E>
where
    FS: ManifestFs<E>,
    E: Executor + Timer + Clone,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    #[inline]
    pub(crate) fn active_mem(&self) -> Arc<DynMem> {
        self.super_version_hub.active_mem()
    }

    /// Access the key extractor for this DB.
    pub(crate) fn extractor(&self) -> &Arc<dyn KeyProjection> {
        &self.extractor
    }

    /// Return the current Arrow schema for this table.
    pub(crate) fn current_schema(&self) -> SchemaRef {
        Arc::clone(&self.current_schema.read())
    }

    /// Return the latest cached [`TableMeta`] for this table.
    pub(crate) fn current_table_meta(&self) -> TableMeta {
        self.table_meta.read().clone()
    }

    /// Evolve the table schema online to a newer `schema_version`.
    pub(crate) async fn evolve_schema(
        &self,
        new_schema: SchemaRef,
        new_schema_version: u32,
    ) -> Result<TableMeta, DBError> {
        let current_meta = self.current_table_meta();
        if new_schema_version <= current_meta.schema_version {
            return Err(DBError::Manifest(ManifestError::CatalogConflict(
                "evolve_schema requires a strictly newer schema_version".to_string(),
            )));
        }
        self.extractor()
            .validate_schema(&new_schema)
            .map_err(DBError::Key)?;
        let current_schema = self.current_schema();
        for new_field in new_schema.fields() {
            if let Some(existing_idx) =
                crate::mode::find_matching_field_index(&current_schema, new_field)
            {
                if current_schema.field(existing_idx).data_type() != new_field.data_type() {
                    return Err(DBError::Key(KeyExtractError::SchemaMismatch {
                        expected: current_schema,
                        actual: new_schema,
                    }));
                }
            } else if !new_field.is_nullable() {
                return Err(DBError::Key(KeyExtractError::SchemaMismatch {
                    expected: current_schema,
                    actual: new_schema,
                }));
            }
        }

        let definition = crate::manifest::TableDefinition {
            name: current_meta.name.clone(),
            schema_fingerprint: crate::mode::fingerprint_schema(&new_schema),
            primary_key_columns: current_meta.primary_key_columns.clone(),
            schema_version: new_schema_version,
        };
        let updated_meta = self
            .manifest
            .register_table(&crate::id::FileIdGenerator::default(), &definition)
            .await
            .map_err(DBError::Manifest)?;

        {
            let _seal_op = self.seal_op_lock.lock();
            self.active_mem()
                .evolve_schema(Arc::clone(&new_schema))
                .map_err(DBError::Key)?;

            let current_imms = self.super_version_hub.clone_immutables_vec();
            let mut adapted = Vec::with_capacity(current_imms.len());
            for seg in &current_imms {
                adapted.push(Arc::new(
                    seg.with_adapted_schema(&new_schema).map_err(DBError::Key)?,
                ));
            }
            *self.current_schema.write() = Arc::clone(&new_schema);
            let (updated_manifest, cache_epoch) = self
                .manifest
                .try_cached_snapshot_with_epoch(self.manifest_table);
            self.super_version_hub
                .replace_immutables_and_manifest_after_evolve(
                    adapted,
                    updated_manifest,
                    cache_epoch,
                    self.manifest.is_cached(),
                );
        }

        if let Some(minor) = &self.minor_compaction {
            minor.set_schema(Arc::clone(&new_schema));
        }
        if let Some(sst_config) = &self.compaction_sst_config {
            sst_config.set_schema(Arc::clone(&new_schema));
        }

        *self.table_meta.write() = updated_meta.clone();
        Ok(updated_meta)
    }

    /// Access the delete sidecar key extractor for this DB.
    ///
    /// The delete extractor uses a key-only schema (no value columns),
    /// matching the schema of delete sidecar parquet files.
    pub(crate) fn delete_extractor(&self) -> &Arc<dyn KeyProjection> {
        &self.delete_projection
    }

    /// Access the shared bloom filter cache for pruning.
    pub(crate) fn bloom_cache(&self) -> Arc<E::Mutex<BloomFilterCache>> {
        Arc::clone(&self.bloom_cache)
    }

    /// Access the shared pruner cache for pruning.
    pub(crate) fn pruner_cache(&self) -> Arc<E::Mutex<PrunerCache>> {
        Arc::clone(&self.pruner_cache)
    }

    /// Access the shared Parquet metadata cache for pruning.
    pub(crate) fn metadata_cache(&self) -> Arc<E::Mutex<ParquetMetadataCache>> {
        Arc::clone(&self.metadata_cache)
    }

    #[allow(dead_code)]
    pub(crate) fn active_snapshot_pins(&self) -> Vec<Timestamp> {
        self.snapshot_pins.active_versions()
    }

    fn pin_snapshot_version(&self, manifest_ts: Timestamp) -> SnapshotPinGuard {
        self.snapshot_pins.pin(manifest_ts)
    }

    /// Acquire a read guard to the mutable memtable (for testing/inspection).
    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn mem_read(&self) -> crate::inmem::mutable::memtable::TestMemRef {
        crate::inmem::mutable::memtable::TestMemRef(self.active_mem())
    }

    /// Replace the mutable memtable with one that has specified batch capacity (for testing).
    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn set_mem_capacity(&mut self, capacity: usize) {
        let fresh = Arc::new(DynMem::with_capacity(
            self.current_schema(),
            Arc::clone(&self.extractor),
            Arc::clone(&self.delete_projection),
            capacity,
        ));
        self.super_version_hub.swap_active_mem_for_test(fresh);
    }

    /// Seal the mutable memtable and return the sealed segment (for testing).
    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn seal_mutable(
        &self,
    ) -> Option<crate::inmem::immutable::memtable::ImmutableMemTable> {
        let _seal_op = self.seal_op_lock.lock();
        let active = self.active_mem();
        let built = active
            .freeze_and_build_immutable()
            .expect("seal should not fail");
        if built.is_some() {
            let fresh = Arc::new(active.empty_like(self.current_schema()));
            self.super_version_hub.swap_active_mem_for_test(fresh);
        }
        built
    }

    #[cfg(test)]
    pub(crate) fn first_immutable_wal_range(&self) -> Option<WalFrameRange> {
        self.super_version_hub.first_immutable_wal_range()
    }

    #[cfg(test)]
    pub(crate) fn clear_immutables_for_test(&self) {
        self.super_version_hub.clear_immutables_for_test();
    }

    #[allow(clippy::too_many_arguments)]
    fn from_components(
        schema: SchemaRef,
        delete_schema: SchemaRef,
        commit_ack_mode: CommitAckMode,
        mem: DynMem,
        fs: Arc<dyn DynFs>,
        sst_root: Path,
        manifest: TonboManifest<FS, E>,
        manifest_table: TableId,
        table_meta: TableMeta,
        wal_config: Option<RuntimeWalConfig>,
        executor: Arc<E>,
    ) -> Self {
        let now = executor.now();
        manifest.seed_table_meta(&table_meta);
        let extractor = Arc::clone(mem.extractor());
        let delete_projection = Arc::clone(mem.delete_projection());
        let current_schema = parking_lot::RwLock::new(mem.schema());
        let (initial_manifest, manifest_cache_epoch) =
            manifest.try_cached_snapshot_with_epoch(manifest_table);
        let super_version_hub = Arc::new(SuperVersionHub::new(
            Arc::new(mem),
            initial_manifest,
            manifest_cache_epoch,
        ));
        Self {
            schema,
            delete_schema,
            commit_ack_mode,
            super_version_hub,
            seal_op_lock: parking_lot::Mutex::new(()),
            extractor,
            delete_projection,
            current_schema,
            policy: crate::inmem::policy::default_policy(),
            executor,
            fs,
            sst_root,
            wal: None,
            wal_config,
            table_meta: parking_lot::RwLock::new(table_meta),
            commit_clock: CommitClock::default(),
            manifest,
            manifest_table,
            bloom_cache: default_bloom_cache::<E>(),
            pruner_cache: Arc::new(E::mutex(HashMap::new())),
            metadata_cache: default_parquet_metadata_cache::<E>(),
            snapshot_pins: Arc::new(SnapshotPinRegistry::default()),
            mutable_wal_range: Arc::new(Mutex::new(None)),
            _key_locks: Arc::new(LockableHashMap::new()),
            compaction_worker: None,
            compaction_sst_config: None,
            compaction_metrics: None,
            flush_lock: AsyncMutex::new(()),
            minor_compaction: None,
            #[cfg(not(test))]
            minor_compaction_pending: AtomicBool::new(false),
            #[cfg(not(test))]
            minor_compaction_rerun: AtomicBool::new(false),
            l0_backpressure: None,
            l0_stats_cache: AsyncMutex::new(L0StatsCache::new(now)),
            l0_stats_refreshing: AtomicBool::new(false),
            cas_backoff: CasBackoffConfig::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn recover_with_wal_with_manifest(
        config: DynModeConfig,
        executor: Arc<E>,
        fs: Arc<dyn DynFs>,
        sst_root: Path,
        wal_cfg: RuntimeWalConfig,
        manifest: TonboManifest<FS, E>,
        manifest_table: TableId,
        table_meta: TableMeta,
    ) -> Result<Self, KeyExtractError> {
        Self::recover_with_wal_inner(
            config,
            executor,
            fs,
            sst_root,
            wal_cfg,
            manifest,
            manifest_table,
            table_meta,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn recover_with_wal_inner(
        config: DynModeConfig,
        executor: Arc<E>,
        fs: Arc<dyn DynFs>,
        sst_root: Path,
        wal_cfg: RuntimeWalConfig,
        manifest: TonboManifest<FS, E>,
        manifest_table: TableId,
        table_meta: TableMeta,
    ) -> Result<Self, KeyExtractError> {
        let state_commit_hint = if let Some(store) = wal_cfg.state_store.as_ref() {
            WalStateHandle::load(Arc::clone(store), &wal_cfg.dir)
                .await?
                .state()
                .commit_ts()
        } else {
            None
        };
        let (schema, delete_schema, commit_ack_mode, mem) = config.build()?;
        let mut db = Self::from_components(
            schema,
            delete_schema,
            commit_ack_mode,
            mem,
            fs,
            sst_root,
            manifest,
            manifest_table,
            table_meta,
            Some(wal_cfg.clone()),
            executor,
        );
        db.set_wal_config(Some(wal_cfg.clone()));

        let wal_floor = db.manifest_wal_floor().await;
        let replayer = Replayer::new(wal_cfg);
        let events = replayer
            .scan_with_floor(wal_floor.as_ref())
            .await
            .map_err(KeyExtractError::from)?;
        if events.is_empty() {
            db.set_mutable_wal_range(None);
        } else if let Some(ref floor_ref) = wal_floor {
            db.set_mutable_wal_range(Some(WalFrameRange {
                first: floor_ref.first_frame(),
                last: floor_ref.last_frame(),
            }));
        } else {
            db.set_mutable_wal_range(Some(WalFrameRange {
                first: INITIAL_FRAME_SEQ,
                last: INITIAL_FRAME_SEQ,
            }));
        }

        let last_commit_ts = db.replay_wal_events(events)?;
        let effective_commit = last_commit_ts.or(state_commit_hint);
        if let Some(ts) = effective_commit {
            db.commit_clock.advance_to_at_least(ts.saturating_add(1));
        }

        Ok(db)
    }

    /// Unified ingestion entry point for dynamic batches.
    #[cfg_attr(not(test), allow(dead_code))]
    pub async fn ingest(&self, batch: RecordBatch) -> Result<(), KeyExtractError> {
        self.ingest_impl(batch, true).await
    }

    #[cfg(not(test))]
    pub(crate) async fn ingest_without_minor_compaction(
        &self,
        batch: RecordBatch,
    ) -> Result<(), KeyExtractError> {
        self.ingest_impl(batch, false).await
    }

    async fn ingest_impl(
        &self,
        batch: RecordBatch,
        run_minor_compaction: bool,
    ) -> Result<(), KeyExtractError> {
        let batch = crate::mode::align_ingest_batch_to_schema(
            batch,
            &self.current_schema(),
            &self.extractor().key_schema(),
        )?;

        self.apply_l0_backpressure().await?;

        let commit_lease = self.begin_commit();
        let commit_ts = commit_lease.timestamp();
        let mut wal_spans: Vec<(u64, u64)> = Vec::new();
        if let Some(handle) = self.wal_handle().cloned() {
            let provisional_id = handle.next_provisional_id();
            let append_ticket = handle
                .txn_append(provisional_id, &batch, commit_ts)
                .await
                .map_err(KeyExtractError::from)?;
            let commit_ticket = handle
                .txn_commit(provisional_id, commit_ts)
                .await
                .map_err(KeyExtractError::from)?;
            for ticket in [append_ticket, commit_ticket] {
                let ack = ticket.durable().await.map_err(KeyExtractError::from)?;
                wal_spans.push((ack.first_seq, ack.last_seq));
            }
        }
        // Record WAL spans BEFORE insert that may trigger auto-seal.
        // If we record after, a sealed segment would miss the current batch's frames,
        // causing WAL GC to prematurely delete frames needed for recovery.
        for (first, last) in wal_spans {
            self.observe_mutable_wal_span(first, last);
        }
        self.insert_into_mutable(batch, commit_ts)?;
        commit_lease.publish();
        self.maybe_seal_after_insert()?;
        if run_minor_compaction {
            self.maybe_run_minor_compaction().await.map_err(|err| {
                KeyExtractError::Arrow(ArrowError::ComputeError(format!(
                    "minor compaction failed: {err}"
                )))
            })?;
        }
        Ok(())
    }

    /// Access the executor powering async subsystems.
    pub(crate) fn executor(&self) -> &Arc<E> {
        &self.executor
    }

    /// Table ID registered in the manifest for this DB.
    #[cfg(test)]
    pub fn table_id(&self) -> TableId {
        self.manifest_table
    }

    /// Open a read-only snapshot pinned to the current `(mem, immutables, manifest)` SuperVersion.
    pub async fn begin_snapshot(&self) -> Result<TxSnapshot, SnapshotError> {
        const MAX_DIRECT_SNAPSHOT_RETRIES: usize = 16;

        if self.manifest.is_cached() {
            let epoch = self.manifest.cache_epoch();
            if let Some((sv, pin, read_view)) = self.super_version_hub.try_capture_cached_with_pin(
                epoch,
                &self.snapshot_pins,
                &self.commit_clock,
            ) {
                return Ok(TxSnapshot::from_super_version(read_view, sv, pin));
            }

            let (cached, cache_epoch) = self
                .manifest
                .try_cached_snapshot_with_epoch(self.manifest_table);
            if let Some(cached) = cached {
                let (sv, pin, read_view) = self
                    .super_version_hub
                    .sync_cached_manifest_and_capture_with_pin(
                        cached,
                        cache_epoch,
                        &self.snapshot_pins,
                        &self.commit_clock,
                    );
                return Ok(TxSnapshot::from_super_version(read_view, sv, pin));
            }

            let table_meta = self.current_table_meta();
            let (loaded, cache_epoch) = self
                .manifest
                .snapshot_latest_with_fallback_and_epoch(self.manifest_table, &table_meta)
                .await?;
            let (sv, pin, read_view) = self
                .super_version_hub
                .sync_cached_manifest_and_capture_with_pin(
                    loaded,
                    cache_epoch,
                    &self.snapshot_pins,
                    &self.commit_clock,
                );
            return Ok(TxSnapshot::from_super_version(read_view, sv, pin));
        }

        let table_meta = self.current_table_meta();
        let mut last_pre = None;
        let mut last_loaded = None;
        for _ in 0..MAX_DIRECT_SNAPSHOT_RETRIES {
            let pre = self
                .super_version_hub
                .pre_direct_load_state(&self.commit_clock);
            let loaded = self
                .manifest
                .snapshot_latest_with_fallback(self.manifest_table, &table_meta)
                .await?;
            if let Some((sv, pin, read_view)) = self.super_version_hub.try_capture_direct_with_pin(
                pre.publish_seq,
                Arc::clone(&loaded),
                &self.snapshot_pins,
                &self.commit_clock,
            ) {
                return Ok(TxSnapshot::from_super_version(read_view, sv, pin));
            }
            last_pre = Some(pre);
            last_loaded = Some(loaded);
        }

        if let (Some(pre), Some(loaded)) = (last_pre, last_loaded) {
            let (sv, pin, read_view) = self.super_version_hub.capture_direct_fallback_with_pin(
                pre,
                loaded,
                &self.snapshot_pins,
            );
            return Ok(TxSnapshot::from_super_version(read_view, sv, pin));
        }

        let pre = self
            .super_version_hub
            .pre_direct_load_state(&self.commit_clock);
        let loaded = self
            .manifest
            .snapshot_latest_with_fallback(self.manifest_table, &table_meta)
            .await?;
        let (sv, pin, read_view) = self.super_version_hub.capture_direct_fallback_with_pin(
            pre,
            loaded,
            &self.snapshot_pins,
        );
        Ok(TxSnapshot::from_super_version(read_view, sv, pin))
    }

    /// Explicitly reload the latest manifest snapshot from storage and advance cached metadata.
    pub(crate) async fn refresh_manifest_snapshot(&self) -> Result<(), SnapshotError> {
        let table_meta = self.current_table_meta();
        let (snapshot, cache_epoch) = self
            .manifest
            .refresh_snapshot_with_fallback_and_epoch(self.manifest_table, &table_meta)
            .await?;
        self.super_version_hub.publish_manifest_update(
            Some(Arc::clone(&snapshot)),
            cache_epoch,
            self.manifest.is_cached(),
        );
        let mut meta_guard = self.table_meta.write();
        if snapshot._table_meta.schema_version >= meta_guard.schema_version {
            *meta_guard = snapshot._table_meta.clone();
        }
        Ok(())
    }

    /// Open a read-only snapshot pinned to a specific historical timestamp.
    ///
    /// This enables "time travel" queries: you can read the database state as it
    /// existed at any previously committed version. Use [`list_versions`](Self::list_versions)
    /// to discover available timestamps.
    ///
    /// The snapshot will load the exact SST files that existed at that version,
    /// allowing queries to see historical data even if files were later compacted away.
    ///
    /// # Example
    /// ```ignore
    /// // Get available versions
    /// let versions = db.list_versions(10).await?;
    ///
    /// // Query at an older version
    /// if let Some(old_version) = versions.last() {
    ///     let snapshot = db.snapshot_at(old_version.timestamp).await?;
    ///     let old_data = snapshot.scan(&db).collect().await?;
    /// }
    /// ```
    pub async fn snapshot_at(&self, timestamp: Timestamp) -> Result<TxSnapshot, SnapshotError> {
        // Find the version that was active at the requested timestamp.
        // List versions to find one with commit_timestamp <= requested timestamp.
        let versions = self
            .manifest
            .list_versions(self.manifest_table, 0) // 0 = unlimited
            .await?;

        // Find the version at or before the requested timestamp (versions are newest-first)
        let target_version = versions.iter().find(|v| v.commit_timestamp <= timestamp);

        if let Some(version) = target_version {
            // Pin the target manifest timestamp before loading its snapshot, so SST GC sees the
            // version as protected during the in-flight load.
            let manifest_pin = Some(self.pin_snapshot_version(version.commit_timestamp));
            let (sv_num, mem, immutables) = self.super_version_hub.capture_historical_inmem();
            let manifest_snapshot = self
                .manifest
                .snapshot_at_version(self.manifest_table, version.commit_timestamp)
                .await?;
            debug_assert_eq!(
                manifest_snapshot
                    .latest_version
                    .as_ref()
                    .map(|snapshot_version| snapshot_version.commit_timestamp()),
                Some(version.commit_timestamp)
            );
            let sv = Arc::new(SuperVersion::new(
                sv_num,
                mem,
                immutables,
                manifest_snapshot,
            ));
            Ok(TxSnapshot::from_super_version(
                ReadView::new(timestamp),
                sv,
                manifest_pin,
            ))
        } else if versions.is_empty() {
            // No committed manifest versions exist yet, so only the current in-memory/head view can
            // answer the request.
            let latest = self.begin_snapshot().await?;
            Ok(TxSnapshot::from_super_version(
                ReadView::new(timestamp),
                Arc::clone(latest.super_version()),
                latest.manifest_pin(),
            ))
        } else {
            return Err(ManifestError::VersionUnavailable {
                requested: timestamp,
                oldest_available: versions
                    .last()
                    .map(|version| version.commit_timestamp)
                    .ok_or(ManifestError::Invariant(
                        "committed manifest versions unexpectedly missing",
                    ))?,
            }
            .into());
        }
    }

    /// List committed versions of the database, ordered newest-first.
    ///
    /// Each commit (via transaction or ingest) creates a new version with a unique
    /// timestamp. This method returns metadata about up to `limit` recent versions.
    ///
    /// Use the returned timestamps with [`snapshot_at`](Self::snapshot_at) to query
    /// historical data.
    ///
    /// # Example
    /// ```ignore
    /// // List the 5 most recent versions
    /// let versions = db.list_versions(5).await?;
    /// for v in &versions {
    ///     println!("Version {} has {} SSTs", v.timestamp.get(), v.sst_count);
    /// }
    /// ```
    pub async fn list_versions(&self, limit: usize) -> Result<Vec<Version>, ManifestError> {
        let mut states = self
            .manifest
            .list_versions(self.manifest_table, limit)
            .await?;
        if states.is_empty() {
            let table_meta = self.current_table_meta();
            let snapshot = self
                .manifest
                .snapshot_latest_with_fallback(self.manifest_table, &table_meta)
                .await?;
            if let Some(latest) = snapshot.latest_version.as_ref() {
                states.push(latest.clone());
            }
        }

        Ok(states.into_iter().map(version_from_state).collect())
    }

    /// Reserve the next commit timestamp and track it in-flight until published.
    pub(crate) fn begin_commit(&self) -> CommitLease<'_> {
        self.commit_clock.begin_commit()
    }

    /// Allocate the next commit timestamp for WAL/autocommit flows.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn next_commit_ts(&self) -> Timestamp {
        self.commit_clock.alloc()
    }

    /// Number of immutable segments attached to this DB (oldest..newest).
    pub(crate) fn num_immutable_segments(&self) -> usize {
        self.super_version_hub.num_immutables()
    }

    async fn l0_stats_from_manifest(&self) -> Result<L0Stats, ManifestError> {
        let table_meta = self.current_table_meta();
        let snapshot = self
            .manifest
            .snapshot_latest_with_fallback(self.manifest_table, &table_meta)
            .await?;
        let Some(version) = snapshot.latest_version.as_ref() else {
            return Ok(L0Stats {
                file_count: 0,
                total_bytes: Some(0),
            });
        };
        let Some(level0) = version.ssts().first() else {
            return Ok(L0Stats {
                file_count: 0,
                total_bytes: Some(0),
            });
        };
        let mut total_bytes = Some(0usize);
        for entry in level0 {
            let Some(stats) = entry.stats() else {
                total_bytes = None;
                break;
            };
            total_bytes = total_bytes.map(|sum| sum.saturating_add(stats.bytes));
        }
        Ok(L0Stats {
            file_count: level0.len(),
            total_bytes,
        })
    }

    async fn l0_stats(
        &self,
        config: &L0BackpressureConfig,
        force_refresh: bool,
    ) -> Result<L0Stats, ManifestError> {
        let now = self.executor.now();
        let refresh_interval = config.stop_delay_value().max(Duration::from_millis(1));

        {
            let cache = self.l0_stats_cache.lock().await;
            if !force_refresh && cache.is_fresh(now, refresh_interval) {
                return Ok(cache.snapshot());
            }
            if self.l0_stats_refreshing.load(Ordering::Acquire) {
                return Ok(cache.snapshot());
            }
        }

        if self
            .l0_stats_refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let cache = self.l0_stats_cache.lock().await;
            return Ok(cache.snapshot());
        }
        let _refresh_guard = L0StatsRefreshGuard::new(&self.l0_stats_refreshing);

        let stats_result = self.l0_stats_from_manifest().await;
        let mut cache = self.l0_stats_cache.lock().await;
        match stats_result {
            Ok(stats) => {
                cache.update(now, stats);
                Ok(stats)
            }
            Err(err) => Err(err),
        }
    }

    async fn l0_backpressure_decision(
        &self,
        config: &L0BackpressureConfig,
        force_refresh: bool,
    ) -> Result<BackpressureDecision, ManifestError> {
        let stats = self.l0_stats(config, force_refresh).await?;
        Ok(config.decision(stats))
    }

    async fn apply_l0_backpressure(&self) -> Result<(), KeyExtractError> {
        let Some(config) = &self.l0_backpressure else {
            return Ok(());
        };
        if self.compaction_worker.is_none() {
            return Ok(());
        }
        let mut decision = self
            .l0_backpressure_decision(config, false)
            .await
            .map_err(manifest_error_as_key_extract)?;
        match decision {
            BackpressureDecision::Proceed => {}
            BackpressureDecision::Slowdown(delay) => {
                self.kick_compaction_worker();
                if let Some(metrics) = self.compaction_metrics.as_ref() {
                    metrics.record_backpressure(CompactionBackpressureSignal::Slowdown, delay);
                }
                self.executor.sleep(delay).await;
            }
            BackpressureDecision::Stall(delay) => {
                self.kick_compaction_worker();
                loop {
                    if let Some(metrics) = self.compaction_metrics.as_ref() {
                        metrics.record_backpressure(CompactionBackpressureSignal::Stall, delay);
                    }
                    self.executor.sleep(delay).await;
                    decision = self
                        .l0_backpressure_decision(config, true)
                        .await
                        .map_err(manifest_error_as_key_extract)?;
                    match decision {
                        BackpressureDecision::Stall(_) => continue,
                        BackpressureDecision::Slowdown(next_delay) => {
                            if let Some(metrics) = self.compaction_metrics.as_ref() {
                                metrics.record_backpressure(
                                    CompactionBackpressureSignal::Slowdown,
                                    next_delay,
                                );
                            }
                            self.executor.sleep(next_delay).await;
                            break;
                        }
                        BackpressureDecision::Proceed => break,
                    }
                }
            }
        }
        Ok(())
    }

    /// Best-effort minor compaction trigger based on configured policy.
    pub(crate) async fn maybe_run_minor_compaction(&self) -> Result<Option<SsTable>, SsTableError> {
        if let Some(config) = &self.l0_backpressure
            && self.compaction_worker.is_some()
        {
            match self
                .l0_backpressure_decision(config, false)
                .await
                .map_err(SsTableError::Manifest)?
            {
                BackpressureDecision::Stall(_) => {
                    self.kick_compaction_worker();
                    return Ok(None);
                }
                BackpressureDecision::Slowdown(_) | BackpressureDecision::Proceed => {}
            }
        }
        if let Some(compaction) = &self.minor_compaction {
            compaction.maybe_compact(self).await
        } else {
            Ok(None)
        }
    }

    #[cfg(not(test))]
    pub(crate) fn schedule_background_minor_compaction(db: Arc<Self>)
    where
        E: 'static,
    {
        if db.minor_compaction.is_none() {
            return;
        }
        if db
            .minor_compaction_pending
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            db.minor_compaction_rerun.store(true, Ordering::Release);
            return;
        }

        let runtime = Arc::clone(&db.executor);
        let db_for_task = Arc::clone(&db);
        runtime.spawn(async move {
            let result = db_for_task.maybe_run_minor_compaction().await;
            let rerun = db_for_task
                .minor_compaction_rerun
                .swap(false, Ordering::AcqRel);
            db_for_task
                .minor_compaction_pending
                .store(false, Ordering::Release);

            if let Err(err) = result {
                log_warn!(
                    component = "compaction",
                    event = "minor_compaction_background_failed",
                    error = ?err,
                );
            }

            if rerun {
                Self::schedule_background_minor_compaction(db_for_task);
            }
        });
    }

    /// Plan and flush immutable segments into a Parquet-backed SSTable.
    pub(crate) async fn flush_immutables_with_descriptor(
        &self,
        config: Arc<SsTableConfig>,
        descriptor: SsTableDescriptor,
    ) -> Result<SsTable, SsTableError> {
        let _guard = self.flush_lock.lock().await;
        let Some((immutables_snapshot, flush_count)) =
            self.super_version_hub.immutables_for_flush()
        else {
            return Err(SsTableError::NoImmutableSegments);
        };
        let mut builder = SsTableBuilder::new(config, descriptor);
        for seg in &immutables_snapshot {
            // Immutables are captured in seal order (oldest..newest); the SST writer
            // canonicalizes rows to key/timestamp order before persisting so scan-level
            // dedup remains deterministic across reopen/recovery boundaries.
            builder.add_immutable(seg)?;
        }
        let existing_floor = self.manifest_wal_floor().await;
        let live_floor = self.mutable_wal_range_snapshot().map(|range| range.first);
        let (wal_ids, wal_refs) = if let Some(cfg) = &self.wal_config {
            match manifest_ext::collect_wal_segment_refs(cfg, existing_floor.as_ref(), live_floor)
                .await
            {
                Ok(refs) => {
                    let wal_ids = if refs.is_empty() {
                        builder.set_wal_ids(None);
                        None
                    } else {
                        let ids: Vec<FileId> = refs.iter().map(|ref_| *ref_.file_id()).collect();
                        builder.set_wal_ids(Some(ids.clone()));
                        Some(ids)
                    };
                    (wal_ids, Some(refs))
                }
                Err(_err) => {
                    return Err(SsTableError::Manifest(ManifestError::Invariant(
                        "failed to enumerate wal segments",
                    )));
                }
            }
        } else {
            builder.set_wal_ids(None);
            (None, None)
        };

        let executor: E = (*self.executor).clone();
        match builder.finish(executor).await {
            Ok(table) => {
                let descriptor_ref = table.descriptor();
                let data_path = descriptor_ref.data_path().cloned().ok_or_else(|| {
                    SsTableError::Manifest(ManifestError::Invariant(
                        "sst descriptor missing data path",
                    ))
                })?;
                let data_path = manifest_storage_path(&self.sst_root, &data_path);
                let delete_path = descriptor_ref
                    .delete_path()
                    .cloned()
                    .map(|path| manifest_storage_path(&self.sst_root, &path));
                let stats = descriptor_ref.stats().cloned();
                let sst_entry = SstEntry::new(
                    descriptor_ref.id().clone(),
                    stats,
                    wal_ids.clone(),
                    data_path,
                    delete_path,
                );
                let mut edits = vec![VersionEdit::AddSsts {
                    level: descriptor_ref.level() as u32,
                    entries: vec![sst_entry],
                }];

                if let Some(stats) = descriptor_ref.stats()
                    && let Some(max_commit) = stats.max_commit_ts
                {
                    edits.push(VersionEdit::SetTombstoneWatermark {
                        watermark: max_commit.get(),
                    });
                }

                if let Some(refs) = wal_refs {
                    edits.push(VersionEdit::SetWalSegments { segments: refs });
                }
                let (_, committed_manifest, cache_epoch) = self
                    .manifest
                    .apply_version_edits_with_snapshot(self.manifest_table, &edits)
                    .await?;

                self.super_version_hub.complete_flush(
                    flush_count,
                    committed_manifest,
                    cache_epoch,
                    self.manifest.is_cached(),
                    self.executor.now(),
                );

                self.prune_wal_segments_below_floor().await;
                self.kick_compaction_worker();
                Ok(table)
            }
            Err(err) => Err(err),
        }
    }

    async fn manifest_wal_floor(&self) -> Option<WalSegmentRef> {
        self.manifest
            .wal_floor(self.manifest_table)
            .await
            .ok()
            .flatten()
    }

    /// Set or replace the sealing policy used by this DB.
    pub(crate) fn set_seal_policy(&mut self, policy: Arc<dyn SealPolicy + Send + Sync>) {
        self.policy = policy;
    }

    /// Access the per-key transactional lock map.
    pub(crate) fn key_locks(&self) -> &LockMap<KeyOwned> {
        &self._key_locks
    }
}

// In-memory convenience constructors.
#[cfg(test)]
impl<E> DbInner<InMemoryFs, E>
where
    E: Executor + Timer + Clone + 'static,
{
    /// Construct a new in-memory DbInner using the dynamic configuration.
    pub(crate) async fn new(
        config: DynModeConfig,
        executor: Arc<E>,
    ) -> Result<Self, KeyExtractError> {
        use crate::{
            id::FileIdGenerator, manifest::init_in_memory_manifest, mode::table_definition,
        };

        let table_definition = table_definition(&config, builder::DEFAULT_TABLE_NAME);
        let (schema, delete_schema, commit_ack_mode, mem) = config.build()?;
        let file_ids = FileIdGenerator::default();
        let manifest = init_in_memory_manifest((*executor).clone())
            .await
            .map_err(manifest_error_as_key_extract)?;
        let table_meta = manifest
            .register_table(&file_ids, &table_definition)
            .await
            .map_err(manifest_error_as_key_extract)?;
        let manifest_table = table_meta.table_id;
        let fs: Arc<dyn DynFs> = Arc::new(InMemoryFs::new());
        Ok(Self::from_components(
            schema,
            delete_schema,
            commit_ack_mode,
            mem,
            fs,
            Path::default(),
            manifest,
            manifest_table,
            table_meta,
            None,
            executor,
        ))
    }
}
