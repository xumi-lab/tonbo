use std::{
    collections::BTreeMap,
    fmt,
    ops::Bound,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
    vec,
};

use arrow_array::{
    Array, BinaryArray, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{ArrowError, SchemaRef};
use arrow_select::interleave::interleave_record_batch;
use crossbeam_skiplist::SkipMap;
use parking_lot::{RwLock, RwLockReadGuard, RwLockUpgradableReadGuard, RwLockWriteGuard};
use typed_arrow_dyn::{DynCell, DynProjection, DynRowRaw, DynSchema, DynViewError};

use super::MutableMemTableMetrics;
use crate::{
    extractor::{self, KeyExtractError, KeyProjection, map_view_err},
    inmem::{
        immutable::memtable::{
            DeleteSidecar, ImmutableIndexEntry, ImmutableMemTable, MVCC_COMMIT_COL,
            bundle_mvcc_sidecar,
        },
        policy::{MemStats, StatsProvider},
    },
    key::{KeyOwned, KeyTsOwned, KeyTsViewRaw},
    mode::{adapt_record_batch_to_schema, schema_projection_indices},
    mutation::DynMutation,
    mvcc::Timestamp,
};

#[derive(Debug)]
struct BatchAttachment {
    storage: RecordBatch,
    commit_ts: UInt64Array,
    published: AtomicBool,
}

impl BatchAttachment {
    fn new(storage: RecordBatch, commit_ts: UInt64Array) -> Self {
        Self {
            storage,
            commit_ts,
            published: AtomicBool::new(false),
        }
    }

    fn storage(&self) -> &RecordBatch {
        &self.storage
    }

    fn commit_ts(&self, row: usize) -> Timestamp {
        Timestamp::new(self.commit_ts.value(row))
    }

    fn mark_published(&self) {
        self.published.store(true, Ordering::Release);
    }

    fn is_published(&self) -> bool {
        self.published.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn into_storage(self) -> RecordBatch {
        self.storage
    }
}

#[derive(Debug)]
struct DeleteAttachment {
    keys: RecordBatch,
    commit_ts: UInt64Array,
    published: AtomicBool,
}

impl DeleteAttachment {
    fn new(keys: RecordBatch, commit_ts: UInt64Array) -> Self {
        Self {
            keys,
            commit_ts,
            published: AtomicBool::new(false),
        }
    }

    fn keys(&self) -> &RecordBatch {
        &self.keys
    }

    fn commit_ts(&self, row: usize) -> Timestamp {
        Timestamp::new(self.commit_ts.value(row))
    }

    fn mark_published(&self) {
        self.published.store(true, Ordering::Release);
    }

    fn is_published(&self) -> bool {
        self.published.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeleteRowLoc {
    batch_idx: usize,
    row_idx: usize,
}

impl DeleteRowLoc {
    fn new(batch_idx: usize, row_idx: usize) -> Self {
        Self { batch_idx, row_idx }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchRowLoc {
    batch_idx: usize,
    row_idx: usize,
}

impl BatchRowLoc {
    fn new(batch_idx: usize, row_idx: usize) -> Self {
        Self { batch_idx, row_idx }
    }
}

/// Default capacity for batch slots when not specified.
pub const DEFAULT_BATCH_CAPACITY: usize = 1024;

fn extract_fast_single_col_keys(
    extractor: &dyn KeyProjection,
    batch: &RecordBatch,
) -> Option<Result<Vec<(KeyOwned, usize)>, KeyExtractError>> {
    let indices = extractor.key_indices();
    if indices.len() != 1 {
        return None;
    }
    if let Err(e) = extractor.validate_schema(&batch.schema()) {
        return Some(Err(e));
    }
    let col_idx = indices[0];
    if col_idx >= batch.num_columns() {
        return Some(Err(KeyExtractError::ColumnOutOfBounds(
            col_idx,
            batch.num_columns(),
        )));
    }
    let col = batch.column(col_idx);
    if col.null_count() > 0 {
        return None;
    }
    let n = batch.num_rows();
    let fields = extractor.key_schema().fields().clone();

    if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let b = arr.value(r);
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::Bin(b.to_vec())),
                b.len(),
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let b = arr.value(r);
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::Bin(b.to_vec())),
                b.len(),
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let s = arr.value(r);
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::Str(s.to_owned())),
                s.len(),
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let s = arr.value(r);
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::Str(s.to_owned())),
                s.len(),
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        let vals = arr.values();
        let mut out = Vec::with_capacity(n);
        for &v in vals.iter().take(n) {
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::I64(v)),
                0,
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<UInt64Array>() {
        let vals = arr.values();
        let mut out = Vec::with_capacity(n);
        for &v in vals.iter().take(n) {
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::U64(v)),
                0,
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        let vals = arr.values();
        let mut out = Vec::with_capacity(n);
        for &v in vals.iter().take(n) {
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::I32(v)),
                0,
            ));
        }
        return Some(Ok(out));
    }
    if let Some(arr) = col.as_any().downcast_ref::<UInt32Array>() {
        let vals = arr.values();
        let mut out = Vec::with_capacity(n);
        for &v in vals.iter().take(n) {
            out.push((
                KeyOwned::from_single_cell_with_fields(fields.clone(), DynCell::U32(v)),
                0,
            ));
        }
        return Some(Ok(out));
    }

    None
}

/// Mutable state that lives behind the RwLock.
pub(crate) struct DynMemInner {
    /// MVCC index keyed by `(key, commit_ts)` (timestamp descending per key).
    index: SkipMap<KeyTsOwned, DynMutation<BatchRowLoc, DeleteRowLoc>>,
    /// Pre-allocated batch slots using write-once semantics.
    /// Each slot is written exactly once during insert, then read during scans.
    batch_slots: Box<[OnceLock<BatchAttachment>]>,
    /// Atomic cursor for reserving the next available batch slot.
    batch_cursor: AtomicUsize,
    /// Pre-allocated delete slots using write-once semantics (same pattern as batch_slots).
    delete_slots: Box<[OnceLock<DeleteAttachment>]>,
    /// Atomic cursor for reserving the next available delete slot.
    delete_cursor: AtomicUsize,
    metrics: MutableMemTableMetrics,
    min_commit_ts: AtomicU64,
    max_commit_ts: AtomicU64,
    has_commit_ts: AtomicBool,
    sealed: bool,
}

impl DynMemInner {
    fn new(capacity: usize) -> Self {
        let batch_slots: Vec<OnceLock<BatchAttachment>> =
            (0..capacity).map(|_| OnceLock::new()).collect();
        let delete_slots: Vec<OnceLock<DeleteAttachment>> =
            (0..capacity).map(|_| OnceLock::new()).collect();
        Self {
            index: SkipMap::new(),
            batch_slots: batch_slots.into_boxed_slice(),
            batch_cursor: AtomicUsize::new(0),
            delete_slots: delete_slots.into_boxed_slice(),
            delete_cursor: AtomicUsize::new(0),
            metrics: MutableMemTableMetrics::new(32),
            min_commit_ts: AtomicU64::new(u64::MAX),
            max_commit_ts: AtomicU64::new(0),
            has_commit_ts: AtomicBool::new(false),
            sealed: false,
        }
    }

    #[inline]
    fn record_commit_ts(&self, ts: Timestamp) {
        let raw = ts.get();
        self.min_commit_ts.fetch_min(raw, Ordering::AcqRel);
        self.max_commit_ts.fetch_max(raw, Ordering::AcqRel);
        self.has_commit_ts.store(true, Ordering::Release);
    }

    fn reset_commit_ts_bounds(&self) {
        self.has_commit_ts.store(false, Ordering::Release);
        self.min_commit_ts.store(u64::MAX, Ordering::Release);
        self.max_commit_ts.store(0, Ordering::Release);
    }

    /// Attempt to insert a batch. Returns `Err(())` if capacity exhausted.
    fn try_insert_batch(
        &self,
        extractor: &dyn KeyProjection,
        batch: RecordBatch,
        commit_ts_column: UInt64Array,
    ) -> Result<Result<(), KeyExtractError>, ()> {
        // Reserve a slot atomically - no global lock needed.
        let batch_id = self.batch_cursor.fetch_add(1, Ordering::SeqCst);
        if batch_id >= self.batch_slots.len() {
            // Undo the increment so we don't leak slots
            self.batch_cursor.fetch_sub(1, Ordering::SeqCst);
            return Err(()); // Capacity exhausted
        }

        // Write to our exclusively reserved slot using OnceLock.
        // This is guaranteed to succeed since we own this slot index.
        if self.batch_slots[batch_id]
            .set(BatchAttachment::new(
                batch.clone(),
                commit_ts_column.clone(),
            ))
            .is_err()
        {
            return Ok(Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "batch slot already initialized".to_string(),
            ))));
        }

        let max_ts_before = self
            .has_commit_ts
            .load(Ordering::Acquire)
            .then(|| self.max_commit_ts.load(Ordering::Acquire));

        let owned_keys = match extract_fast_single_col_keys(extractor, &batch) {
            Some(Ok(keys)) => keys,
            Some(Err(e)) => return Ok(Err(e)),
            None => {
                let row_indices: Vec<usize> = (0..batch.num_rows()).collect();
                let key_rows = match extractor.project_view(&batch, &row_indices) {
                    Ok(rows) => rows,
                    Err(e) => return Ok(Err(e)),
                };
                key_rows
                    .into_iter()
                    .map(|kr| {
                        let hs = kr.heap_size();
                        (kr.to_owned(), hs)
                    })
                    .collect()
            }
        };

        let ts_values = commit_ts_column.values();
        for (row_idx, (key_owned, key_size)) in owned_keys.into_iter().enumerate() {
            let raw_ts = ts_values[row_idx];
            let commit_ts = Timestamp::new(raw_ts);
            self.record_commit_ts(commit_ts);

            let len_before = self.index.len();
            let entry = self.index.insert(
                KeyTsOwned::new(key_owned, commit_ts),
                DynMutation::Upsert(BatchRowLoc::new(batch_id, row_idx)),
            );
            let check_prev = max_ts_before.is_some_and(|max_ts| raw_ts < max_ts);
            let has_existing = self.index.len() == len_before
                || entry
                    .next()
                    .is_some_and(|e| e.key().key() == entry.key().key())
                || (check_prev
                    && entry
                        .prev()
                        .is_some_and(|e| e.key().key() == entry.key().key()));
            self.metrics.record_write(has_existing, key_size);
        }
        if let Some(att) = self.batch_slots[batch_id].get() {
            att.mark_published();
        }
        Ok(Ok(()))
    }

    /// Attempt to insert a delete batch. Returns `Err(())` if capacity exhausted.
    fn try_insert_delete_batch(
        &self,
        delete_projection: &dyn KeyProjection,
        batch: RecordBatch,
    ) -> Result<Result<(), KeyExtractError>, ()> {
        if batch.num_rows() == 0 {
            return Ok(Ok(()));
        }

        let commit_idx = match batch
            .schema()
            .fields()
            .iter()
            .position(|field| field.name() == MVCC_COMMIT_COL)
        {
            Some(idx) => idx,
            None => {
                return Ok(Err(KeyExtractError::NoSuchField {
                    name: MVCC_COMMIT_COL.to_string(),
                }));
            }
        };

        let commit_array = match batch
            .column(commit_idx)
            .as_any()
            .downcast_ref::<UInt64Array>()
        {
            Some(arr) => arr.clone(),
            None => {
                return Ok(Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                    format!("{MVCC_COMMIT_COL} column not UInt64"),
                ))));
            }
        };

        if commit_array.len() != batch.num_rows() {
            return Ok(Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column length mismatch delete batch".to_string(),
            ))));
        }
        if commit_array.null_count() > 0 {
            return Ok(Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column contained null".to_string(),
            ))));
        }

        // Reserve a delete slot atomically (lock-free).
        let slot_idx = self.delete_cursor.fetch_add(1, Ordering::SeqCst);
        if slot_idx >= self.delete_slots.len() {
            self.delete_cursor.fetch_sub(1, Ordering::SeqCst);
            return Err(()); // Capacity exhausted
        }

        let max_ts_before = self
            .has_commit_ts
            .load(Ordering::Acquire)
            .then(|| self.max_commit_ts.load(Ordering::Acquire));

        let owned_keys = match extract_fast_single_col_keys(delete_projection, &batch) {
            Some(Ok(keys)) => keys,
            Some(Err(e)) => return Ok(Err(e)),
            None => {
                let row_indices: Vec<usize> = (0..batch.num_rows()).collect();
                let key_rows = match delete_projection.project_view(&batch, &row_indices) {
                    Ok(rows) => rows,
                    Err(e) => return Ok(Err(e)),
                };
                key_rows
                    .into_iter()
                    .map(|kr| {
                        let hs = kr.heap_size();
                        (kr.to_owned(), hs)
                    })
                    .collect()
            }
        };
        let key_schema = delete_projection.key_schema();
        let key_columns = (0..batch.num_columns())
            .filter(|idx| *idx != commit_idx)
            .map(|idx| batch.column(idx).clone())
            .collect();
        let key_batch = match RecordBatch::try_new(key_schema, key_columns) {
            Ok(b) => b,
            Err(e) => return Ok(Err(KeyExtractError::Arrow(e))),
        };
        let attachment = DeleteAttachment::new(key_batch, commit_array.clone());

        // Write once via OnceLock (no concurrent writes to same slot).
        if self.delete_slots[slot_idx].set(attachment).is_err() {
            return Ok(Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "delete slot already initialized".to_string(),
            ))));
        }

        let ts_values = commit_array.values();
        for (row_idx, (key_owned, key_size)) in owned_keys.into_iter().enumerate() {
            let raw_ts = ts_values[row_idx];
            let commit_ts = Timestamp::new(raw_ts);
            self.record_commit_ts(commit_ts);

            let len_before = self.index.len();
            let entry = self.index.insert(
                KeyTsOwned::new(key_owned, commit_ts),
                DynMutation::Delete(DeleteRowLoc::new(slot_idx, row_idx)),
            );
            let check_prev = max_ts_before.is_some_and(|max_ts| raw_ts < max_ts);
            let has_existing = self.index.len() == len_before
                || entry
                    .next()
                    .is_some_and(|e| e.key().key() == entry.key().key())
                || (check_prev
                    && entry
                        .prev()
                        .is_some_and(|e| e.key().key() == entry.key().key()));
            self.metrics.record_write(has_existing, key_size);
        }
        if let Some(att) = self.delete_slots[slot_idx].get() {
            att.mark_published();
        }
        Ok(Ok(()))
    }

    /// Build an `ImmutableMemTable` snapshot without mutating this `DynMemInner`.
    fn build_immutable(
        &self,
        schema: &SchemaRef,
        extractor: &dyn KeyProjection,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        if self.index.is_empty() {
            return Ok(None);
        }

        // SkipMap iteration is already sorted by KeyTsOwned's Ord impl:
        // (key ascending, timestamp descending).
        let entry_count = self.index.len();

        let mut adapted_upsert_slots: Vec<Option<usize>> = vec![None; self.batch_slots.len()];
        let mut adapted_upsert_batches: Vec<RecordBatch> = Vec::new();
        let mut upsert_indices: Vec<(usize, usize)> = Vec::with_capacity(entry_count);

        let mut dense_delete_slots: Vec<Option<usize>> = vec![None; self.delete_slots.len()];
        let mut dense_delete_batches: Vec<RecordBatch> = Vec::new();
        let mut delete_indices: Vec<(usize, usize)> = Vec::new();

        let mut commit_ts = Vec::with_capacity(entry_count);
        let mut tombstone = Vec::with_capacity(entry_count);
        let mut delete_commit_ts = Vec::new();

        enum EntryKind {
            Upsert,
            Delete,
        }
        let mut entry_metadata: Vec<(Timestamp, EntryKind)> = Vec::with_capacity(entry_count);

        for entry in self.index.iter() {
            let view = entry.key();
            let mutation = entry.value();
            let ts = view.timestamp();
            match mutation {
                DynMutation::Upsert(loc) => {
                    let attachment = self
                        .batch_slots
                        .get(loc.batch_idx)
                        .and_then(OnceLock::get)
                        .ok_or_else(|| {
                            KeyExtractError::Arrow(ArrowError::ComputeError(
                                "batch slot must be initialized for indexed entry".to_string(),
                            ))
                        })?;
                    let dense_idx = match adapted_upsert_slots[loc.batch_idx] {
                        Some(idx) => idx,
                        None => {
                            let adapted =
                                adapt_record_batch_to_schema(attachment.storage(), schema)?;
                            let idx = adapted_upsert_batches.len();
                            adapted_upsert_batches.push(adapted);
                            adapted_upsert_slots[loc.batch_idx] = Some(idx);
                            idx
                        }
                    };
                    upsert_indices.push((dense_idx, loc.row_idx));
                    let attachment_commit = attachment.commit_ts(loc.row_idx);
                    debug_assert_eq!(attachment_commit, ts);
                    commit_ts.push(attachment_commit);
                    tombstone.push(false);
                    entry_metadata.push((ts, EntryKind::Upsert));
                }
                DynMutation::Delete(loc) => {
                    let attachment = self
                        .delete_slots
                        .get(loc.batch_idx)
                        .and_then(OnceLock::get)
                        .ok_or_else(|| {
                            KeyExtractError::Arrow(ArrowError::ComputeError(
                                "delete slot must be initialized for indexed entry".to_string(),
                            ))
                        })?;
                    let dense_idx = match dense_delete_slots[loc.batch_idx] {
                        Some(idx) => idx,
                        None => {
                            let idx = dense_delete_batches.len();
                            dense_delete_batches.push(attachment.keys().clone());
                            dense_delete_slots[loc.batch_idx] = Some(idx);
                            idx
                        }
                    };
                    delete_indices.push((dense_idx, loc.row_idx));
                    let attachment_commit = attachment.commit_ts(loc.row_idx);
                    debug_assert_eq!(attachment_commit, ts);
                    delete_commit_ts.push(attachment_commit);
                    entry_metadata.push((ts, EntryKind::Delete));
                }
            }
        }

        let batch = if upsert_indices.is_empty() {
            RecordBatch::new_empty(schema.clone())
        } else {
            let batch_refs: Vec<&RecordBatch> = adapted_upsert_batches.iter().collect();
            interleave_record_batch(&batch_refs, &upsert_indices)?
        };
        let (batch, mvcc) = bundle_mvcc_sidecar(batch, commit_ts, tombstone)?;
        let row_indices: Vec<usize> = (0..batch.num_rows()).collect();
        let upsert_key_rows = extractor.project_view(&batch, &row_indices)?;

        let key_schema = extractor.key_schema();
        let delete_batch = if delete_indices.is_empty() {
            RecordBatch::new_empty(key_schema.clone())
        } else {
            let delete_refs: Vec<&RecordBatch> = dense_delete_batches.iter().collect();
            interleave_record_batch(&delete_refs, &delete_indices)?
        };
        let delete_sidecar = DeleteSidecar::new(delete_batch, delete_commit_ts);
        let delete_key_rows = if delete_sidecar.is_empty() {
            Vec::new()
        } else {
            let identity_indices: Vec<usize> = (0..key_schema.fields().len()).collect();
            let identity_projection =
                extractor::projection_for_columns(key_schema.clone(), identity_indices)?;
            let delete_row_indices: Vec<usize> =
                (0..delete_sidecar.key_batch().num_rows()).collect();
            identity_projection.project_view(delete_sidecar.key_batch(), &delete_row_indices)?
        };

        // Build composite index from metadata collected in the first pass.
        let mut composite_index: BTreeMap<KeyTsViewRaw, ImmutableIndexEntry> = BTreeMap::new();
        let mut upsert_row = 0u32;
        let mut delete_row = 0u32;
        for (commit, kind) in entry_metadata.into_iter() {
            match kind {
                EntryKind::Upsert => {
                    let row_usize = upsert_row as usize;
                    let key_row = upsert_key_rows
                        .get(row_usize)
                        .ok_or(KeyExtractError::RowOutOfBounds(
                            row_usize,
                            upsert_key_rows.len(),
                        ))?
                        .clone();
                    let key_view = KeyTsViewRaw::new(key_row, commit);
                    composite_index.insert(key_view, ImmutableIndexEntry::Row(upsert_row));
                    upsert_row += 1;
                }
                EntryKind::Delete => {
                    let row_usize = delete_row as usize;
                    let key_row = delete_key_rows
                        .get(row_usize)
                        .ok_or(KeyExtractError::RowOutOfBounds(
                            row_usize,
                            delete_key_rows.len(),
                        ))?
                        .clone();
                    let key_view = KeyTsViewRaw::new(key_row, commit);
                    composite_index.insert(key_view, ImmutableIndexEntry::Delete);
                    delete_row += 1;
                }
            }
        }

        Ok(Some(ImmutableMemTable::new(
            batch,
            composite_index,
            mvcc,
            delete_sidecar,
        )))
    }

    /// Seal into immutable, resetting this inner state.
    fn seal(
        &mut self,
        schema: &SchemaRef,
        extractor: &dyn KeyProjection,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        let Some(immutable) = self.build_immutable(schema, extractor)? else {
            return Ok(None);
        };

        self.index = SkipMap::new();

        // Reset batch slots by replacing with fresh OnceLocks.
        let capacity = self.batch_slots.len();
        let fresh_batch_slots: Vec<OnceLock<BatchAttachment>> =
            (0..capacity).map(|_| OnceLock::new()).collect();
        self.batch_slots = fresh_batch_slots.into_boxed_slice();
        self.batch_cursor.store(0, Ordering::SeqCst);

        // Reset delete slots by replacing with fresh OnceLocks.
        let delete_capacity = self.delete_slots.len();
        let fresh_delete_slots: Vec<OnceLock<DeleteAttachment>> =
            (0..delete_capacity).map(|_| OnceLock::new()).collect();
        self.delete_slots = fresh_delete_slots.into_boxed_slice();
        self.delete_cursor.store(0, Ordering::SeqCst);

        self.metrics.reset_counters();
        self.reset_commit_ts_bounds();

        Ok(Some(immutable))
    }

    /// Scan dynamic rows using MVCC visibility semantics at `read_ts`.
    pub(crate) fn scan_visible<'t>(
        &'t self,
        schema: &SchemaRef,
        projection_schema: Option<SchemaRef>,
        read_ts: Timestamp,
    ) -> Result<DynRowScan<'t>, KeyExtractError> {
        self.scan_visible_with_bounds(schema, projection_schema, read_ts, None)
    }

    /// Scan dynamic rows using MVCC visibility semantics at `read_ts`, restricted to a key range.
    pub(crate) fn scan_visible_in_range<'t>(
        &'t self,
        schema: &SchemaRef,
        projection_schema: Option<SchemaRef>,
        read_ts: Timestamp,
        start: Bound<KeyOwned>,
        end: Bound<KeyOwned>,
    ) -> Result<DynRowScan<'t>, KeyExtractError> {
        self.scan_visible_with_bounds(schema, projection_schema, read_ts, Some((start, end)))
    }

    fn scan_visible_with_bounds<'t>(
        &'t self,
        schema: &SchemaRef,
        projection_schema: Option<SchemaRef>,
        read_ts: Timestamp,
        bounds: Option<(Bound<KeyOwned>, Bound<KeyOwned>)>,
    ) -> Result<DynRowScan<'t>, KeyExtractError> {
        let base_schema = self
            .batch_slots
            .iter()
            .find_map(|slot| slot.get())
            .map(|batch| batch.storage().schema())
            .unwrap_or_else(|| schema.clone());
        let dyn_schema = DynSchema::from_ref(base_schema.clone());
        let projection = build_projection(&base_schema, projection_schema.as_ref())?;
        let cursor = match bounds {
            Some((start, end)) => {
                let lower = lower_bound_for_mutable(start);
                let upper = upper_bound_for_mutable(end);
                DynRowCursor::Range(self.index.range((lower, upper)))
            }
            None => DynRowCursor::Iter(self.index.iter()),
        };
        Ok(DynRowScan::new_with_cursor(
            cursor,
            &self.batch_slots,
            read_ts,
            dyn_schema,
            projection,
        ))
    }

    /// Return `true` if there is any committed version for `key` newer than `snapshot_ts`.
    pub(crate) fn has_conflict(&self, key: &KeyOwned, snapshot_ts: Timestamp) -> bool {
        let lower = KeyTsOwned::new(key.clone(), Timestamp::MAX);
        let upper = KeyTsOwned::new(key.clone(), Timestamp::MIN);
        self.index
            .range(lower..=upper)
            .next()
            .map(|entry| entry.key().timestamp() > snapshot_ts)
            .unwrap_or(false)
    }

    /// Build stats snapshot.
    pub(crate) fn build_stats(&self, since_last_seal: Option<Duration>) -> MemStats {
        let metrics = self.metrics.snapshot();
        let batch_count = self.batch_cursor.load(Ordering::Relaxed);
        let delete_count = self.delete_cursor.load(Ordering::Relaxed);
        MemStats {
            entries: metrics.entries,
            inserts: metrics.inserts,
            replaces: metrics.replaces,
            approx_key_bytes: metrics.approx_key_bytes,
            entry_overhead: metrics.entry_overhead,
            typed_open_rows: None,
            dyn_batches: Some(batch_count + delete_count),
            dyn_approx_batch_bytes: None,
            since_last_seal,
        }
    }

    pub(crate) fn key_bounds(&self) -> (Option<KeyOwned>, Option<KeyOwned>) {
        let min = self
            .index
            .iter()
            .next()
            .map(|entry| entry.key().key().clone());
        let max = self
            .index
            .iter()
            .next_back()
            .map(|entry| entry.key().key().clone());
        (min, max)
    }

    pub(crate) fn commit_ts_bounds(&self) -> Option<(Timestamp, Timestamp)> {
        if !self.has_commit_ts.load(Ordering::Acquire) {
            return None;
        }
        let min_ts = Timestamp::new(self.min_commit_ts.load(Ordering::Acquire));
        let max_ts = Timestamp::new(self.max_commit_ts.load(Ordering::Acquire));
        Some((min_ts, max_ts))
    }

    pub(crate) fn row_count(&self) -> usize {
        self.index.len()
    }

    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn inspect_versions(&self, key: &KeyOwned) -> Option<Vec<(Timestamp, bool)>> {
        let key_owned = key.clone();
        let mut out = Vec::new();
        for entry in self.index.range(
            KeyTsOwned::new(key_owned.clone(), Timestamp::MAX)
                ..=KeyTsOwned::new(key_owned.clone(), Timestamp::MIN),
        ) {
            let composite = entry.key();
            let mutation = entry.value();
            if composite.key() != &key_owned {
                break;
            }
            let tombstone = matches!(mutation, DynMutation::Delete(_));
            out.push((composite.timestamp(), tombstone));
        }
        if out.is_empty() {
            None
        } else {
            out.reverse();
            Some(out)
        }
    }

    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn batch_count(&self) -> usize {
        self.batch_cursor.load(Ordering::Relaxed)
    }
}

/// Failure modes for non-sealing inserts against a frozen or full [`DynMem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemInsertFailure {
    /// Batch or delete slot capacity was exhausted.
    Full,
    /// This memtable was already frozen for sealing.
    Sealed,
}

/// Columnar-style mutable table for dynamic mode with auto-sealing.
///
/// - Accepts `RecordBatch` inserts; each batch is stored as a sealed chunk.
/// - Maintains per-key version chains ordered by commit timestamp.
/// - Uses lock-free batch slot reservation for high-throughput concurrent inserts.
/// - Automatically seals into immutable when capacity is exhausted.
pub struct DynMem {
    inner: RwLock<DynMemInner>,
    extractor: Arc<dyn KeyProjection>,
    delete_projection: Arc<dyn KeyProjection>,
    schema: RwLock<SchemaRef>,
    capacity: usize,
}

impl DynMem {
    /// Create an empty columnar mutable table for dynamic batches with default capacity.
    pub(crate) fn new(
        schema: SchemaRef,
        extractor: Arc<dyn KeyProjection>,
        delete_projection: Arc<dyn KeyProjection>,
    ) -> Self {
        Self::with_capacity(schema, extractor, delete_projection, DEFAULT_BATCH_CAPACITY)
    }

    /// Create an empty columnar mutable table with the specified batch slot capacity.
    pub(crate) fn with_capacity(
        schema: SchemaRef,
        extractor: Arc<dyn KeyProjection>,
        delete_projection: Arc<dyn KeyProjection>,
        capacity: usize,
    ) -> Self {
        Self {
            inner: RwLock::new(DynMemInner::new(capacity)),
            extractor,
            delete_projection,
            schema: RwLock::new(schema),
            capacity,
        }
    }

    /// Create a fresh empty mutable memtable with the same extractors and capacity.
    pub(crate) fn empty_like(&self, schema: SchemaRef) -> Self {
        Self::with_capacity(
            schema,
            Arc::clone(&self.extractor),
            Arc::clone(&self.delete_projection),
            self.capacity,
        )
    }

    /// Return the current schema of the mutable memtable.
    pub(crate) fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema.read())
    }

    /// Evolve the mutable memtable schema in place, adapting any already-buffered batches by
    /// backfilling newly added nullable columns with null arrays.
    pub(crate) fn evolve_schema(&self, new_schema: SchemaRef) -> Result<(), KeyExtractError> {
        self.extractor.validate_schema(&new_schema)?;
        let mut inner = self.inner.write();
        let mut schema_guard = self.schema.write();
        let cursor = inner
            .batch_cursor
            .load(Ordering::SeqCst)
            .min(inner.batch_slots.len());
        for slot in &mut inner.batch_slots[..cursor] {
            if let Some(attachment) = slot.get_mut() {
                attachment.storage =
                    adapt_record_batch_to_schema(&attachment.storage, &new_schema)?;
            }
        }
        *schema_guard = new_schema;
        Ok(())
    }

    /// Acquire a read guard for scanning operations.
    ///
    /// The returned guard keeps the memtable locked for reading, allowing
    /// concurrent reads but blocking writes. Use this for scan operations
    /// that need to hold a consistent view.
    pub(crate) fn read(&self) -> DynMemReadGuard<'_> {
        DynMemReadGuard {
            guard: self.inner.read(),
            schema: self.schema(),
        }
    }

    /// Attempt to insert a batch using explicit MVCC metadata without sealing on failure.
    pub(crate) fn try_insert_batch_with_mvcc(
        &self,
        batch: &RecordBatch,
        commit_ts_column: &UInt64Array,
    ) -> Result<Result<(), MemInsertFailure>, KeyExtractError> {
        let rows = batch.num_rows();
        if commit_ts_column.len() != rows {
            return Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column length mismatch record batch".to_string(),
            )));
        }
        if commit_ts_column.null_count() > 0 {
            return Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column contained null".to_string(),
            )));
        }

        let guard = self.inner.read();
        if guard.sealed {
            return Ok(Err(MemInsertFailure::Sealed));
        }
        match guard.try_insert_batch(
            self.extractor.as_ref(),
            batch.clone(),
            commit_ts_column.clone(),
        ) {
            Ok(Ok(())) => Ok(Ok(())),
            Ok(Err(e)) => Err(e),
            Err(()) => Ok(Err(MemInsertFailure::Full)),
        }
    }

    /// Attempt to insert a key-only delete batch without sealing on failure.
    pub(crate) fn try_insert_delete_batch(
        &self,
        batch: &RecordBatch,
    ) -> Result<Result<(), MemInsertFailure>, KeyExtractError> {
        self.delete_projection.validate_schema(&batch.schema())?;
        let guard = self.inner.read();
        if guard.sealed {
            return Ok(Err(MemInsertFailure::Sealed));
        }
        match guard.try_insert_delete_batch(self.delete_projection.as_ref(), batch.clone()) {
            Ok(Ok(())) => Ok(Ok(())),
            Ok(Err(e)) => Err(e),
            Err(()) => Ok(Err(MemInsertFailure::Full)),
        }
    }

    /// Freeze this memtable read-only and build an [`ImmutableMemTable`] without clearing its
    /// contents, so in-flight readers holding an older `SuperVersion` retain consistent access.
    pub(crate) fn freeze_and_build_immutable(
        &self,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        let mut write_guard = self.inner.write();
        if write_guard.sealed || write_guard.index.is_empty() {
            return Ok(None);
        }
        write_guard.sealed = true;
        let read_guard = RwLockWriteGuard::downgrade(write_guard);
        let current_schema = self.schema();
        match read_guard.build_immutable(&current_schema, self.extractor.as_ref()) {
            Ok(imm) => Ok(imm),
            Err(err) => {
                drop(read_guard);
                self.inner.write().sealed = false;
                Err(err)
            }
        }
    }

    /// Insert a dynamic batch, auto-sealing if capacity is reached.
    ///
    /// Returns `Some(immutable)` if the memtable was sealed during this insert.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn insert_batch(
        &self,
        batch: RecordBatch,
        commit_ts: Timestamp,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        self.extractor.validate_schema(&batch.schema())?;
        let rows = batch.num_rows();
        let commit_ts_column = UInt64Array::from(vec![commit_ts.get(); rows]);
        self.insert_batch_with_mvcc(batch, commit_ts_column)
    }

    /// Insert a batch using explicit MVCC metadata columns, auto-sealing if capacity reached.
    ///
    /// Returns `Some(immutable)` if the memtable was sealed during this insert.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn insert_batch_with_mvcc(
        &self,
        batch: RecordBatch,
        commit_ts_column: UInt64Array,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        let rows = batch.num_rows();
        if commit_ts_column.len() != rows {
            return Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column length mismatch record batch".to_string(),
            )));
        }
        if commit_ts_column.null_count() > 0 {
            return Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "commit_ts column contained null".to_string(),
            )));
        }

        // Use upgradable read lock - allows concurrent reads, can upgrade to write for seal
        let guard = self.inner.upgradable_read();

        // Try insert with upgradable read lock (concurrent reads allowed)
        match guard.try_insert_batch(
            self.extractor.as_ref(),
            batch.clone(),
            commit_ts_column.clone(),
        ) {
            Ok(Ok(())) => return Ok(None),
            Ok(Err(e)) => return Err(e),
            Err(()) => {
                // Capacity exhausted - upgrade to write lock and seal
            }
        }

        // Upgrade to write lock atomically (no other thread can interleave)
        let mut write_guard = RwLockUpgradableReadGuard::upgrade(guard);
        let current_schema = self.schema();

        // Seal the current state
        let sealed = write_guard.seal(&current_schema, self.extractor.as_ref())?;

        // Now retry the insert on the fresh state
        match write_guard.try_insert_batch(self.extractor.as_ref(), batch, commit_ts_column) {
            Ok(Ok(())) => Ok(sealed),
            Ok(Err(e)) => Err(e),
            Err(()) => {
                // Should not happen - we just sealed and reset
                Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                    "insert failed after seal - batch too large for capacity".to_string(),
                )))
            }
        }
    }

    /// Insert a batch of key-only deletes, auto-sealing if capacity reached.
    ///
    /// Returns `Some(immutable)` if the memtable was sealed during this insert.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn insert_delete_batch(
        &self,
        batch: RecordBatch,
    ) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        self.delete_projection.validate_schema(&batch.schema())?;

        // Use upgradable read lock
        let guard = self.inner.upgradable_read();

        match guard.try_insert_delete_batch(self.delete_projection.as_ref(), batch.clone()) {
            Ok(Ok(())) => return Ok(None),
            Ok(Err(e)) => return Err(e),
            Err(()) => {
                // Capacity exhausted - upgrade and seal
            }
        }

        let mut write_guard = RwLockUpgradableReadGuard::upgrade(guard);
        let current_schema = self.schema();
        let sealed = write_guard.seal(&current_schema, self.extractor.as_ref())?;

        match write_guard.try_insert_delete_batch(self.delete_projection.as_ref(), batch) {
            Ok(Ok(())) => Ok(sealed),
            Ok(Err(e)) => Err(e),
            Err(()) => Err(KeyExtractError::Arrow(ArrowError::ComputeError(
                "delete insert failed after seal - batch too large for capacity".to_string(),
            ))),
        }
    }

    /// Force seal the current memtable state into an immutable.
    ///
    /// Returns `None` if the memtable was empty.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn seal_now(&self) -> Result<Option<ImmutableMemTable>, KeyExtractError> {
        let mut guard = self.inner.write();
        let current_schema = self.schema();
        guard.seal(&current_schema, self.extractor.as_ref())
    }

    /// Return `true` if there is any committed version for `key` newer than `snapshot_ts`.
    pub(crate) fn has_conflict(&self, key: &KeyOwned, snapshot_ts: Timestamp) -> bool {
        self.inner.read().has_conflict(key, snapshot_ts)
    }

    pub(crate) fn key_bounds(&self) -> (Option<KeyOwned>, Option<KeyOwned>) {
        self.inner.read().key_bounds()
    }

    pub(crate) fn commit_ts_bounds(&self) -> Option<(Timestamp, Timestamp)> {
        self.inner.read().commit_ts_bounds()
    }

    pub(crate) fn row_count(&self) -> usize {
        self.inner.read().row_count()
    }

    /// Access the extractor.
    pub(crate) fn extractor(&self) -> &Arc<dyn KeyProjection> {
        &self.extractor
    }

    pub(crate) fn delete_projection(&self) -> &Arc<dyn KeyProjection> {
        &self.delete_projection
    }

    /// Snapshot populated `RecordBatch` and `UInt64Array` handles for vectorized scan execution.
    ///
    /// Returns `None` if a concurrent writer has reserved a batch/delete slot that has not yet
    /// finished publishing all of its entries into `SkipMap`.
    pub(crate) fn try_snapshot_vectorized(&self) -> Option<DynMemVectorSnapshot> {
        let guard = self.inner.read();
        let batch_limit = guard
            .batch_cursor
            .load(Ordering::Acquire)
            .min(guard.batch_slots.len());
        let delete_limit = guard
            .delete_cursor
            .load(Ordering::Acquire)
            .min(guard.delete_slots.len());

        let mut batches = Vec::with_capacity(batch_limit);
        let mut total_batch_rows = 0usize;
        for slot in &guard.batch_slots[..batch_limit] {
            let att = slot.get()?;
            if !att.is_published() {
                return None;
            }
            total_batch_rows += att.storage.num_rows();
            batches.push((att.storage.clone(), att.commit_ts.clone()));
        }

        let mut deletes = Vec::with_capacity(delete_limit);
        for slot in &guard.delete_slots[..delete_limit] {
            let att = slot.get()?;
            if !att.is_published() {
                return None;
            }
            deletes.push((att.keys.clone(), att.commit_ts.clone()));
        }

        let metrics = guard.metrics.snapshot();
        let index_len = guard.index.len();
        Some(DynMemVectorSnapshot {
            batches,
            deletes,
            replaces: metrics.replaces,
            index_len,
            total_batch_rows,
        })
    }

    /// Consume the memtable and return any batches that were still pinned.
    ///
    /// This keeps the borrowed key views sound by dropping the pinned owners at
    /// the same time the batches are released.
    #[cfg(test)]
    pub(crate) fn into_attached_batches(self) -> Vec<RecordBatch> {
        self.inner
            .into_inner()
            .batch_slots
            .into_vec()
            .into_iter()
            .filter_map(|slot| slot.into_inner())
            .map(BatchAttachment::into_storage)
            .collect()
    }

    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn inspect_versions(&self, key: &KeyOwned) -> Option<Vec<(Timestamp, bool)>> {
        self.inner.read().inspect_versions(key)
    }

    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn batch_count(&self) -> usize {
        self.inner.read().batch_count()
    }
}

/// Guard providing read access to the memtable's inner state.
pub struct DynMemReadGuard<'a> {
    guard: RwLockReadGuard<'a, DynMemInner>,
    schema: SchemaRef,
}

impl<'a> DynMemReadGuard<'a> {
    /// Scan dynamic rows using MVCC visibility semantics at `read_ts`.
    pub fn scan_visible(
        &self,
        projection_schema: Option<SchemaRef>,
        read_ts: Timestamp,
    ) -> Result<DynRowScan<'_>, KeyExtractError> {
        self.guard
            .scan_visible(&self.schema, projection_schema, read_ts)
    }

    /// Scan dynamic rows within a key range using MVCC visibility semantics at `read_ts`.
    pub fn scan_visible_in_range(
        &self,
        projection_schema: Option<SchemaRef>,
        read_ts: Timestamp,
        start: Bound<KeyOwned>,
        end: Bound<KeyOwned>,
    ) -> Result<DynRowScan<'_>, KeyExtractError> {
        self.guard
            .scan_visible_in_range(&self.schema, projection_schema, read_ts, start, end)
    }

    /// Borrow a raw batch slot directly while holding the read guard.
    pub(crate) fn batch_storage(&self, batch_idx: usize) -> Option<&RecordBatch> {
        self.guard
            .batch_slots
            .get(batch_idx)
            .and_then(OnceLock::get)
            .map(BatchAttachment::storage)
    }

    /// Iterate MVCC-visible entries for a half-open `[lo, hi)` binary key interval in ascending
    /// key order without constructing `DynRow` views.
    pub(crate) fn range_binary_visible<'b>(
        &'b self,
        lo: &[u8],
        hi: &[u8],
        read_ts: Timestamp,
    ) -> DynMemBinaryRangeIter<'b> {
        let lower = Bound::Included(KeyTsOwned::new(KeyOwned::from(lo), Timestamp::MAX));
        let upper = Bound::Excluded(KeyTsOwned::new(KeyOwned::from(hi), Timestamp::MAX));
        DynMemBinaryRangeIter {
            range: self.guard.index.range((lower, upper)),
            read_ts,
            current_key: None,
            emitted_for_key: false,
        }
    }
}

pub(crate) struct DynMemVectorSnapshot {
    pub(crate) batches: Vec<(RecordBatch, UInt64Array)>,
    pub(crate) deletes: Vec<(RecordBatch, UInt64Array)>,
    pub(crate) replaces: u64,
    pub(crate) index_len: usize,
    pub(crate) total_batch_rows: usize,
}

pub(crate) struct DynMemBinaryVisibleItem {
    pub(crate) key: KeyOwned,
    pub(crate) commit_ts: Timestamp,
    /// `Some((batch_idx, row_idx))` for live upsert, `None` for delete tombstone.
    pub(crate) row_loc: Option<(usize, usize)>,
}

pub(crate) struct DynMemBinaryRangeIter<'t> {
    range: DynRowRange<'t>,
    read_ts: Timestamp,
    current_key: Option<KeyOwned>,
    emitted_for_key: bool,
}

impl<'t> Iterator for DynMemBinaryRangeIter<'t> {
    type Item = DynMemBinaryVisibleItem;

    fn next(&mut self) -> Option<Self::Item> {
        for entry in self.range.by_ref() {
            let composite = entry.key();
            if self
                .current_key
                .as_ref()
                .is_some_and(|existing| existing == composite.key())
            {
                if self.emitted_for_key {
                    continue;
                }
            } else {
                self.current_key = Some(composite.key().clone());
                self.emitted_for_key = false;
            }

            let ts = composite.timestamp();
            if ts > self.read_ts {
                continue;
            }

            self.emitted_for_key = true;
            let row_loc = match entry.value() {
                DynMutation::Upsert(loc) => Some((loc.batch_idx, loc.row_idx)),
                DynMutation::Delete(_) => None,
            };
            return Some(DynMemBinaryVisibleItem {
                key: composite.key().clone(),
                commit_ts: ts,
                row_loc,
            });
        }
        None
    }
}

/// A lightweight reference wrapper for testing that delegates to DynMem's test methods.
#[cfg(all(test, feature = "tokio"))]
pub(crate) struct TestMemRef(pub(crate) Arc<DynMem>);

#[cfg(all(test, feature = "tokio"))]
impl TestMemRef {
    /// Inspect all versions of a key in the memtable.
    pub fn inspect_versions(&self, key: &KeyOwned) -> Option<Vec<(Timestamp, bool)>> {
        self.0.inspect_versions(key)
    }

    /// Return the number of batches in the memtable.
    pub fn batch_count(&self) -> usize {
        self.0.batch_count()
    }
}

impl fmt::Debug for DynMem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynMem")
            .field("capacity", &self.capacity)
            .finish()
    }
}

fn build_projection(
    schema: &SchemaRef,
    projection_schema: Option<&SchemaRef>,
) -> Result<DynProjection, KeyExtractError> {
    if let Some(projected) = projection_schema {
        if projected.fields().is_empty() {
            return Err(KeyExtractError::Arrow(
                arrow_schema::ArrowError::ComputeError(
                    "projection requires at least one column".to_string(),
                ),
            ));
        }
        let indices = schema_projection_indices(schema, projected)?;
        DynProjection::from_indices(schema.as_ref(), indices).map_err(map_view_err)
    } else {
        DynProjection::from_schema(schema.as_ref(), schema.as_ref()).map_err(map_view_err)
    }
}

// ---- StatsProvider implementations ----

impl StatsProvider for DynMem {
    fn build_stats(&self, since_last_seal: Option<Duration>) -> MemStats {
        self.inner.read().build_stats(since_last_seal)
    }
}

type DynRowIter<'t> =
    crossbeam_skiplist::map::Iter<'t, KeyTsOwned, DynMutation<BatchRowLoc, DeleteRowLoc>>;
type DynRowRange<'t> = crossbeam_skiplist::map::Range<
    't,
    KeyTsOwned,
    (Bound<KeyTsOwned>, Bound<KeyTsOwned>),
    KeyTsOwned,
    DynMutation<BatchRowLoc, DeleteRowLoc>,
>;

enum DynRowCursor<'t> {
    Iter(DynRowIter<'t>),
    Range(DynRowRange<'t>),
}

impl<'t> Iterator for DynRowCursor<'t> {
    type Item =
        crossbeam_skiplist::map::Entry<'t, KeyTsOwned, DynMutation<BatchRowLoc, DeleteRowLoc>>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Iter(iter) => iter.next(),
            Self::Range(range) => range.next(),
        }
    }
}

fn lower_bound_for_mutable(bound: Bound<KeyOwned>) -> Bound<KeyTsOwned> {
    match bound {
        Bound::Included(key) => Bound::Included(KeyTsOwned::new(key, Timestamp::MAX)),
        Bound::Excluded(key) => Bound::Excluded(KeyTsOwned::new(key, Timestamp::MIN)),
        Bound::Unbounded => Bound::Unbounded,
    }
}

fn upper_bound_for_mutable(bound: Bound<KeyOwned>) -> Bound<KeyTsOwned> {
    match bound {
        Bound::Included(key) => Bound::Included(KeyTsOwned::new(key, Timestamp::MIN)),
        Bound::Excluded(key) => Bound::Excluded(KeyTsOwned::new(key, Timestamp::MAX)),
        Bound::Unbounded => Bound::Unbounded,
    }
}

/// Iterator over dynamic rows, materializing from `RecordBatch`es and filtering by MVCC visibility.
pub(crate) struct DynRowScan<'t> {
    batch_slots: &'t [OnceLock<BatchAttachment>],
    cursor: DynRowCursor<'t>,
    read_ts: Timestamp,
    current_key: Option<KeyOwned>,
    emitted_for_key: bool,
    dyn_schema: DynSchema,
    projection: DynProjection,
}

pub(crate) enum DynRowScanEntry {
    Row(KeyTsViewRaw, DynRowRaw),
    Tombstone(KeyTsViewRaw),
}

impl DynRowScanEntry {
    #[cfg(test)]
    pub(crate) fn into_row(self) -> Option<(KeyTsViewRaw, DynRowRaw)> {
        match self {
            DynRowScanEntry::Row(key, row) => Some((key, row)),
            DynRowScanEntry::Tombstone(_) => None,
        }
    }
}

impl<'t> fmt::Debug for DynRowScan<'t> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynRowScan")
            .field("read_ts", &self.read_ts)
            .field("emitted_for_key", &self.emitted_for_key)
            .finish()
    }
}

impl<'t> DynRowScan<'t> {
    fn new_with_cursor(
        cursor: DynRowCursor<'t>,
        batch_slots: &'t [OnceLock<BatchAttachment>],
        read_ts: Timestamp,
        dyn_schema: DynSchema,
        projection: DynProjection,
    ) -> Self {
        Self {
            batch_slots,
            cursor,
            read_ts,
            current_key: None,
            emitted_for_key: false,
            dyn_schema,
            projection,
        }
    }
}

impl<'t> Iterator for DynRowScan<'t> {
    type Item = Result<DynRowScanEntry, DynViewError>;
    fn next(&mut self) -> Option<Self::Item> {
        for entry in self.cursor.by_ref() {
            let composite = entry.key();
            let mutation = entry.value();
            let key_owned = composite.key().clone();
            if self
                .current_key
                .as_ref()
                .map(|k| k == &key_owned)
                .unwrap_or(false)
            {
                if self.emitted_for_key {
                    continue;
                }
            } else {
                self.current_key = Some(key_owned.clone());
                self.emitted_for_key = false;
            }

            if composite.timestamp() > self.read_ts {
                continue;
            }

            if let DynMutation::Delete(_) = mutation {
                self.emitted_for_key = true;
                return Some(Ok(DynRowScanEntry::Tombstone(composite.as_raw_view())));
            }
            let loc = match mutation {
                DynMutation::Upsert(loc) => *loc,
                DynMutation::Delete(_) => unreachable!(),
            };
            let attachment = self.batch_slots[loc.batch_idx]
                .get()
                .expect("batch slot must be initialized for indexed entry");
            let batch = attachment.storage();
            let row = match self
                .projection
                .project_row_raw(&self.dyn_schema, batch, loc.row_idx)
            {
                Ok(row) => row,
                Err(err) => return Some(Err(err)),
            };

            self.emitted_for_key = true;
            return Some(Ok(DynRowScanEntry::Row(composite.as_raw_view(), row)));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, Field, Schema};
    use typed_arrow_dyn::{DynCell, DynRow};

    use super::*;
    use crate::{inmem::policy::StatsProvider, test::build_batch};

    fn make_test_mem(schema: SchemaRef) -> DynMem {
        let extractor: Arc<dyn KeyProjection> =
            crate::extractor::projection_for_field(schema.clone(), 0)
                .expect("extractor")
                .into();
        let delete_projection: Arc<dyn KeyProjection> = crate::extractor::projection_for_columns(
            Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)])),
            vec![0],
        )
        .expect("delete projection")
        .into();
        DynMem::new(schema, extractor, delete_projection)
    }

    #[test]
    fn dyn_stats_and_scan() {
        // Build a batch: id Utf8 is key
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let m = make_test_mem(schema.clone());
        let rows = vec![
            DynRow(vec![Some(DynCell::Str("a".into())), Some(DynCell::I32(1))]),
            DynRow(vec![Some(DynCell::Str("b".into())), Some(DynCell::I32(2))]),
            DynRow(vec![Some(DynCell::Str("a".into())), Some(DynCell::I32(3))]),
        ];
        let batch: RecordBatch = build_batch(schema.clone(), rows).expect("ok");
        m.insert_batch(batch, Timestamp::MIN).expect("insert");

        let s = m.build_stats(None);
        assert_eq!(s.inserts, 3);
        assert_eq!(s.replaces, 1);
        assert_eq!(s.entries, 2);
        assert_eq!(s.dyn_batches, Some(1));
        // approx_key_bytes for "a" and "b" is 1 + 1
        assert_eq!(s.approx_key_bytes, 2);

        // Scan rows and retain keys >= "b" (latest per key)
        let got: Vec<String> = m
            .read()
            .scan_visible(None, Timestamp::MAX)
            .expect("scan rows")
            .filter_map(|res| {
                let entry = res.expect("row projection");
                entry.into_row()
            })
            .filter_map(|(key, row)| {
                let key_str = key
                    .key()
                    .to_owned()
                    .as_utf8()
                    .map(str::to_string)
                    .expect("utf8 key");
                (key_str.as_str() >= "b").then_some((key_str, row))
            })
            .map(
                |(_k, row)| match row.into_owned().expect("row").0[0].as_ref() {
                    Some(typed_arrow_dyn::DynCell::Str(s)) => s.clone(),
                    _ => unreachable!(),
                },
            )
            .collect();
        assert_eq!(got, vec!["b".to_string()]);

        // Drain attached batches
        let drained = m.into_attached_batches();
        assert_eq!(drained.len(), 1);
    }

    #[test]
    fn conflict_detection_checks_latest_commit_ts() {
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let mem = make_test_mem(schema.clone());

        let rows_v1 = vec![DynRow(vec![
            Some(DynCell::Str("k".into())),
            Some(DynCell::I32(1)),
        ])];
        let batch_v1 = build_batch(schema.clone(), rows_v1).expect("batch v1");
        mem.insert_batch(batch_v1, Timestamp::new(10))
            .expect("insert v1");

        let rows_v2 = vec![DynRow(vec![
            Some(DynCell::Str("k".into())),
            Some(DynCell::I32(2)),
        ])];
        let batch_v2 = build_batch(schema.clone(), rows_v2).expect("batch v2");
        mem.insert_batch(batch_v2, Timestamp::new(20))
            .expect("insert v2");

        let key = KeyOwned::from("k");
        // Version at ts=20 is newer than snapshot at ts=15
        assert!(mem.has_conflict(&key, Timestamp::new(15)));
        // No version newer than ts=20 (equal doesn't count)
        assert!(!mem.has_conflict(&key, Timestamp::new(20)));
        // No version newer than ts=25
        assert!(!mem.has_conflict(&key, Timestamp::new(25)));
        // Different key has no conflict
        assert!(!mem.has_conflict(&KeyOwned::from("other"), Timestamp::new(5)));
    }

    #[test]
    fn auto_seal_on_capacity_exhausted() {
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let extractor: Arc<dyn crate::extractor::KeyProjection> =
            crate::extractor::projection_for_field(schema.clone(), 0)
                .expect("extractor")
                .into();
        let delete_projection: Arc<dyn crate::extractor::KeyProjection> =
            crate::extractor::projection_for_columns(
                Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)])),
                vec![0],
            )
            .expect("delete projection")
            .into();
        // Create with capacity of 2 batch slots
        let mem = DynMem::with_capacity(schema.clone(), extractor, delete_projection, 2);

        // First two inserts should succeed without sealing
        let batch1 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("a".into())),
                Some(DynCell::I32(1)),
            ])],
        )
        .expect("batch1");
        let result1 = mem
            .insert_batch(batch1, Timestamp::new(1))
            .expect("insert1");
        assert!(result1.is_none(), "first insert should not seal");

        let batch2 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("b".into())),
                Some(DynCell::I32(2)),
            ])],
        )
        .expect("batch2");
        let result2 = mem
            .insert_batch(batch2, Timestamp::new(2))
            .expect("insert2");
        assert!(result2.is_none(), "second insert should not seal");

        // Third insert should trigger auto-seal
        let batch3 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("c".into())),
                Some(DynCell::I32(3)),
            ])],
        )
        .expect("batch3");
        let result3 = mem
            .insert_batch(batch3, Timestamp::new(3))
            .expect("insert3");
        assert!(result3.is_some(), "third insert should trigger seal");

        let sealed = result3.expect("third insert should return sealed memtable");
        assert_eq!(
            sealed.storage().num_rows(),
            2,
            "sealed should have 2 rows from first two inserts"
        );
    }

    #[test]
    fn scan_respects_mvcc_visibility() {
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let m = make_test_mem(schema.clone());

        // Insert same key at different timestamps
        let batch1 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("k".into())),
                Some(DynCell::I32(1)),
            ])],
        )
        .expect("batch1");
        m.insert_batch(batch1, Timestamp::new(10)).expect("insert1");

        let batch2 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("k".into())),
                Some(DynCell::I32(2)),
            ])],
        )
        .expect("batch2");
        m.insert_batch(batch2, Timestamp::new(20)).expect("insert2");

        // Scan at ts=15 should see version at ts=10
        let guard = m.read();
        let results: Vec<_> = guard
            .scan_visible(None, Timestamp::new(15))
            .expect("scan")
            .filter_map(|r| r.ok())
            .filter_map(|e| e.into_row())
            .collect();
        assert_eq!(results.len(), 1);

        // Scan at ts=25 should see version at ts=20 (latest visible)
        let results2: Vec<_> = guard
            .scan_visible(None, Timestamp::new(25))
            .expect("scan")
            .filter_map(|r| r.ok())
            .filter_map(|e| e.into_row())
            .collect();
        assert_eq!(results2.len(), 1);
    }

    #[test]
    fn commit_ts_bounds_tracks_inserts_deletes_and_seal_in_o1() {
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let m = make_test_mem(schema.clone());
        assert_eq!(m.commit_ts_bounds(), None);

        let batch1 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("a".into())),
                Some(DynCell::I32(1)),
            ])],
        )
        .expect("batch1");
        m.insert_batch(batch1, Timestamp::new(50)).expect("insert1");
        assert_eq!(
            m.commit_ts_bounds(),
            Some((Timestamp::new(50), Timestamp::new(50)))
        );

        let batch2 = build_batch(
            schema.clone(),
            vec![DynRow(vec![
                Some(DynCell::Str("b".into())),
                Some(DynCell::I32(2)),
            ])],
        )
        .expect("batch2");
        m.insert_batch(batch2, Timestamp::new(20)).expect("insert2");
        assert_eq!(
            m.commit_ts_bounds(),
            Some((Timestamp::new(20), Timestamp::new(50)))
        );

        let del_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(MVCC_COMMIT_COL, DataType::UInt64, false),
        ]));
        let del_batch = RecordBatch::try_new(
            del_schema,
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["a"])),
                Arc::new(UInt64Array::from(vec![90_u64])),
            ],
        )
        .expect("del batch");
        m.insert_delete_batch(del_batch).expect("insert delete");
        assert_eq!(
            m.commit_ts_bounds(),
            Some((Timestamp::new(20), Timestamp::new(90)))
        );

        let immutable = m
            .seal_now()
            .expect("seal_now ok")
            .expect("sealed segment exists");
        assert_eq!(
            immutable.commit_ts_bounds(),
            Some((Timestamp::new(20), Timestamp::new(90)))
        );
        assert_eq!(m.commit_ts_bounds(), None);

        // Delete-only segment preserves delete commit_ts bounds in ImmutableMemTable.
        let del_only_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(MVCC_COMMIT_COL, DataType::UInt64, false),
        ]));
        let del_only_batch = RecordBatch::try_new(
            del_only_schema,
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["c"])),
                Arc::new(UInt64Array::from(vec![123_u64])),
            ],
        )
        .expect("del only");
        m.insert_delete_batch(del_only_batch).expect("del only");
        assert_eq!(
            m.commit_ts_bounds(),
            Some((Timestamp::new(123), Timestamp::new(123)))
        );
        let del_immutable = m
            .seal_now()
            .expect("seal del only")
            .expect("del immutable exists");
        assert_eq!(
            del_immutable.commit_ts_bounds(),
            Some((Timestamp::new(123), Timestamp::new(123)))
        );
    }

    #[test]
    fn try_insert_batch_tracks_replaces_and_interleave_seal_backfills_evolved_columns() {
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let mem = make_test_mem(base_schema.clone());

        let batch1 = RecordBatch::try_new(
            base_schema.clone(),
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["k2", "k1"])),
                Arc::new(arrow_array::Int64Array::from(vec![20_i64, 10])),
            ],
        )
        .expect("batch1");
        mem.insert_batch(batch1, Timestamp::new(10))
            .expect("insert batch1");

        let stats_after_first = mem.build_stats(None);
        assert_eq!(stats_after_first.inserts, 2);
        assert_eq!(stats_after_first.replaces, 0);
        assert_eq!(stats_after_first.entries, 2);

        // Evolve schema with a new nullable column before inserting second batch.
        let evolved_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        mem.evolve_schema(evolved_schema.clone())
            .expect("evolve schema");

        // Update k1 (replace) + insert k3 (new).
        let batch2 = RecordBatch::try_new(
            evolved_schema,
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["k1", "k3"])),
                Arc::new(arrow_array::Int64Array::from(vec![100_i64, 30])),
                Arc::new(arrow_array::StringArray::from(vec![
                    Some("updated"),
                    Some("fresh"),
                ])),
            ],
        )
        .expect("batch2");
        mem.insert_batch(batch2, Timestamp::new(20))
            .expect("insert batch2");

        // Delete k2 (replace on existing key).
        let del_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(MVCC_COMMIT_COL, DataType::UInt64, false),
        ]));
        let del_batch = RecordBatch::try_new(
            del_schema,
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["k2"])),
                Arc::new(UInt64Array::from(vec![30_u64])),
            ],
        )
        .expect("del batch");
        mem.insert_delete_batch(del_batch)
            .expect("insert delete batch");

        let stats_before_seal = mem.build_stats(None);
        assert_eq!(stats_before_seal.inserts, 5);
        assert_eq!(stats_before_seal.replaces, 2);
        assert_eq!(stats_before_seal.entries, 3);

        let sealed = mem.seal_now().expect("seal ok").expect("sealed immutable");
        // Upserts in sealed storage are ordered (k1@20, k1@10, k2@10, k3@20) = 4 upsert rows,
        // plus 1 delete row in delete_sidecar (k2@30).
        assert_eq!(sealed.storage().num_rows(), 4);
        assert_eq!(sealed.delete_sidecar().len(), 1);

        let ids = sealed
            .storage()
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .expect("id col");
        let vals = sealed
            .storage()
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .expect("v col");
        let tags = sealed
            .storage()
            .column(2)
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .expect("tag col");

        assert_eq!(ids.value(0), "k1");
        assert_eq!(vals.value(0), 100);
        assert_eq!(tags.value(0), "updated");

        assert_eq!(ids.value(1), "k1");
        assert_eq!(vals.value(1), 10);
        assert!(tags.is_null(1));

        assert_eq!(ids.value(2), "k2");
        assert_eq!(vals.value(2), 20);
        assert!(tags.is_null(2));

        assert_eq!(ids.value(3), "k3");
        assert_eq!(vals.value(3), 30);
        assert_eq!(tags.value(3), "fresh");
    }
}
