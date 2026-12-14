use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
    sync::Arc,
    time::Instant,
};

use aisle::PruneRequest;
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema, SchemaRef};
use fusio::{
    DynFs,
    executor::{Executor, Mutex, Timer},
};
use fusio_parquet::reader::AsyncReader;
use futures::{Stream, StreamExt, TryStreamExt, stream};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions},
    },
    errors::ParquetError,
    file::metadata::{PageIndexPolicy, ParquetMetaDataReader},
};
use typed_arrow_dyn::DynRow;

use crate::{
    db::DbInner,
    extractor::{KeyExtractError, KeyProjection, projection_for_columns},
    inmem::{
        immutable::{self, ImmutableSegment, memtable::ImmutableVisibleEntry},
        mutable::memtable::DynRowScanEntry,
    },
    key::{KeyOwned, KeyRow},
    mode::{find_matching_field_index, fingerprint_schema, schema_projection_indices},
    mutation::DynMutation,
    mvcc::{MVCC_COMMIT_COL, Timestamp},
    ondisk::{
        bloom::{BloomFilterCache, SstBloomFilterProvider},
        metadata::ParquetMetadataCache,
        scan::{DeleteStreamWithExtractor, SstableScan, UnpinExec},
        sstable::{
            ParquetStreamOptions, SsTableError, open_parquet_stream_with_metadata,
            split_predicate_for_row_filter, storage_path_from_manifest, validate_page_indexes,
        },
    },
    query::{
        Expr, ScalarValue,
        scan::{
            DeleteSelection, RowSet, ScanPlan, ScanSelection, SstScanSelection, SstSelection,
            key_bounds_for_predicate, key_range_for_predicate, next_prefix_string,
            projection_with_predicate,
        },
        stream::{
            Order, OwnedImmutableScan, OwnedMutableScan, ScanStream, merge::MergeStream,
            package::PackageStream,
        },
    },
    transaction::{Snapshot as TxSnapshot, TransactionScan},
};

async fn parquet_metadata_cached<E>(
    fs: Arc<dyn DynFs>,
    path: &fusio::path::Path,
    cache: Arc<E::Mutex<ParquetMetadataCache>>,
    executor: E,
) -> Result<Arc<parquet::file::metadata::ParquetMetaData>, SsTableError>
where
    E: Executor + Clone + 'static,
{
    if let Some(cached) = {
        let guard = cache.lock().await;
        guard.get(path)
    } {
        return Ok(cached);
    }

    let file = fs.open(path).await.map_err(SsTableError::Fs)?;
    let size = file.size().await.map_err(SsTableError::Fs)?;
    let mut reader = AsyncReader::new(file, size, UnpinExec(executor))
        .await
        .map_err(SsTableError::Fs)?;
    let metadata = ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .load_and_finish(&mut reader, size)
        .await
        .map_err(SsTableError::Parquet)?;
    validate_page_indexes(path, &metadata)?;
    let metadata = Arc::new(metadata);

    let mut guard = cache.lock().await;
    guard.insert(path, Arc::clone(&metadata));
    Ok(metadata)
}

async fn pruner_for_schema<E>(
    cache: Arc<E::Mutex<crate::db::PrunerCache>>,
    schema: &SchemaRef,
) -> Option<Arc<aisle::Pruner>>
where
    E: Executor + Clone + 'static,
{
    let fingerprint = fingerprint_schema(schema);
    let mut guard = cache.lock().await;
    if let Some(pruner) = guard.get(&fingerprint) {
        return Some(Arc::clone(pruner));
    }
    let pruner = Arc::new(aisle::Pruner::try_new(Arc::clone(schema)).ok()?);
    guard.insert(fingerprint, Arc::clone(&pruner));
    Some(pruner)
}

struct PruneContext<E>
where
    E: Executor + Clone + 'static,
{
    fs: Arc<dyn DynFs>,
    metadata_cache: Arc<E::Mutex<ParquetMetadataCache>>,
    bloom_cache: Arc<E::Mutex<BloomFilterCache>>,
    pruner_cache: Arc<E::Mutex<crate::db::PrunerCache>>,
    executor: E,
}

/// Default package size for a scan
pub const DEFAULT_SCAN_BATCH_ROWS: usize = 1024;

/// Setup-phase timing breakdown for a single scan stream construction.
///
/// Values are measured in nanoseconds and cover setup work before consuming
/// the first output batch.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScanSetupProfile {
    snapshot_ns: u64,
    plan_scan_ns: u64,
    build_scan_streams_ns: u64,
    merge_init_ns: u64,
    package_init_ns: u64,
}

impl ScanSetupProfile {
    /// Time spent resolving snapshot/read timestamp.
    pub fn snapshot_ns(&self) -> u64 {
        self.snapshot_ns
    }

    /// Time spent building the scan plan (predicate/projection pruning).
    pub fn plan_scan_ns(&self) -> u64 {
        self.plan_scan_ns
    }

    /// Time spent constructing scan streams from the plan.
    pub fn build_scan_streams_ns(&self) -> u64 {
        self.build_scan_streams_ns
    }

    /// Time spent initializing the merge stream.
    pub fn merge_init_ns(&self) -> u64 {
        self.merge_init_ns
    }

    /// Time spent initializing the package stream.
    pub fn package_init_ns(&self) -> u64 {
        self.package_init_ns
    }
}

impl TxSnapshot {
    /// Plan a scan using this snapshot for MVCC visibility and manifest pinning.
    pub(crate) async fn plan_scan<FS, E>(
        &self,
        db: &DbInner<FS, E>,
        predicate: &Expr,
        projected_schema: Option<&SchemaRef>,
        limit: Option<usize>,
    ) -> Result<ScanPlan, crate::db::DBError>
    where
        FS: crate::manifest::ManifestFs<E>,
        E: Executor + Timer + Clone,
        <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
    {
        self.plan_scan_with_context(db, predicate, projected_schema, limit, false)
            .await
    }

    async fn plan_scan_with_context<FS, E>(
        &self,
        db: &DbInner<FS, E>,
        predicate: &Expr,
        projected_schema: Option<&SchemaRef>,
        limit: Option<usize>,
        force_predicate_columns: bool,
    ) -> Result<ScanPlan, crate::db::DBError>
    where
        FS: crate::manifest::ManifestFs<E>,
        E: Executor + Timer + Clone,
        <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
    {
        if let Some(column) = find_bloom_filter_column(predicate) {
            return Err(crate::db::DBError::UnsupportedPredicate {
                reason: format!(
                    "bloom filter predicates are not supported yet (column '{column}')"
                ),
            });
        }
        let current_schema = db.current_schema();
        let projected_schema = projected_schema.cloned();
        let projection_schema = projected_schema.as_ref().unwrap_or(&current_schema);
        let predicate_scan_schema =
            projection_with_predicate(&current_schema, projection_schema, Some(predicate))?;
        let split = split_predicate_for_row_filter(predicate, &predicate_scan_schema);
        let mut pushdown_predicate = split.pushdown;
        let mut residual_predicate = split.residual;
        let read_ts = self.read_view().read_ts();
        let key_schema = db.extractor().key_schema();
        let key_bounds = key_bounds_for_predicate(predicate, &key_schema);
        let key_range = key_range_for_predicate(predicate, &key_schema);
        let (immutable_indexes, immutable_row_sets) = {
            let seal = db.seal_state_lock();
            let prune_input: Vec<&ImmutableSegment> =
                seal.immutables.iter().map(|arc| arc.as_ref()).collect();
            let indexes = immutable::prune_segments(&prune_input, key_bounds.as_ref(), read_ts);
            let row_sets = indexes
                .iter()
                .filter_map(|idx| seal.immutables.get(*idx))
                .map(|segment| RowSet::all(segment.entry_count()))
                .collect();
            (indexes, row_sets)
        };
        let mutable_row_set = {
            let row_count = db.mem.row_count();
            if row_count == 0 {
                RowSet::all(0)
            } else {
                let (min_key, max_key) = db.mem.key_bounds();
                let mut keep = true;
                if let (Some(min_key), Some(max_key)) = (min_key.as_ref(), max_key.as_ref())
                    && let Some(bounds) = key_bounds.as_ref()
                    && !bounds.overlaps(min_key, max_key)
                {
                    keep = false;
                }
                if keep
                    && let Some((min_commit_ts, _)) = db.mem.commit_ts_bounds()
                    && min_commit_ts > read_ts
                {
                    keep = false;
                }
                if keep {
                    RowSet::all(row_count)
                } else {
                    RowSet::none(row_count)
                }
            }
        };
        let fs = Arc::clone(&db.fs);
        let executor: E = (**db.executor()).clone();
        let prune_ctx = PruneContext {
            fs: Arc::clone(&fs),
            metadata_cache: db.metadata_cache(),
            bloom_cache: db.bloom_cache(),
            pruner_cache: db.pruner_cache(),
            executor: executor.clone(),
        };
        let has_non_sst = !mutable_row_set.is_empty() || !immutable_indexes.is_empty();
        let non_sst_residual = if force_predicate_columns && !matches!(predicate, Expr::True) {
            Some(predicate.clone())
        } else if has_non_sst {
            split_predicate_for_non_sst(predicate, &key_schema).residual
        } else {
            None
        };
        residual_predicate = combine_predicates_with_and(residual_predicate, non_sst_residual);
        let mut sst_selections = Vec::new();
        let mut sst_requires_full_residual = false;
        for entry in self
            .table_snapshot()
            .latest_version
            .as_ref()
            .map(|v| v.ssts())
            .unwrap_or(&[])
            .iter()
            .flatten()
        {
            if let Some(bounds) = key_bounds.as_ref() {
                if bounds.is_empty() {
                    continue;
                }
                if let Some(stats) = entry.stats()
                    && let (Some(min_key), Some(max_key)) =
                        (stats.min_key.as_ref(), stats.max_key.as_ref())
                    && !bounds.overlaps(min_key, max_key)
                {
                    continue;
                }
            }
            if let Some(min_commit_ts) = entry.stats().and_then(|stats| stats.min_commit_ts)
                && min_commit_ts > read_ts
            {
                continue;
            }
            let (mut selection, requires_residual) = prune_sst_selection(
                &prune_ctx,
                &storage_path_from_manifest(&db.sst_root, entry.data_path()),
                predicate,
                read_ts,
                &predicate_scan_schema,
                &key_schema,
            )
            .await?;
            let has_delete_sidecar = entry.delete_path().is_some();
            if selection.row_set.is_empty() && !has_delete_sidecar {
                continue;
            }
            if requires_residual {
                sst_requires_full_residual = true;
            }
            if let Some(delete_path) = entry.delete_path() {
                let delete_selection = plan_delete_sidecar_selection(
                    Arc::clone(&prune_ctx.fs),
                    &storage_path_from_manifest(&db.sst_root, delete_path),
                    &key_schema,
                    Arc::clone(&prune_ctx.metadata_cache),
                    prune_ctx.executor.clone(),
                )
                .await?;
                selection.delete_selection = Some(delete_selection);
            }
            sst_selections.push(SstScanSelection {
                entry: entry.clone(),
                selection: ScanSelection::Sst(selection),
            });
        }
        if sst_requires_full_residual && !matches!(predicate, Expr::True) {
            // Keep the full predicate for post-merge filtering when any SST
            // schema cannot accept the pushdown portion.
            residual_predicate = Some(predicate.clone());
        }
        if sst_selections.is_empty() {
            pushdown_predicate = None;
        }
        let needs_predicate_columns = force_predicate_columns || residual_predicate.is_some();
        let scan_schema = if needs_predicate_columns {
            Arc::clone(&predicate_scan_schema)
        } else {
            Arc::clone(projection_schema)
        };
        if !needs_predicate_columns && scan_schema.as_ref() != predicate_scan_schema.as_ref() {
            for sst in &mut sst_selections {
                if let ScanSelection::Sst(selection) = &mut sst.selection {
                    reproject_sst_selection(selection, &scan_schema, &key_schema)?;
                }
            }
        }
        Ok(ScanPlan {
            pushdown_predicate,
            immutable_indexes,
            mutable_row_set,
            immutable_row_sets,
            mutable_selection: key_range
                .clone()
                .map(ScanSelection::KeyRange)
                .unwrap_or(ScanSelection::AllRows),
            immutable_selection: key_range
                .map(ScanSelection::KeyRange)
                .unwrap_or(ScanSelection::AllRows),
            sst_selections,
            residual_predicate,
            projected_schema,
            scan_schema,
            limit,
            read_ts,
            _snapshot: self.table_snapshot().clone(),
        })
    }
}

async fn prune_sst_selection<E>(
    ctx: &PruneContext<E>,
    data_path: &fusio::path::Path,
    predicate: &Expr,
    read_ts: Timestamp,
    scan_schema: &SchemaRef,
    key_schema: &SchemaRef,
) -> Result<(SstSelection, bool), SsTableError>
where
    E: Executor + Clone + 'static,
{
    let metadata = parquet_metadata_cached(
        Arc::clone(&ctx.fs),
        data_path,
        Arc::clone(&ctx.metadata_cache),
        ctx.executor.clone(),
    )
    .await?;
    let options = ArrowReaderOptions::new().with_page_index(true);
    let arrow_metadata = ArrowReaderMetadata::try_new(Arc::clone(&metadata), options)
        .map_err(SsTableError::Parquet)?;
    let schema = arrow_metadata.schema();
    let (sanitized_predicate, dropped_for_sst) =
        sanitize_predicate_for_sst_schema(predicate, scan_schema, None, schema);
    let requires_residual = dropped_for_sst
        || split_predicate_for_row_filter(&sanitized_predicate, schema)
            .residual
            .is_some();
    let commit_predicate = Expr::lt_eq(MVCC_COMMIT_COL, ScalarValue::UInt64(Some(read_ts.get())));
    let prune_predicate = if matches!(sanitized_predicate, Expr::True) {
        commit_predicate
    } else {
        Expr::and(vec![sanitized_predicate, commit_predicate])
    };
    let mut provider = SstBloomFilterProvider::new(
        Arc::clone(&ctx.fs),
        data_path.clone(),
        Arc::clone(&metadata),
        ctx.executor.clone(),
        Arc::clone(&ctx.bloom_cache),
    );
    let prune_result =
        if let Some(pruner) = pruner_for_schema::<E>(Arc::clone(&ctx.pruner_cache), schema).await {
            pruner
                .prune_ir_with_bloom_provider(
                    metadata.as_ref(),
                    std::slice::from_ref(&prune_predicate),
                    &mut provider,
                )
                .await
        } else {
            PruneRequest::new(metadata.as_ref(), schema.as_ref())
                .with_predicate(&prune_predicate)
                .enable_page_index(true)
                .enable_bloom_filter(true)
                .prune_async(&mut provider)
                .await
        };
    let mut row_groups = prune_result.row_groups().to_vec();
    // Preserve PK-ascending scan order by keeping row groups in file order.
    row_groups.sort_unstable();
    row_groups.dedup();
    let selected_row_groups_rows = if row_groups.is_empty() {
        0usize
    } else {
        row_groups
            .iter()
            .map(|idx| {
                usize::try_from(metadata.row_group(*idx).num_rows()).map_err(|_| {
                    SsTableError::Parquet(ParquetError::General(
                        "parquet row group count exceeds usize::MAX".to_string(),
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<usize>()
    };
    let total_rows = selected_row_groups_rows;
    let row_set = match prune_result.row_selection().cloned() {
        Some(selection) => RowSet::from_row_selection(total_rows, selection).map_err(|err| {
            SsTableError::RowSelection {
                reason: err.to_string(),
            }
        })?,
        None => RowSet::all(total_rows),
    };
    let total_row_groups = metadata.num_row_groups();
    let row_groups = if row_groups.len() == total_row_groups {
        None
    } else {
        Some(row_groups)
    };

    let (projection, projected_schema) =
        sst_projection_from_metadata(&arrow_metadata, scan_schema, key_schema)?;

    Ok((
        SstSelection {
            row_groups,
            row_set,
            metadata,
            projection,
            projected_schema,
            delete_selection: None,
        },
        requires_residual,
    ))
}

fn sst_projection_from_metadata(
    arrow_metadata: &ArrowReaderMetadata,
    scan_schema: &SchemaRef,
    key_schema: &SchemaRef,
) -> Result<(ProjectionMask, SchemaRef), SsTableError> {
    let file_schema = arrow_metadata.schema();
    let mut root_indices_set = BTreeSet::new();
    let mut missing_fields: Vec<Arc<arrow_schema::Field>> = Vec::new();

    // Primary key columns must physically exist in every SSTable.
    for key_field in key_schema.fields() {
        let Some(idx) = find_matching_field_index(file_schema.as_ref(), key_field.as_ref()) else {
            return Err(KeyExtractError::NoSuchField {
                name: key_field.name().to_string(),
            }
            .into());
        };
        root_indices_set.insert(idx);
    }

    // Scan schema columns: include physical root index if present in this SSTable, or record for
    // Schema-on-Read null backfilling if absent (written prior to schema evolution).
    for scan_field in scan_schema.fields() {
        if let Some(idx) = find_matching_field_index(file_schema.as_ref(), scan_field.as_ref()) {
            if file_schema.field(idx).data_type() != scan_field.data_type() {
                return Err(KeyExtractError::WrongType {
                    col: idx,
                    expected: scan_field.data_type().clone(),
                    actual: file_schema.field(idx).data_type().clone(),
                }
                .into());
            }
            root_indices_set.insert(idx);
        } else if !missing_fields.iter().any(|existing| {
            find_matching_field_index(
                &Schema::new(vec![existing.as_ref().clone()]),
                scan_field.as_ref(),
            )
            .is_some()
        }) {
            missing_fields.push(Arc::new(scan_field.as_ref().clone().with_nullable(true)));
        }
    }

    // `_commit_ts` must physically exist in every SSTable.
    let Some(commit_idx) = file_schema
        .fields()
        .iter()
        .position(|field| field.name() == MVCC_COMMIT_COL)
    else {
        return Err(KeyExtractError::NoSuchField {
            name: MVCC_COMMIT_COL.to_string(),
        }
        .into());
    };
    root_indices_set.insert(commit_idx);

    let root_indices: Vec<usize> = root_indices_set.into_iter().collect();
    let mut projected_fields: Vec<Arc<arrow_schema::Field>> = root_indices
        .iter()
        .map(|&idx| Arc::clone(&file_schema.fields()[idx]))
        .collect();
    projected_fields.extend(missing_fields);

    let projected_schema = Arc::new(Schema::new(projected_fields));
    let projection = ProjectionMask::roots(arrow_metadata.parquet_schema(), root_indices);
    Ok((projection, projected_schema))
}

fn expr_column_compatible_with_sst(
    column: &str,
    scan_schema: &SchemaRef,
    fallback_schema: Option<&SchemaRef>,
    sst_schema: &SchemaRef,
) -> bool {
    if column == MVCC_COMMIT_COL {
        return sst_schema
            .fields()
            .iter()
            .any(|field| field.name() == MVCC_COMMIT_COL);
    }
    let target_field = scan_schema
        .fields()
        .iter()
        .rev()
        .find(|field| field.name() == column)
        .or_else(|| {
            fallback_schema.and_then(|schema| {
                schema
                    .fields()
                    .iter()
                    .rev()
                    .find(|field| field.name() == column)
            })
        });
    let Some(target_field) = target_field else {
        return false;
    };
    let Some(sst_idx) = find_matching_field_index(sst_schema.as_ref(), target_field.as_ref())
    else {
        return false;
    };
    let sst_field = sst_schema.field(sst_idx);
    sst_field.name() == column && sst_field.data_type() == target_field.data_type()
}

fn all_expr_columns_compatible_with_sst(
    expr: &Expr,
    scan_schema: &SchemaRef,
    fallback_schema: Option<&SchemaRef>,
    sst_schema: &SchemaRef,
) -> bool {
    match expr {
        Expr::True | Expr::False => true,
        Expr::Cmp { column, .. }
        | Expr::Between { column, .. }
        | Expr::InList { column, .. }
        | Expr::StartsWith { column, .. }
        | Expr::IsNull { column, .. }
        | Expr::BloomFilterEq { column, .. }
        | Expr::BloomFilterInList { column, .. } => {
            expr_column_compatible_with_sst(column, scan_schema, fallback_schema, sst_schema)
        }
        Expr::Not(child) => {
            all_expr_columns_compatible_with_sst(child, scan_schema, fallback_schema, sst_schema)
        }
        Expr::And(children) | Expr::Or(children) => children.iter().all(|child| {
            all_expr_columns_compatible_with_sst(child, scan_schema, fallback_schema, sst_schema)
        }),
        _ => false,
    }
}

fn sanitize_predicate_for_sst_schema(
    predicate: &Expr,
    scan_schema: &SchemaRef,
    fallback_schema: Option<&SchemaRef>,
    sst_schema: &SchemaRef,
) -> (Expr, bool) {
    match predicate {
        Expr::True | Expr::False => (predicate.clone(), false),
        Expr::And(children) => {
            let mut kept = Vec::with_capacity(children.len());
            let mut dropped_any = false;
            for child in children {
                let (sanitized, dropped) = sanitize_predicate_for_sst_schema(
                    child,
                    scan_schema,
                    fallback_schema,
                    sst_schema,
                );
                if dropped {
                    dropped_any = true;
                }
                if !matches!(sanitized, Expr::True) {
                    kept.push(sanitized);
                }
            }
            let combined = match kept.len() {
                0 => Expr::True,
                1 => kept.pop().unwrap_or(Expr::True),
                _ => Expr::And(kept),
            };
            (combined, dropped_any)
        }
        other => {
            if all_expr_columns_compatible_with_sst(other, scan_schema, fallback_schema, sst_schema)
            {
                (other.clone(), false)
            } else {
                (Expr::True, true)
            }
        }
    }
}

fn reproject_sst_selection(
    selection: &mut SstSelection,
    scan_schema: &SchemaRef,
    key_schema: &SchemaRef,
) -> Result<(), SsTableError> {
    let options = ArrowReaderOptions::new().with_page_index(true);
    let arrow_metadata = ArrowReaderMetadata::try_new(Arc::clone(&selection.metadata), options)
        .map_err(SsTableError::Parquet)?;
    let (projection, projected_schema) =
        sst_projection_from_metadata(&arrow_metadata, scan_schema, key_schema)?;
    selection.projection = projection;
    selection.projected_schema = projected_schema;
    Ok(())
}

async fn plan_delete_sidecar_selection<E>(
    fs: Arc<dyn DynFs>,
    delete_path: &fusio::path::Path,
    key_schema: &SchemaRef,
    metadata_cache: Arc<E::Mutex<ParquetMetadataCache>>,
    executor: E,
) -> Result<DeleteSelection, SsTableError>
where
    E: Executor + Clone + 'static,
{
    let metadata = parquet_metadata_cached(fs, delete_path, metadata_cache, executor).await?;
    let options = ArrowReaderOptions::new().with_page_index(true);
    let arrow_metadata = ArrowReaderMetadata::try_new(Arc::clone(&metadata), options)
        .map_err(SsTableError::Parquet)?;
    let file_schema = arrow_metadata.schema();
    let parquet_schema = arrow_metadata.parquet_schema();

    let mut required = BTreeSet::new();
    for field in key_schema.fields() {
        required.insert(field.name().to_string());
    }
    required.insert(MVCC_COMMIT_COL.to_string());

    let mut remaining = required;
    let mut root_indices = Vec::new();
    for (idx, field) in file_schema.fields().iter().enumerate() {
        if remaining.remove(field.name()) {
            root_indices.push(idx);
        }
    }

    if let Some(missing) = remaining.iter().next() {
        return Err(KeyExtractError::NoSuchField {
            name: missing.to_string(),
        }
        .into());
    }

    let projection = ProjectionMask::roots(parquet_schema, root_indices);
    Ok(DeleteSelection {
        metadata,
        projection,
    })
}

impl<FS, E> DbInner<FS, E>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    /// Execute the scan plan with MVCC visibility
    #[cfg(test)]
    pub(crate) async fn execute_scan<'a>(
        &'a self,
        plan: ScanPlan,
    ) -> Result<impl Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a, crate::db::DBError>
    {
        let result_projection = plan
            .projected_schema
            .clone()
            .unwrap_or_else(|| self.current_schema());
        let scan_schema = Arc::clone(&plan.scan_schema);
        let streams = self.build_scan_streams(&plan, None).await?;

        if streams.is_empty() {
            let stream = stream::empty::<Result<RecordBatch, crate::db::DBError>>();
            return Ok(Box::pin(stream)
                as Pin<
                    Box<dyn Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a>,
                >);
        }

        let ScanPlan {
            residual_predicate,
            limit,
            ..
        } = plan;
        let needs_post_filter = residual_predicate.is_some();
        let limit_for_merge = if needs_post_filter { None } else { limit };
        let limit_for_package = if needs_post_filter { limit } else { None };
        let merge = MergeStream::from_vec(streams, limit_for_merge, Some(Order::Asc))
            .await
            .map_err(crate::db::DBError::from)?;
        let pkg_batch_size = limit.map_or(DEFAULT_SCAN_BATCH_ROWS, |l| {
            l.clamp(1, DEFAULT_SCAN_BATCH_ROWS)
        });
        let package = PackageStream::with_limit(
            pkg_batch_size,
            merge,
            Arc::clone(&scan_schema),
            Arc::clone(&result_projection),
            residual_predicate,
            limit_for_package,
        )
        .map_err(crate::db::DBError::from)?;

        let mapped = package.map(|result| result.map_err(crate::db::DBError::from));
        Ok(Box::pin(mapped)
            as Pin<
                Box<dyn Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a>,
            >)
    }

    pub(crate) async fn build_scan_streams<'a>(
        &'a self,
        plan: &ScanPlan,
        txn_scan: Option<TransactionScan<'a>>,
    ) -> Result<Vec<ScanStream<'a, E>>, crate::db::DBError> {
        let mut streams = Vec::new();
        if let Some(txn_scan) = txn_scan {
            streams.push(ScanStream::from(txn_scan));
        }
        let scan_schema = Arc::clone(&plan.scan_schema);
        let current_schema = self.current_schema();
        let key_schema = self.extractor().key_schema();
        if !plan.mutable_row_set.is_empty() {
            let mutable_scan = match &plan.mutable_selection {
                ScanSelection::AllRows | ScanSelection::Sst(_) => OwnedMutableScan::from_guard(
                    self.mem.read(),
                    Some(Arc::clone(&scan_schema)),
                    plan.read_ts,
                )?,
                ScanSelection::KeyRange(range) => OwnedMutableScan::from_guard_range(
                    self.mem.read(),
                    Some(Arc::clone(&scan_schema)),
                    plan.read_ts,
                    range.start.clone(),
                    range.end.clone(),
                )?,
            };
            streams.push(ScanStream::from(mutable_scan));
        }

        let immutables: Vec<Arc<ImmutableSegment>> = {
            let seal = self.seal_state_lock();
            plan.immutable_indexes
                .iter()
                .filter_map(|idx| seal.immutables.get(*idx).cloned())
                .collect()
        };
        for segment in immutables {
            let owned = match &plan.immutable_selection {
                ScanSelection::AllRows | ScanSelection::Sst(_) => OwnedImmutableScan::from_arc(
                    Arc::clone(&segment),
                    Some(Arc::clone(&scan_schema)),
                    plan.read_ts,
                )?,
                ScanSelection::KeyRange(range) => OwnedImmutableScan::from_arc_range(
                    Arc::clone(&segment),
                    Some(Arc::clone(&scan_schema)),
                    plan.read_ts,
                    range.start.clone(),
                    range.end.clone(),
                )?,
            };
            streams.push(ScanStream::from(owned));
        }

        // Add SSTable scans for each SST entry in the plan
        for sst in plan.sst_selections() {
            let selection = match &sst.selection {
                ScanSelection::Sst(selection) => selection,
                ScanSelection::AllRows => {
                    return Err(crate::db::DBError::SsTable(
                        SsTableError::InvalidScanSelection {
                            selection: "AllRows",
                        },
                    ));
                }
                ScanSelection::KeyRange(_) => {
                    return Err(crate::db::DBError::SsTable(
                        SsTableError::InvalidScanSelection {
                            selection: "KeyRange",
                        },
                    ));
                }
            };
            let data_path = storage_path_from_manifest(&self.sst_root, sst.entry.data_path());
            let executor: E = (**self.executor()).clone();

            let projected_schema = Arc::clone(&selection.projected_schema);
            let projection_indices = schema_projection_indices(&projected_schema, &scan_schema)?;
            let key_indices = schema_projection_indices(&projected_schema, &key_schema)?;
            let data_extractor: Arc<dyn KeyProjection> =
                projection_for_columns(Arc::clone(&projected_schema), key_indices)?.into();

            let sst_row_filter = plan.pushdown_predicate.as_ref().and_then(|pred| {
                let options = ArrowReaderOptions::new().with_page_index(true);
                let arrow_metadata =
                    ArrowReaderMetadata::try_new(Arc::clone(&selection.metadata), options).ok()?;
                let (sanitized, _) = sanitize_predicate_for_sst_schema(
                    pred,
                    &scan_schema,
                    Some(&current_schema),
                    arrow_metadata.schema(),
                );
                (!matches!(sanitized, Expr::True)).then_some(sanitized)
            });

            let options = ParquetStreamOptions {
                projection: Some(selection.projection.clone()),
                row_groups: selection.row_groups.clone(),
                row_selection: selection.row_set.to_row_selection(),
                row_filter_predicate: sst_row_filter.as_ref(),
            };
            let data_stream = open_parquet_stream_with_metadata(
                Arc::clone(&self.fs),
                data_path,
                Arc::clone(&selection.metadata),
                options,
                executor.clone(),
            )
            .await
            .map_err(crate::db::DBError::SsTable)?;

            // Open delete sidecar stream if present (streaming merge, no eager loading)
            let delete_stream_with_extractor = if let Some(delete_path) = sst.entry.delete_path() {
                let delete_selection = selection.delete_selection.as_ref().ok_or_else(|| {
                    crate::db::DBError::SsTable(SsTableError::InvalidScanSelection {
                        selection: "missing delete sidecar selection",
                    })
                })?;
                let delete_path = storage_path_from_manifest(&self.sst_root, delete_path);
                let options = ParquetStreamOptions {
                    projection: Some(delete_selection.projection.clone()),
                    row_groups: None,
                    row_selection: None,
                    row_filter_predicate: None,
                };
                let stream = open_parquet_stream_with_metadata(
                    Arc::clone(&self.fs),
                    delete_path,
                    Arc::clone(&delete_selection.metadata),
                    options,
                    executor.clone(),
                )
                .await
                .map_err(crate::db::DBError::SsTable)?;
                Some(DeleteStreamWithExtractor {
                    stream,
                    extractor: Arc::clone(self.delete_extractor()),
                })
            } else {
                if selection.delete_selection.is_some() {
                    return Err(crate::db::DBError::SsTable(
                        SsTableError::InvalidScanSelection {
                            selection: "unexpected delete sidecar selection",
                        },
                    ));
                }
                None
            };

            let sstable_scan = SstableScan::new(
                data_stream,
                delete_stream_with_extractor,
                data_extractor,
                projection_indices,
                Some(Order::Asc),
                plan.read_ts,
            )
            .with_target_batch_schema(projected_schema);

            streams.push(ScanStream::from(sstable_scan));
        }

        Ok(streams)
    }

    pub(crate) async fn collect_sst_vectorized_runs(
        &self,
        plan: &ScanPlan,
        exec_scan_schema: &SchemaRef,
    ) -> Result<Vec<crate::query::stream::vectorized::SstVectorizedRun>, crate::db::DBError>
    where
        E: 'static,
    {
        let current_schema = self.current_schema();
        let mut runs = Vec::with_capacity(plan.sst_selections.len());

        for sst in plan.sst_selections() {
            let selection = match &sst.selection {
                ScanSelection::Sst(selection) => selection,
                ScanSelection::AllRows => {
                    return Err(crate::db::DBError::SsTable(
                        SsTableError::InvalidScanSelection {
                            selection: "AllRows",
                        },
                    ));
                }
                ScanSelection::KeyRange(_) => {
                    return Err(crate::db::DBError::SsTable(
                        SsTableError::InvalidScanSelection {
                            selection: "KeyRange",
                        },
                    ));
                }
            };
            let data_path = storage_path_from_manifest(&self.sst_root, sst.entry.data_path());
            let executor: E = (**self.executor()).clone();
            let projected_schema = Arc::clone(&selection.projected_schema);

            let sst_row_filter = plan.pushdown_predicate.as_ref().and_then(|pred| {
                let options = ArrowReaderOptions::new().with_page_index(true);
                let arrow_metadata =
                    ArrowReaderMetadata::try_new(Arc::clone(&selection.metadata), options).ok()?;
                let (sanitized, _) = sanitize_predicate_for_sst_schema(
                    pred,
                    &plan.scan_schema,
                    Some(&current_schema),
                    arrow_metadata.schema(),
                );
                (!matches!(sanitized, Expr::True)).then_some(sanitized)
            });

            let options = ParquetStreamOptions {
                projection: Some(selection.projection.clone()),
                row_groups: selection.row_groups.clone(),
                row_selection: selection.row_set.to_row_selection(),
                row_filter_predicate: sst_row_filter.as_ref(),
            };
            let mut data_stream = open_parquet_stream_with_metadata(
                Arc::clone(&self.fs),
                data_path,
                Arc::clone(&selection.metadata),
                options,
                executor.clone(),
            )
            .await
            .map_err(crate::db::DBError::SsTable)?;

            let mut data_batches = Vec::new();
            while let Some(batch_res) = data_stream.next().await {
                let mut raw_batch =
                    batch_res.map_err(|e| crate::db::DBError::SsTable(SsTableError::Parquet(e)))?;
                if raw_batch.num_rows() == 0 {
                    continue;
                }
                if raw_batch.schema().as_ref() != projected_schema.as_ref() {
                    raw_batch =
                        crate::mode::adapt_record_batch_to_schema(&raw_batch, &projected_schema)?;
                }
                let commit_col = raw_batch
                    .column_by_name(MVCC_COMMIT_COL)
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>())
                    .ok_or_else(|| {
                        crate::db::DBError::SsTable(SsTableError::Parquet(
                            ParquetError::ArrowError(
                                "SST data batch missing UInt64 _commit_ts column".to_string(),
                            ),
                        ))
                    })?
                    .clone();
                if commit_col.null_count() > 0 {
                    return Err(crate::db::DBError::SsTable(SsTableError::Parquet(
                        ParquetError::ArrowError("_commit_ts column contains nulls".to_string()),
                    )));
                }
                let adapted =
                    crate::mode::adapt_record_batch_to_schema(&raw_batch, exec_scan_schema)?;
                data_batches.push((adapted, commit_col));
            }

            let mut delete_batches = Vec::new();
            if let Some(delete_path) = sst.entry.delete_path() {
                let delete_selection = selection.delete_selection.as_ref().ok_or_else(|| {
                    crate::db::DBError::SsTable(SsTableError::InvalidScanSelection {
                        selection: "missing delete sidecar selection",
                    })
                })?;
                let delete_path = storage_path_from_manifest(&self.sst_root, delete_path);
                let del_options = ParquetStreamOptions {
                    projection: Some(delete_selection.projection.clone()),
                    row_groups: None,
                    row_selection: None,
                    row_filter_predicate: None,
                };
                let mut del_stream = open_parquet_stream_with_metadata(
                    Arc::clone(&self.fs),
                    delete_path,
                    Arc::clone(&delete_selection.metadata),
                    del_options,
                    executor,
                )
                .await
                .map_err(crate::db::DBError::SsTable)?;

                while let Some(del_res) = del_stream.next().await {
                    let del_batch = del_res
                        .map_err(|e| crate::db::DBError::SsTable(SsTableError::Parquet(e)))?;
                    if del_batch.num_rows() == 0 {
                        continue;
                    }
                    let commit_col = del_batch
                        .column_by_name(MVCC_COMMIT_COL)
                        .and_then(|c| c.as_any().downcast_ref::<arrow_array::UInt64Array>())
                        .ok_or_else(|| {
                            crate::db::DBError::SsTable(SsTableError::Parquet(
                                ParquetError::ArrowError(
                                    "SST delete sidecar missing UInt64 _commit_ts column"
                                        .to_string(),
                                ),
                            ))
                        })?
                        .clone();
                    delete_batches.push((del_batch, commit_col));
                }
            } else if selection.delete_selection.is_some() {
                return Err(crate::db::DBError::SsTable(
                    SsTableError::InvalidScanSelection {
                        selection: "unexpected delete sidecar selection",
                    },
                ));
            }

            runs.push(crate::query::stream::vectorized::SstVectorizedRun {
                data_batches,
                delete_batches,
            });
        }

        Ok(runs)
    }

    pub(crate) fn scan_immutable_rows_at(
        &self,
        read_ts: Timestamp,
    ) -> Result<Vec<(KeyRow, DynRow)>, KeyExtractError> {
        let mut rows = Vec::new();
        let segments = self.seal_state_lock().immutables.clone();
        for segment in segments {
            let scan = segment.scan_visible(None, read_ts)?;
            for result in scan {
                match result {
                    Ok(ImmutableVisibleEntry::Row(key_view, row_raw)) => {
                        let row = row_raw.into_owned().map_err(|err| {
                            KeyExtractError::Arrow(arrow_schema::ArrowError::ComputeError(
                                err.to_string(),
                            ))
                        })?;
                        let (key_row, _) = key_view.into_parts();
                        rows.push((key_row, row));
                    }
                    Ok(ImmutableVisibleEntry::Tombstone(_)) => {}
                    Err(err) => return Err(KeyExtractError::from(err)),
                }
            }
        }
        Ok(rows)
    }

    pub(crate) fn scan_mutable_rows_at(
        &self,
        read_ts: Timestamp,
    ) -> Result<Vec<(KeyRow, DynRow)>, KeyExtractError> {
        let mut rows = Vec::new();
        let mem = self.mem.read();
        let scan = mem.scan_visible(None, read_ts)?;
        for entry in scan {
            match entry {
                Ok(DynRowScanEntry::Row(key_view, row_raw)) => {
                    let row = row_raw.into_owned().map_err(|err| {
                        KeyExtractError::Arrow(arrow_schema::ArrowError::ComputeError(
                            err.to_string(),
                        ))
                    })?;
                    let (key_row, _) = key_view.into_parts();
                    rows.push((key_row, row));
                }
                Ok(DynRowScanEntry::Tombstone(_)) => {}
                Err(err) => return Err(KeyExtractError::from(err)),
            }
        }
        Ok(rows)
    }

    /// Begin building a scan query with fluent API.
    #[cfg(test)]
    pub fn scan(&self) -> ScanBuilder<'_, FS, E> {
        ScanBuilder::new(self)
    }

    #[inline]
    pub(crate) fn mutable_mem(&self) -> &crate::inmem::mutable::memtable::DynMem {
        &self.mem
    }

    pub(crate) fn immutable_segments_by_indexes(
        &self,
        indexes: &[usize],
    ) -> Vec<Arc<ImmutableSegment>> {
        let seal = self.seal_state_lock();
        indexes
            .iter()
            .filter_map(|idx| seal.immutables.get(*idx).cloned())
            .collect()
    }

    pub(crate) fn clone_immutable_segments(&self) -> Vec<Arc<ImmutableSegment>> {
        self.seal_state_lock().immutables.clone()
    }

    #[cfg(test)]
    pub(crate) fn seal_mutable_to_immutable_for_test(&self) -> Result<(), KeyExtractError> {
        if let Some(seg) = self.mem.seal_now()? {
            let range = self.take_mutable_wal_range();
            self.add_immutable(seg, range);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) async fn flush_immutables_for_test(
        &self,
        sst_id: u64,
    ) -> Result<crate::ondisk::sstable::SsTable, SsTableError> {
        use crate::ondisk::sstable::{SsTableConfig, SsTableDescriptor, SsTableId};

        let sst_cfg = Arc::new(
            SsTableConfig::new(
                self.current_schema(),
                Arc::clone(&self.fs),
                self.sst_root.clone(),
            )
            .with_key_extractor(Arc::clone(self.extractor())),
        );
        self.flush_immutables_with_descriptor(
            sst_cfg,
            SsTableDescriptor::new(SsTableId::new(sst_id), 0),
        )
        .await
    }
}

impl<FS, E> super::DB<FS, E>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    #[inline]
    pub(crate) fn inner_ref(&self) -> &DbInner<FS, E> {
        &self.inner
    }
}

/// Snapshot source for scan operations.
///
/// Controls whether a scan uses a pre-existing snapshot or creates one lazily.
pub(crate) enum SnapshotSource<'a> {
    /// Create a new snapshot when the scan executes (DB-level scan).
    Lazy,
    /// Use a pre-existing snapshot (Snapshot::scan or Transaction::scan).
    Preexisting(&'a TxSnapshot),
}

/// Staged mutations to overlay on scan results (for Transaction::scan).
pub(crate) struct StagedOverlay<'a> {
    /// Staged mutations (uncommitted writes).
    pub(crate) staging: &'a BTreeMap<KeyOwned, DynMutation<DynRow, ()>>,
    /// Schema for the staged rows.
    pub(crate) schema: &'a SchemaRef,
}

/// Fluent builder for constructing scan queries.
///
/// Use [`crate::db::DB::scan`] to create a new builder, then chain methods to
/// configure the scan before executing with [`stream`](ScanBuilder::stream) or
/// [`collect`](ScanBuilder::collect). Transaction and snapshot scan variants
/// wrap the same builder internally.
///
/// # Scan Hierarchy
///
/// All scans ultimately use `Snapshot` for MVCC visibility:
/// - `Snapshot::scan()` - Core implementation using a pre-existing snapshot
/// - `Transaction::scan()` - Wraps snapshot scan + overlays uncommitted writes
/// - `DB::scan()` - Creates an ephemeral snapshot internally
///
/// # Example
///
/// ```no_run
/// use std::sync::Arc;
///
/// use arrow_array::{Int32Array, RecordBatch, StringArray};
/// use arrow_schema::{DataType, Field, Schema};
/// use fusio::{executor::tokio::TokioExecutor, mem::fs::InMemoryFs};
/// use tonbo::{
///     db::{DB, DbBuilder, Expr, ScalarValue},
///     schema::SchemaBuilder,
/// };
///
/// #[tokio::main]
/// async fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let schema = Arc::new(Schema::new(vec![
///         Field::new("id", DataType::Utf8, false),
///         Field::new("value", DataType::Int32, false),
///     ]));
///     let config = SchemaBuilder::from_schema(Arc::clone(&schema))
///         .primary_key("id")
///         .build()?;
///
///     // In-memory DB; use DbBuilder::on_disk/object_store for durable backends.
///     let db: DB<InMemoryFs, TokioExecutor> = DbBuilder::from_schema_key_name(schema, "id")?
///         .in_memory("scan-example")?
///         .open_with_executor(Arc::new(TokioExecutor::default()))
///         .await?;
///
///     // Seed data
///     let batch = RecordBatch::try_new(
///         Arc::clone(&config.schema()),
///         vec![
///             Arc::new(StringArray::from(vec!["a", "b"])) as _,
///             Arc::new(Int32Array::from(vec![1, 2])) as _,
///         ],
///     )?;
///     db.ingest(batch).await?;
///
///     // Scan with predicate + limit
///     let pred = Expr::eq("id", ScalarValue::Utf8(Some("a".to_string())));
///     let batches = db.scan().filter(pred).limit(1).collect().await?;
///     assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
///     Ok(())
/// }
/// ```
pub struct ScanBuilder<'a, FS, E>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    db: &'a DbInner<FS, E>,
    /// Snapshot source: lazy (DB scan) or pre-existing (Snapshot/Transaction scan).
    snapshot_source: SnapshotSource<'a>,
    /// Optional staged mutations overlay (Transaction scan only).
    staged_overlay: Option<StagedOverlay<'a>>,
    predicate: Option<Expr>,
    projection: Option<SchemaRef>,
    limit: Option<usize>,
}

impl<'a, FS, E> ScanBuilder<'a, FS, E>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    /// Create a new scan builder for DB-level scans (lazy snapshot, no staging).
    pub(crate) fn new(db: &'a DbInner<FS, E>) -> Self {
        Self {
            db,
            snapshot_source: SnapshotSource::Lazy,
            staged_overlay: None,
            predicate: None,
            projection: None,
            limit: None,
        }
    }

    /// Create a scan builder from an existing snapshot (core scan implementation).
    ///
    /// This is used by `Snapshot::scan()` and forms the basis for all other scans.
    pub(crate) fn from_snapshot(db: &'a DbInner<FS, E>, snapshot: &'a TxSnapshot) -> Self {
        Self {
            db,
            snapshot_source: SnapshotSource::Preexisting(snapshot),
            staged_overlay: None,
            predicate: None,
            projection: None,
            limit: None,
        }
    }

    /// Create a scan builder from an existing snapshot using the public DB handle.
    ///
    /// This is the public entry point for `Snapshot::scan(&db)`.
    pub(crate) fn from_snapshot_with_db(
        db: &'a super::DB<FS, E>,
        snapshot: &'a TxSnapshot,
    ) -> Self {
        Self::from_snapshot(&db.inner, snapshot)
    }

    /// Create a new scan builder with transaction context (includes staging buffer).
    ///
    /// Used by `Transaction::scan()` to include uncommitted writes.
    pub(crate) fn with_transaction_overlay(
        db: &'a DbInner<FS, E>,
        snapshot: &'a TxSnapshot,
        staging: &'a BTreeMap<KeyOwned, DynMutation<DynRow, ()>>,
        schema: &'a SchemaRef,
    ) -> Self {
        Self {
            db,
            snapshot_source: SnapshotSource::Preexisting(snapshot),
            staged_overlay: Some(StagedOverlay { staging, schema }),
            predicate: None,
            projection: None,
            limit: None,
        }
    }

    /// Set the filter predicate for this scan.
    ///
    /// Only rows matching the predicate will be returned.
    /// If not called, all rows are returned.
    #[must_use]
    pub fn filter(mut self, predicate: Expr) -> Self {
        self.predicate = Some(predicate);
        self
    }

    /// Set the projection schema for this scan.
    ///
    /// Only the specified columns will be returned in the result batches.
    /// If not called, all columns are returned.
    #[must_use]
    pub fn projection(mut self, schema: SchemaRef) -> Self {
        self.projection = Some(schema);
        self
    }

    /// Limit the number of rows returned by this scan.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Execute the scan and return a stream of record batches.
    pub async fn stream(
        self,
    ) -> Result<impl Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a, crate::db::DBError>
    {
        let (stream, _) = self.stream_with_profile().await?;
        Ok(stream)
    }

    /// Execute the scan and return both stream and setup-phase timing profile.
    pub async fn stream_with_profile(
        self,
    ) -> Result<
        (
            impl Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a,
            ScanSetupProfile,
        ),
        crate::db::DBError,
    > {
        // Take ownership of all fields upfront to avoid partial move issues
        let Self {
            db,
            snapshot_source,
            staged_overlay,
            predicate,
            projection,
            limit,
        } = self;

        let predicate = predicate.unwrap_or(Expr::True);
        let mut profile = ScanSetupProfile::default();

        // Resolve snapshot: use pre-existing or create new one
        let snapshot = match snapshot_source {
            SnapshotSource::Preexisting(snap) => snap.clone(),
            SnapshotSource::Lazy => {
                let started = Instant::now();
                let snapshot = db.begin_snapshot().await?;
                profile.snapshot_ns = duration_ns_u64(started.elapsed());
                snapshot
            }
        };

        // Build transaction scan if we have staged mutations
        let txn_scan = match staged_overlay {
            Some(overlay) if !overlay.staging.is_empty() => {
                // We need to plan first to get the scan_schema
                let started = Instant::now();
                let plan = snapshot
                    .plan_scan_with_context(db, &predicate, projection.as_ref(), limit, true)
                    .await?;
                profile.plan_scan_ns = duration_ns_u64(started.elapsed());
                Some((
                    TransactionScan::new(
                        overlay.staging,
                        overlay.schema,
                        plan.read_ts,
                        Some(&plan.scan_schema),
                    )
                    .map_err(crate::db::DBError::from)?,
                    plan,
                ))
            }
            _ => None,
        };

        // Build plan (reuse if already created for transaction scan)
        let plan = match txn_scan {
            Some((scan, plan)) => {
                // Execute with transaction scan overlay
                return execute_with_txn_scan(db, plan, Some(scan), profile).await;
            }
            None => {
                let started = Instant::now();
                let plan = snapshot
                    .plan_scan(db, &predicate, projection.as_ref(), limit)
                    .await?;
                profile.plan_scan_ns = duration_ns_u64(started.elapsed());
                plan
            }
        };

        execute_with_txn_scan(db, plan, None, profile).await
    }

    /// Execute the scan and collect all batches into a vector.
    pub async fn collect(self) -> Result<Vec<RecordBatch>, crate::db::DBError> {
        let can_vectorize = self.staged_overlay.is_none() && {
            let ks = self.db.extractor().key_schema();
            ks.fields().len() == 1
                && matches!(ks.field(0).data_type(), DataType::Binary | DataType::Utf8)
        };
        if can_vectorize {
            let predicate = self.predicate.clone().unwrap_or(Expr::True);
            let snapshot = match self.snapshot_source {
                SnapshotSource::Preexisting(snap) => snap.clone(),
                SnapshotSource::Lazy => self.db.begin_snapshot().await?,
            };
            let plan = snapshot
                .plan_scan(self.db, &predicate, self.projection.as_ref(), self.limit)
                .await?;
            if let Some(batches) =
                crate::query::stream::vectorized::collect_vectorized_scan(self.db, &plan).await?
            {
                return Ok(batches);
            }
            let (stream, _) =
                execute_with_txn_scan(self.db, plan, None, ScanSetupProfile::default()).await?;
            return stream.try_collect().await;
        }
        self.stream().await?.try_collect().await
    }
}

async fn execute_with_txn_scan<'a, FS, E>(
    db: &'a DbInner<FS, E>,
    plan: ScanPlan,
    txn_scan: Option<TransactionScan<'a>>,
    mut profile: ScanSetupProfile,
) -> Result<
    (
        Pin<Box<dyn Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a>>,
        ScanSetupProfile,
    ),
    crate::db::DBError,
>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    let result_projection = plan
        .projected_schema
        .clone()
        .unwrap_or_else(|| db.current_schema());
    let scan_schema = Arc::clone(&plan.scan_schema);
    let build_streams_started = Instant::now();
    let streams = db.build_scan_streams(&plan, txn_scan).await?;
    profile.build_scan_streams_ns = duration_ns_u64(build_streams_started.elapsed());

    if streams.is_empty() {
        let stream = stream::empty::<Result<RecordBatch, crate::db::DBError>>();
        return Ok((
            Box::pin(stream)
                as Pin<Box<dyn Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a>>,
            profile,
        ));
    }

    let ScanPlan {
        residual_predicate,
        limit,
        ..
    } = plan;
    let needs_post_filter = residual_predicate.is_some();
    let limit_for_merge = if needs_post_filter { None } else { limit };
    let limit_for_package = if needs_post_filter { limit } else { None };
    // Only apply limit early when no post-merge filtering is required.
    let merge_started = Instant::now();
    let merge = MergeStream::from_vec(streams, limit_for_merge, Some(Order::Asc))
        .await
        .map_err(crate::db::DBError::from)?;
    profile.merge_init_ns = duration_ns_u64(merge_started.elapsed());
    let package_started = Instant::now();
    let pkg_batch_size = limit.map_or(DEFAULT_SCAN_BATCH_ROWS, |l| {
        l.clamp(1, DEFAULT_SCAN_BATCH_ROWS)
    });
    let package = PackageStream::with_limit(
        pkg_batch_size,
        merge,
        Arc::clone(&scan_schema),
        Arc::clone(&result_projection),
        residual_predicate,
        limit_for_package,
    )
    .map_err(crate::db::DBError::from)?;
    profile.package_init_ns = duration_ns_u64(package_started.elapsed());

    let mapped = package.map(|result| result.map_err(crate::db::DBError::from));
    Ok((
        Box::pin(mapped)
            as Pin<Box<dyn Stream<Item = Result<RecordBatch, crate::db::DBError>> + 'a>>,
        profile,
    ))
}

fn duration_ns_u64(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn find_bloom_filter_column(predicate: &Expr) -> Option<&str> {
    match predicate {
        Expr::BloomFilterEq { column, .. } | Expr::BloomFilterInList { column, .. } => {
            Some(column.as_str())
        }
        Expr::And(children) | Expr::Or(children) => children
            .iter()
            .find_map(|child| find_bloom_filter_column(child)),
        Expr::Not(child) => find_bloom_filter_column(child.as_ref()),
        _ => None,
    }
}

#[derive(Debug)]
struct NonSstPredicateSplit {
    pushdown: Option<Expr>,
    residual: Option<Expr>,
}

fn split_predicate_for_non_sst(predicate: &Expr, key_schema: &SchemaRef) -> NonSstPredicateSplit {
    if matches!(predicate, Expr::True) {
        return NonSstPredicateSplit {
            pushdown: None,
            residual: None,
        };
    }
    if matches!(predicate, Expr::False) {
        return NonSstPredicateSplit {
            pushdown: Some(Expr::False),
            residual: None,
        };
    }
    if key_schema.fields().len() != 1 {
        return NonSstPredicateSplit {
            pushdown: None,
            residual: Some(predicate.clone()),
        };
    }
    let Some(key_field) = key_schema.fields().first() else {
        return NonSstPredicateSplit {
            pushdown: None,
            residual: Some(predicate.clone()),
        };
    };
    split_predicate_for_non_sst_inner(predicate, key_field.name(), key_field.data_type())
}

fn split_predicate_for_non_sst_inner(
    predicate: &Expr,
    key_column: &str,
    key_type: &DataType,
) -> NonSstPredicateSplit {
    match predicate {
        Expr::True => NonSstPredicateSplit {
            pushdown: None,
            residual: None,
        },
        Expr::False => NonSstPredicateSplit {
            pushdown: Some(Expr::False),
            residual: None,
        },
        Expr::Cmp { column, op, .. } => {
            if column != key_column || matches!(op, aisle::CmpOp::NotEq) {
                return NonSstPredicateSplit {
                    pushdown: None,
                    residual: Some(predicate.clone()),
                };
            }
            NonSstPredicateSplit {
                pushdown: Some(predicate.clone()),
                residual: None,
            }
        }
        Expr::Between { column, .. } => {
            if column != key_column {
                return NonSstPredicateSplit {
                    pushdown: None,
                    residual: Some(predicate.clone()),
                };
            }
            NonSstPredicateSplit {
                pushdown: Some(predicate.clone()),
                residual: None,
            }
        }
        Expr::StartsWith { column, prefix } => {
            if column != key_column || prefix.is_empty() || !is_string_key_type(key_type) {
                return NonSstPredicateSplit {
                    pushdown: None,
                    residual: Some(predicate.clone()),
                };
            }
            // Non-SST scans rely on key-range pruning for StartsWith. If there is
            // no strict upper bound, keep a residual filter to avoid false positives.
            if next_prefix_string(prefix).is_none() {
                return NonSstPredicateSplit {
                    pushdown: None,
                    residual: Some(predicate.clone()),
                };
            }
            NonSstPredicateSplit {
                pushdown: Some(predicate.clone()),
                residual: None,
            }
        }
        Expr::And(children) => {
            let mut pushdown = Vec::new();
            let mut residual = Vec::new();
            for child in children {
                let split = split_predicate_for_non_sst_inner(child, key_column, key_type);
                if let Some(expr) = split.pushdown {
                    pushdown.push(expr);
                }
                if let Some(expr) = split.residual {
                    residual.push(expr);
                }
            }
            NonSstPredicateSplit {
                pushdown: combine_and_parts(pushdown),
                residual: combine_and_parts(residual),
            }
        }
        _ => NonSstPredicateSplit {
            pushdown: None,
            residual: Some(predicate.clone()),
        },
    }
}

fn is_string_key_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn combine_and_parts(mut predicates: Vec<Expr>) -> Option<Expr> {
    match predicates.len() {
        0 => None,
        1 => Some(predicates.remove(0)),
        _ => Some(Expr::and(predicates)),
    }
}

fn combine_predicates_with_and(lhs: Option<Expr>, rhs: Option<Expr>) -> Option<Expr> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(Expr::and(vec![lhs, rhs])),
        (Some(expr), None) | (None, Some(expr)) => Some(expr),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn split_non_sst_true_with_composite_key_keeps_residual_empty() {
        let key_schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Utf8, false),
            Field::new("k2", DataType::Int64, false),
        ]));
        let split = split_predicate_for_non_sst(&Expr::True, &key_schema);
        assert!(split.pushdown.is_none());
        assert!(split.residual.is_none());
    }

    #[test]
    fn split_non_sst_starts_with_without_upper_bound_requires_residual() {
        let key_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let predicate = Expr::StartsWith {
            column: "id".to_string(),
            prefix: char::MAX.to_string(),
        };

        let split = split_predicate_for_non_sst(&predicate, &key_schema);
        assert!(split.pushdown.is_none());
        assert!(split.residual.is_some());
    }

    #[test]
    fn split_non_sst_starts_with_unicode_gap_keeps_full_pushdown() {
        let key_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let predicate = Expr::StartsWith {
            column: "id".to_string(),
            prefix: "\u{d7ff}".to_string(),
        };

        let split = split_predicate_for_non_sst(&predicate, &key_schema);
        assert!(split.pushdown.is_some());
        assert!(split.residual.is_none());
    }

    #[test]
    fn split_non_sst_starts_with_on_non_string_key_requires_residual() {
        let key_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let predicate = Expr::StartsWith {
            column: "id".to_string(),
            prefix: "12".to_string(),
        };

        let split = split_predicate_for_non_sst(&predicate, &key_schema);
        assert!(split.pushdown.is_none());
        assert!(split.residual.is_some());
    }
}
