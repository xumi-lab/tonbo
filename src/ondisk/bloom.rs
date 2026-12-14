//! Bloom filter loading utilities for Parquet-backed SSTs.

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::Arc,
};

use bytes::Bytes;
use fusio::{
    DynFs,
    dynamic::DynFile,
    executor::{Executor, Mutex},
};
use fusio_parquet::reader::AsyncReader;
use futures::FutureExt;
use parquet::{
    arrow::{arrow_reader::ArrowReaderOptions, async_reader::AsyncFileReader},
    bloom_filter::Sbbf,
    errors::ParquetError,
    file::metadata::ParquetMetaData,
};

use crate::ondisk::scan::UnpinExec;

const DEFAULT_BLOOM_CACHE_ENTRIES: usize = 256;
const DEFAULT_RANGE_COALESCE_GAP_BYTES: u64 = 64 * 1024;

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct BloomCacheKey {
    path: fusio::path::Path,
    row_group: usize,
    column: usize,
}

#[derive(Debug)]
pub(crate) struct BloomFilterCache {
    max_entries: usize,
    order: VecDeque<BloomCacheKey>,
    entries: HashMap<BloomCacheKey, Sbbf>,
}

impl BloomFilterCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    pub(crate) fn default() -> Self {
        Self::new(DEFAULT_BLOOM_CACHE_ENTRIES)
    }

    fn get(&self, key: &BloomCacheKey) -> Option<Sbbf> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: BloomCacheKey, value: Sbbf) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) =
            self.entries.entry(key.clone())
        {
            entry.insert(value);
            return;
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
        while self.entries.len() > self.max_entries {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
    }
}

pub(crate) struct BatchedAsyncReader<E>
where
    E: Executor + Clone + 'static,
{
    inner: AsyncReader<UnpinExec<E>>,
    coalesce_gap_bytes: u64,
}

impl<E> BatchedAsyncReader<E>
where
    E: Executor + Clone + 'static,
{
    pub(crate) async fn new(
        file: Box<dyn DynFile>,
        content_length: u64,
        executor: E,
    ) -> Result<Self, fusio::error::Error> {
        Ok(Self {
            inner: AsyncReader::new(file, content_length, UnpinExec(executor)).await?,
            coalesce_gap_bytes: DEFAULT_RANGE_COALESCE_GAP_BYTES,
        })
    }
}

impl<E> AsyncFileReader for BatchedAsyncReader<E>
where
    E: Executor + Clone + 'static,
{
    fn get_bytes(
        &mut self,
        range: Range<u64>,
    ) -> futures::future::BoxFuture<'_, Result<Bytes, ParquetError>> {
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> futures::future::BoxFuture<'_, Result<Vec<Bytes>, ParquetError>> {
        async move {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            let mut indexed: Vec<(usize, Range<u64>)> = ranges.into_iter().enumerate().collect();
            indexed.sort_by_key(|(_, range)| range.start);
            let total_ranges = indexed.len();

            struct Batch {
                start: u64,
                end: u64,
                items: Vec<(usize, Range<u64>)>,
            }

            let mut batches: Vec<Batch> = Vec::new();
            for (idx, range) in indexed {
                if let Some(last) = batches.last_mut()
                    && range.start <= last.end.saturating_add(self.coalesce_gap_bytes)
                {
                    last.end = last.end.max(range.end);
                    last.items.push((idx, range));
                    continue;
                }
                batches.push(Batch {
                    start: range.start,
                    end: range.end,
                    items: vec![(idx, range)],
                });
            }

            let mut results: Vec<Option<Bytes>> = vec![None; total_ranges];
            for batch in batches {
                let buffer = self.inner.get_bytes(batch.start..batch.end).await?;
                for (idx, range) in batch.items {
                    let offset = (range.start - batch.start) as usize;
                    let len = (range.end - range.start) as usize;
                    results[idx] = Some(buffer.slice(offset..offset + len));
                }
            }

            let mut output = Vec::with_capacity(results.len());
            for item in results {
                let Some(bytes) = item else {
                    return Err(ParquetError::General(
                        "missing range result for bloom filter batch".to_string(),
                    ));
                };
                output.push(bytes);
            }
            Ok(output)
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> futures::future::BoxFuture<'a, Result<Arc<ParquetMetaData>, ParquetError>> {
        self.inner.get_metadata(options)
    }
}

pub(crate) struct SstBloomFilterProvider<E>
where
    E: Executor + Clone + 'static,
{
    fs: Arc<dyn DynFs>,
    path: fusio::path::Path,
    metadata: Arc<ParquetMetaData>,
    executor: E,
    reader: Option<BatchedAsyncReader<E>>,
    cache: Arc<E::Mutex<BloomFilterCache>>,
}

impl<E> SstBloomFilterProvider<E>
where
    E: Executor + Clone + 'static,
{
    pub(crate) fn new(
        fs: Arc<dyn DynFs>,
        path: fusio::path::Path,
        metadata: Arc<ParquetMetaData>,
        executor: E,
        cache: Arc<E::Mutex<BloomFilterCache>>,
    ) -> Self {
        Self {
            fs,
            path,
            metadata,
            executor,
            reader: None,
            cache,
        }
    }

    async fn ensure_reader(&mut self) -> Result<&mut BatchedAsyncReader<E>, fusio::error::Error> {
        if self.reader.is_none() {
            let file: Box<dyn DynFile> = self.fs.open(&self.path).await?;
            let size = file.size().await?;
            let reader = BatchedAsyncReader::new(file, size, self.executor.clone()).await?;
            self.reader = Some(reader);
        }
        self.reader.as_mut().ok_or_else(|| {
            fusio::error::Error::Io(std::io::Error::other(
                "bloom filter reader unavailable after initialization",
            ))
        })
    }

    fn cache_key(&self, row_group_idx: usize, column_idx: usize) -> BloomCacheKey {
        BloomCacheKey {
            path: self.path.clone(),
            row_group: row_group_idx,
            column: column_idx,
        }
    }

    async fn lookup_cached(&self, key: &BloomCacheKey) -> Option<Sbbf> {
        let guard = self.cache.lock().await;
        guard.get(key)
    }

    async fn insert_cache(&self, key: BloomCacheKey, filter: Sbbf) {
        let mut guard = self.cache.lock().await;
        guard.insert(key, filter);
    }

    fn bloom_range(&self, row_group_idx: usize, column_idx: usize) -> Option<Range<u64>> {
        let row_group = self.metadata.row_groups().get(row_group_idx)?;
        let column = row_group.columns().get(column_idx)?;
        let offset: u64 = column.bloom_filter_offset()?.try_into().ok()?;
        let length: u64 = column.bloom_filter_length()?.try_into().ok()?;
        Some(offset..offset + length)
    }
}

impl<E> aisle::AsyncBloomFilterProvider for SstBloomFilterProvider<E>
where
    E: Executor + Clone + 'static,
{
    async fn bloom_filter(&mut self, row_group_idx: usize, column_idx: usize) -> Option<Sbbf> {
        let key = self.cache_key(row_group_idx, column_idx);
        if let Some(filter) = self.lookup_cached(&key).await {
            return Some(filter);
        }

        let range = self.bloom_range(row_group_idx, column_idx)?;
        let reader = self.ensure_reader().await.ok()?;
        let bytes = reader.get_bytes(range).await.ok()?;
        let filter = Sbbf::from_bytes(bytes.as_ref()).ok()?;
        self.insert_cache(key, filter.clone()).await;
        Some(filter)
    }

    async fn bloom_filters_batch<'a>(
        &'a mut self,
        requests: &'a [(usize, usize)],
    ) -> HashMap<(usize, usize), Sbbf> {
        let mut result = HashMap::new();
        let mut misses: Vec<(usize, usize, Range<u64>)> = Vec::new();

        for &(row_group_idx, column_idx) in requests {
            let key = self.cache_key(row_group_idx, column_idx);
            if let Some(filter) = self.lookup_cached(&key).await {
                result.insert((row_group_idx, column_idx), filter);
                continue;
            }
            if let Some(range) = self.bloom_range(row_group_idx, column_idx) {
                misses.push((row_group_idx, column_idx, range));
            }
        }

        if misses.is_empty() {
            return result;
        }

        let ranges: Vec<Range<u64>> = misses.iter().map(|(_, _, range)| range.clone()).collect();
        let Ok(reader) = self.ensure_reader().await else {
            return result;
        };
        let bytes = match reader.get_byte_ranges(ranges).await {
            Ok(bytes) => bytes,
            Err(_) => return result,
        };

        for ((row_group_idx, column_idx, _range), blob) in misses.into_iter().zip(bytes) {
            if let Ok(filter) = Sbbf::from_bytes(blob.as_ref()) {
                let key = self.cache_key(row_group_idx, column_idx);
                self.insert_cache(key, filter.clone()).await;
                result.insert((row_group_idx, column_idx), filter);
            }
        }

        result
    }
}

pub(crate) fn default_bloom_cache<E>() -> Arc<E::Mutex<BloomFilterCache>>
where
    E: Executor + Clone + 'static,
{
    Arc::new(E::mutex(BloomFilterCache::default()))
}

#[cfg(all(test, feature = "tokio"))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use fusio::executor::NoopExecutor;
    use fusio::fs::{FileMeta, Fs, OpenOptions};
    use fusio::impls::mem::fs::InMemoryFs;
    use futures::stream::Stream;

    use super::*;

    struct CountingFs {
        inner: InMemoryFs,
        opens: AtomicUsize,
    }

    impl Fs for CountingFs {
        type File = <InMemoryFs as Fs>::File;

        fn file_system(&self) -> fusio::fs::FileSystemTag {
            Fs::file_system(&self.inner)
        }

        async fn open_options(
            &self,
            path: &fusio::path::Path,
            options: OpenOptions,
        ) -> Result<Self::File, fusio::error::Error> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            Fs::open_options(&self.inner, path, options).await
        }

        async fn create_dir_all(path: &fusio::path::Path) -> Result<(), fusio::error::Error> {
            <InMemoryFs as Fs>::create_dir_all(path).await
        }

        async fn list(
            &self,
            path: &fusio::path::Path,
        ) -> Result<
            impl Stream<Item = Result<FileMeta, fusio::error::Error>> + fusio::MaybeSend,
            fusio::error::Error,
        > {
            Fs::list(&self.inner, path).await
        }

        async fn remove(&self, path: &fusio::path::Path) -> Result<(), fusio::error::Error> {
            Fs::remove(&self.inner, path).await
        }

        async fn copy(
            &self,
            from: &fusio::path::Path,
            to: &fusio::path::Path,
        ) -> Result<(), fusio::error::Error> {
            Fs::copy(&self.inner, from, to).await
        }

        async fn link(
            &self,
            from: &fusio::path::Path,
            to: &fusio::path::Path,
        ) -> Result<(), fusio::error::Error> {
            Fs::link(&self.inner, from, to).await
        }

        async fn exists(&self, path: &fusio::path::Path) -> Result<bool, fusio::error::Error> {
            Fs::exists(&self.inner, path).await
        }
    }

    #[tokio::test]
    async fn bloom_provider_is_lazy_on_cache_hit_and_when_absent() {
        use aisle::AsyncBloomFilterProvider;
        use arrow_array::{RecordBatch, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use fusio_parquet::writer::AsyncWriter;
        use parquet::arrow::AsyncArrowWriter;
        use parquet::file::metadata::ParquetMetaDataReader;
        use parquet::file::properties::WriterProperties;
        use parquet::schema::types::ColumnPath;

        let mem_fs = InMemoryFs::new();
        let path = fusio::path::Path::parse("lazy.parquet").expect("path");

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec!["alpha"]))],
        )
        .expect("batch");
        let props = WriterProperties::builder()
            .set_column_bloom_filter_enabled(ColumnPath::from(vec!["id".to_string()]), true)
            .build();
        let out_file = Fs::open_options(
            &mem_fs,
            &path,
            OpenOptions::default()
                .create(true)
                .write(true)
                .truncate(true),
        )
        .await
        .expect("open out parquet");
        let mut writer = AsyncArrowWriter::try_new(
            AsyncWriter::new(Box::new(out_file), NoopExecutor),
            schema,
            Some(props),
        )
        .expect("arrow writer");
        writer.write(&batch).await.expect("write");
        writer.close().await.expect("close");

        let dyn_mem: Arc<dyn DynFs> = Arc::new(mem_fs.clone());
        let meta_file = dyn_mem.open(&path).await.expect("open meta");
        let meta_size = meta_file.size().await.expect("size");
        let mut async_reader = AsyncReader::new(meta_file, meta_size, UnpinExec(NoopExecutor))
            .await
            .expect("reader");
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .load_and_finish(&mut async_reader, meta_size)
                .await
                .expect("metadata"),
        );

        let fs = Arc::new(CountingFs {
            inner: mem_fs,
            opens: AtomicUsize::new(0),
        });
        let dyn_fs: Arc<dyn DynFs> = fs.clone();
        let cache = default_bloom_cache::<NoopExecutor>();

        // Miss opens the SST once and populates `cache`.
        let mut p1 = SstBloomFilterProvider::new(
            Arc::clone(&dyn_fs),
            path.clone(),
            Arc::clone(&metadata),
            NoopExecutor,
            Arc::clone(&cache),
        );
        assert!(p1.bloom_filter(0, 0).await.is_some());
        assert_eq!(fs.opens.load(Ordering::SeqCst), 1);

        // New provider with cache hit must NOT open the SST file at all.
        let mut p2 =
            SstBloomFilterProvider::new(dyn_fs, path, metadata, NoopExecutor, Arc::clone(&cache));
        assert!(p2.bloom_filter(0, 0).await.is_some());
        assert_eq!(fs.opens.load(Ordering::SeqCst), 1);

        // Missing/out-of-bounds row group must return None cleanly without opening SST.
        assert!(p2.bloom_filter(99, 0).await.is_none());
        assert_eq!(fs.opens.load(Ordering::SeqCst), 1);
    }
}
