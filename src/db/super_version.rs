use std::sync::Arc;

use fusio::executor::Instant as ExecInstant;
use parking_lot::RwLock;

use crate::{
    db::{SnapshotPinGuard, SnapshotPinRegistry, WalFrameRange},
    inmem::{immutable::ImmutableSegment, mutable::DynMem},
    key::KeyOwned,
    manifest::{TableSnapshot, should_replace_snapshot},
    mvcc::{CommitClock, ReadView, Timestamp},
};

/// Immutable, reference-counted point-in-time view of `(mem, immutables, manifest)`.
///
/// Readers capture an `Arc<SuperVersion>` together with any manifest GC pin in one critical
/// section, ensuring concurrent seals, minor flushes, and compactions never cause missing rows
/// or shifted immutable segment indexes while scans execute.
#[derive(Debug)]
pub(crate) struct SuperVersion {
    version_number: u64,
    mem: Arc<DynMem>,
    immutables: Arc<[Arc<ImmutableSegment>]>,
    manifest: Arc<TableSnapshot>,
}

impl SuperVersion {
    pub(crate) fn new(
        version_number: u64,
        mem: Arc<DynMem>,
        immutables: Arc<[Arc<ImmutableSegment>]>,
        manifest: Arc<TableSnapshot>,
    ) -> Self {
        Self {
            version_number,
            mem,
            immutables,
            manifest,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn version_number(&self) -> u64 {
        self.version_number
    }

    #[inline]
    pub(crate) fn mem(&self) -> &Arc<DynMem> {
        &self.mem
    }

    #[inline]
    pub(crate) fn immutables(&self) -> &Arc<[Arc<ImmutableSegment>]> {
        &self.immutables
    }

    #[inline]
    pub(crate) fn manifest(&self) -> &Arc<TableSnapshot> {
        &self.manifest
    }
}

/// Pre-load in-memory snapshot captured before an async `Direct`-mode manifest fetch.
pub(crate) struct DirectLoadPreState {
    pub(crate) publish_seq: u64,
    version_number: u64,
    mem: Arc<DynMem>,
    immutables: Arc<[Arc<ImmutableSegment>]>,
    read_view: ReadView,
}

struct SuperVersionHubState {
    version_number: u64,
    manifest_publish_seq: u64,
    mem: Arc<DynMem>,
    immutables: Vec<Arc<ImmutableSegment>>,
    immutable_wal_ranges: Vec<Option<WalFrameRange>>,
    last_seal_at: Option<ExecInstant>,
    immutables_slice: Arc<[Arc<ImmutableSegment>]>,
    manifest: Option<Arc<TableSnapshot>>,
    manifest_cache_epoch: u64,
    current: Option<Arc<SuperVersion>>,
}

/// Coordinates atomic publication and capture of [`SuperVersion`] instances.
///
/// Lock ordering: always treat `SnapshotPinRegistry` as a pure leaf under `state`;
/// never hold `state` across `.await`.
pub(crate) struct SuperVersionHub {
    state: RwLock<SuperVersionHubState>,
}

impl SuperVersionHub {
    pub(crate) fn new(
        mem: Arc<DynMem>,
        initial_manifest: Option<Arc<TableSnapshot>>,
        manifest_cache_epoch: u64,
    ) -> Self {
        let immutables_slice: Arc<[Arc<ImmutableSegment>]> = Arc::from(Vec::new());
        let version_number = 1u64;
        let current = initial_manifest.as_ref().map(|manifest| {
            Arc::new(SuperVersion {
                version_number,
                mem: Arc::clone(&mem),
                immutables: Arc::clone(&immutables_slice),
                manifest: Arc::clone(manifest),
            })
        });
        Self {
            state: RwLock::new(SuperVersionHubState {
                version_number,
                manifest_publish_seq: 0,
                mem,
                immutables: Vec::new(),
                immutable_wal_ranges: Vec::new(),
                last_seal_at: None,
                immutables_slice,
                manifest: initial_manifest,
                manifest_cache_epoch,
                current,
            }),
        }
    }

    fn rebuild_current(state: &mut SuperVersionHubState) {
        state.version_number = state.version_number.saturating_add(1);
        state.current = state.manifest.as_ref().map(|manifest| {
            Arc::new(SuperVersion {
                version_number: state.version_number,
                mem: Arc::clone(&state.mem),
                immutables: Arc::clone(&state.immutables_slice),
                manifest: Arc::clone(manifest),
            })
        });
    }

    #[inline]
    pub(crate) fn active_mem(&self) -> Arc<DynMem> {
        Arc::clone(&self.state.read().mem)
    }

    /// Fast-path cached snapshot acquisition: clones `Arc<SuperVersion>`, registers the GC pin,
    /// and samples the commit watermark within a single shared lock critical section.
    pub(crate) fn try_capture_cached_with_pin(
        &self,
        expected_cache_epoch: u64,
        snapshot_pins: &Arc<SnapshotPinRegistry>,
        commit_clock: &CommitClock,
    ) -> Option<(Arc<SuperVersion>, Option<SnapshotPinGuard>, ReadView)> {
        let (sv, pin, visible_next) = {
            let guard = self.state.read();
            if guard.manifest_cache_epoch != expected_cache_epoch {
                return None;
            }
            let sv = guard.current.as_ref().map(Arc::clone)?;
            let pin = snapshot_pins.pin_for_manifest(sv.manifest());
            let visible_next = commit_clock.visible_next();
            (sv, pin, visible_next)
        };
        let read_view = commit_clock.resolve_read_view(visible_next, || {
            sv.mem().row_count() == 0 && sv.immutables().is_empty()
        });
        Some((sv, pin, read_view))
    }

    /// Synchronize a loaded or cached [`TableSnapshot`] into the hub and capture a pinned
    /// [`SuperVersion`] atomically.
    pub(crate) fn sync_cached_manifest_and_capture_with_pin(
        &self,
        candidate_manifest: Arc<TableSnapshot>,
        cache_epoch: u64,
        snapshot_pins: &Arc<SnapshotPinRegistry>,
        commit_clock: &CommitClock,
    ) -> (Arc<SuperVersion>, Option<SnapshotPinGuard>, ReadView) {
        let (sv, pin, visible_next) = {
            let mut guard = self.state.write();
            let replace = guard
                .manifest
                .as_ref()
                .is_none_or(|current| should_replace_snapshot(current, &candidate_manifest));
            if replace {
                guard.manifest = Some(Arc::clone(&candidate_manifest));
                Self::rebuild_current(&mut guard);
            } else if guard.current.is_none() {
                Self::rebuild_current(&mut guard);
            }
            guard.manifest_cache_epoch = guard.manifest_cache_epoch.max(cache_epoch);
            let sv = match guard.current.as_ref() {
                Some(current) => Arc::clone(current),
                None => {
                    let next_version = guard.version_number.saturating_add(1);
                    guard.version_number = next_version;
                    let sv = Arc::new(SuperVersion {
                        version_number: next_version,
                        mem: Arc::clone(&guard.mem),
                        immutables: Arc::clone(&guard.immutables_slice),
                        manifest: candidate_manifest,
                    });
                    guard.current = Some(Arc::clone(&sv));
                    sv
                }
            };
            let pin = snapshot_pins.pin_for_manifest(sv.manifest());
            let visible_next = commit_clock.visible_next();
            (sv, pin, visible_next)
        };
        let read_view = commit_clock.resolve_read_view(visible_next, || {
            sv.mem().row_count() == 0 && sv.immutables().is_empty()
        });
        (sv, pin, read_view)
    }

    pub(crate) fn pre_direct_load_state(&self, commit_clock: &CommitClock) -> DirectLoadPreState {
        let (publish_seq, version_number, mem, immutables, visible_next) = {
            let guard = self.state.read();
            let visible_next = commit_clock.visible_next();
            (
                guard.manifest_publish_seq,
                guard.version_number,
                Arc::clone(&guard.mem),
                Arc::clone(&guard.immutables_slice),
                visible_next,
            )
        };
        let read_view = commit_clock.resolve_read_view(visible_next, || {
            mem.row_count() == 0 && immutables.is_empty()
        });
        DirectLoadPreState {
            publish_seq,
            version_number,
            mem,
            immutables,
            read_view,
        }
    }

    pub(crate) fn try_capture_direct_with_pin(
        &self,
        expected_publish_seq: u64,
        loaded_manifest: Arc<TableSnapshot>,
        snapshot_pins: &Arc<SnapshotPinRegistry>,
        commit_clock: &CommitClock,
    ) -> Option<(Arc<SuperVersion>, Option<SnapshotPinGuard>, ReadView)> {
        let (sv, pin, visible_next) = {
            let guard = self.state.read();
            if guard.manifest_publish_seq != expected_publish_seq {
                return None;
            }
            let sv = Arc::new(SuperVersion {
                version_number: guard.version_number,
                mem: Arc::clone(&guard.mem),
                immutables: Arc::clone(&guard.immutables_slice),
                manifest: loaded_manifest,
            });
            let pin = snapshot_pins.pin_for_manifest(sv.manifest());
            let visible_next = commit_clock.visible_next();
            (sv, pin, visible_next)
        };
        let read_view = commit_clock.resolve_read_view(visible_next, || {
            sv.mem().row_count() == 0 && sv.immutables().is_empty()
        });
        Some((sv, pin, read_view))
    }

    pub(crate) fn capture_direct_fallback_with_pin(
        &self,
        pre: DirectLoadPreState,
        loaded_manifest: Arc<TableSnapshot>,
        snapshot_pins: &Arc<SnapshotPinRegistry>,
    ) -> (Arc<SuperVersion>, Option<SnapshotPinGuard>, ReadView) {
        let _guard = self.state.read();
        let sv = Arc::new(SuperVersion {
            version_number: pre.version_number,
            mem: pre.mem,
            immutables: pre.immutables,
            manifest: loaded_manifest,
        });
        let pin = snapshot_pins.pin_for_manifest(sv.manifest());
        (sv, pin, pre.read_view)
    }

    pub(crate) fn capture_historical_inmem(
        &self,
    ) -> (u64, Arc<DynMem>, Arc<[Arc<ImmutableSegment>]>) {
        let guard = self.state.read();
        (
            guard.version_number,
            Arc::clone(&guard.mem),
            Arc::clone(&guard.immutables_slice),
        )
    }

    pub(crate) fn install_sealed_mem(
        &self,
        expected_mem: &Arc<DynMem>,
        fresh_mem: Arc<DynMem>,
        sealed_segment: Option<Arc<ImmutableSegment>>,
        wal_range: Option<WalFrameRange>,
        seal_time: Option<ExecInstant>,
    ) -> bool {
        let mut guard = self.state.write();
        if !Arc::ptr_eq(&guard.mem, expected_mem) {
            return false;
        }
        guard.mem = fresh_mem;
        if let Some(seg) = sealed_segment {
            guard.immutables.push(seg);
            guard.immutable_wal_ranges.push(wal_range);
            guard.immutables_slice = Arc::from(guard.immutables.as_slice());
        }
        if let Some(t) = seal_time {
            guard.last_seal_at = Some(t);
        }
        Self::rebuild_current(&mut guard);
        true
    }

    pub(crate) fn complete_flush(
        &self,
        flush_count: usize,
        committed_manifest: Option<Arc<TableSnapshot>>,
        cache_epoch: u64,
        is_cached_policy: bool,
        seal_time: ExecInstant,
    ) {
        let mut guard = self.state.write();
        let actual_len = guard.immutables.len();
        if actual_len >= flush_count {
            guard.immutables.drain(0..flush_count);
        } else {
            guard.immutables.clear();
        }
        let wal_ranges_len = guard.immutable_wal_ranges.len();
        if wal_ranges_len >= flush_count {
            guard.immutable_wal_ranges.drain(0..flush_count);
        } else {
            guard.immutable_wal_ranges.clear();
        }
        guard.immutables_slice = Arc::from(guard.immutables.as_slice());
        guard.last_seal_at = Some(seal_time);
        guard.manifest_publish_seq = guard.manifest_publish_seq.saturating_add(1);
        if is_cached_policy {
            match committed_manifest {
                Some(candidate) => {
                    let replace = guard
                        .manifest
                        .as_ref()
                        .is_none_or(|cur| should_replace_snapshot(cur, &candidate));
                    if replace {
                        guard.manifest = Some(candidate);
                    }
                }
                None => {
                    if cache_epoch >= guard.manifest_cache_epoch {
                        guard.manifest = None;
                    }
                }
            }
            guard.manifest_cache_epoch = guard.manifest_cache_epoch.max(cache_epoch);
        }
        Self::rebuild_current(&mut guard);
    }

    pub(crate) fn publish_manifest_update(
        &self,
        committed_manifest: Option<Arc<TableSnapshot>>,
        cache_epoch: u64,
        is_cached_policy: bool,
    ) {
        let mut guard = self.state.write();
        guard.manifest_publish_seq = guard.manifest_publish_seq.saturating_add(1);
        if is_cached_policy {
            match committed_manifest {
                Some(candidate) => {
                    let replace = guard
                        .manifest
                        .as_ref()
                        .is_none_or(|cur| should_replace_snapshot(cur, &candidate));
                    if replace {
                        guard.manifest = Some(candidate);
                    }
                }
                None => {
                    if cache_epoch >= guard.manifest_cache_epoch {
                        guard.manifest = None;
                    }
                }
            }
            guard.manifest_cache_epoch = guard.manifest_cache_epoch.max(cache_epoch);
        }
        Self::rebuild_current(&mut guard);
    }

    pub(crate) fn immutables_for_flush(&self) -> Option<(Vec<Arc<ImmutableSegment>>, usize)> {
        let guard = self.state.read();
        if guard.immutables.is_empty() {
            return None;
        }
        Some((guard.immutables.clone(), guard.immutables.len()))
    }

    pub(crate) fn clone_immutables_vec(&self) -> Vec<Arc<ImmutableSegment>> {
        self.state.read().immutables.clone()
    }

    pub(crate) fn replace_immutables_and_manifest_after_evolve(
        &self,
        adapted: Vec<Arc<ImmutableSegment>>,
        updated_manifest: Option<Arc<TableSnapshot>>,
        cache_epoch: u64,
        is_cached_policy: bool,
    ) {
        let mut guard = self.state.write();
        guard.immutables = adapted;
        guard.immutables_slice = Arc::from(guard.immutables.as_slice());
        if is_cached_policy {
            match updated_manifest {
                Some(candidate) => {
                    let replace = guard
                        .manifest
                        .as_ref()
                        .is_none_or(|cur| should_replace_snapshot(cur, &candidate));
                    if replace {
                        guard.manifest = Some(candidate);
                    }
                }
                None => {
                    if cache_epoch >= guard.manifest_cache_epoch {
                        guard.manifest = None;
                    }
                }
            }
            guard.manifest_cache_epoch = guard.manifest_cache_epoch.max(cache_epoch);
        }
        Self::rebuild_current(&mut guard);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn add_immutable(&self, seg: ImmutableSegment, wal_range: Option<WalFrameRange>) {
        let mut guard = self.state.write();
        guard.immutables.push(Arc::new(seg));
        guard.immutable_wal_ranges.push(wal_range);
        guard.immutables_slice = Arc::from(guard.immutables.as_slice());
        Self::rebuild_current(&mut guard);
    }

    pub(crate) fn num_immutables(&self) -> usize {
        self.state.read().immutables.len()
    }

    pub(crate) fn last_seal_at(&self) -> Option<ExecInstant> {
        self.state.read().last_seal_at
    }

    pub(crate) fn min_immutable_wal_first(&self) -> Option<u64> {
        self.state
            .read()
            .immutable_wal_ranges
            .iter()
            .filter_map(|range| range.as_ref().map(|r| r.first))
            .min()
    }

    pub(crate) fn inmem_has_conflict(&self, key: &KeyOwned, snapshot_ts: Timestamp) -> bool {
        let (mem, immutables) = {
            let guard = self.state.read();
            (Arc::clone(&guard.mem), Arc::clone(&guard.immutables_slice))
        };
        mem.has_conflict(key, snapshot_ts)
            || immutables
                .iter()
                .any(|segment| segment.has_conflict(key, snapshot_ts))
    }

    #[cfg(all(test, feature = "tokio"))]
    pub(crate) fn swap_active_mem_for_test(&self, fresh_mem: Arc<DynMem>) {
        let mut guard = self.state.write();
        guard.mem = fresh_mem;
        Self::rebuild_current(&mut guard);
    }

    #[cfg(test)]
    pub(crate) fn first_immutable_wal_range(&self) -> Option<WalFrameRange> {
        self.state
            .read()
            .immutable_wal_ranges
            .first()
            .copied()
            .flatten()
    }

    #[cfg(test)]
    pub(crate) fn clear_immutables_for_test(&self) {
        let mut guard = self.state.write();
        guard.immutables.clear();
        guard.immutable_wal_ranges.clear();
        guard.immutables_slice = Arc::from(Vec::new());
        Self::rebuild_current(&mut guard);
    }
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assertions() {
        assert_send_sync::<SuperVersion>();
        assert_send_sync::<SuperVersionHub>();
    }
    let _ = assertions;
};
