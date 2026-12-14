//! MVCC timestamps, read visibility, and commit clock helpers.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Canonical column name storing MVCC commit timestamps alongside Arrow payloads.
pub(crate) const MVCC_COMMIT_COL: &str = "_commit_ts";

/// Logical commit timestamp assigned to mutations and read views.
///
/// Timestamps are monotonically increasing `u64` values that identify
/// each committed version of the database. They can be used for:
/// - Point-in-time queries via [`DB::snapshot_at`](crate::db::DB::snapshot_at)
/// - Listing historical versions via [`DB::list_versions`](crate::db::DB::list_versions)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(u64);

impl Timestamp {
    /// Least possible timestamp (used for uninitialised clocks).
    pub const MIN: Self = Self(0);
    /// Greatest possible timestamp (used for open-ended visibility).
    pub const MAX: Self = Self(u64::MAX);

    /// Construct a timestamp from a raw `u64`.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw `u64` value backing this timestamp.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the next timestamp after `self`, saturating on overflow.
    #[inline]
    pub(crate) const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Add `delta` while saturating on overflow.
    #[inline]
    pub(crate) const fn saturating_add(self, delta: u64) -> Self {
        Self(self.0.saturating_add(delta))
    }
}

impl From<u64> for Timestamp {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl From<Timestamp> for u64 {
    fn from(ts: Timestamp) -> Self {
        ts.0
    }
}

impl fmt::Debug for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Timestamp").field(&self.0).finish()
    }
}

/// Tracks the next commit timestamp to allocate.
use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicU64, Ordering},
};

use parking_lot::Mutex;

/// Monotonic allocator and visibility watermark for MVCC commit timestamps.
#[derive(Debug)]
pub struct CommitClock {
    next: AtomicU64,
    visible_next: AtomicU64,
    in_flight: Mutex<BTreeSet<u64>>,
}

impl CommitClock {
    /// Create a new clock that will hand out timestamps starting from `start`.
    #[inline]
    pub(crate) fn new(start: Timestamp) -> Self {
        Self {
            next: AtomicU64::new(start.get()),
            visible_next: AtomicU64::new(start.get()),
            in_flight: Mutex::new(BTreeSet::new()),
        }
    }

    /// Allocate the next commit timestamp and register it as in-flight until published or dropped.
    pub(crate) fn begin_commit(&self) -> CommitLease<'_> {
        let mut guard = self.in_flight.lock();
        let current = self.next.fetch_add(1, Ordering::AcqRel);
        guard.insert(current);
        drop(guard);
        CommitLease {
            clock: self,
            ts: Timestamp::new(current),
            finished: false,
        }
    }

    fn finish_commit(&self, ts: Timestamp) {
        let mut guard = self.in_flight.lock();
        guard.remove(&ts.get());
        let new_visible_next = guard
            .first()
            .copied()
            .unwrap_or_else(|| self.next.load(Ordering::Acquire));
        self.visible_next.store(new_visible_next, Ordering::Release);
    }

    /// Allocate and return the next commit timestamp immediately without waiting for publish.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn alloc(&self) -> Timestamp {
        let guard = self.in_flight.lock();
        let current = self.next.fetch_add(1, Ordering::AcqRel);
        if guard.is_empty() {
            self.visible_next
                .store(current.saturating_add(1), Ordering::Release);
        }
        Timestamp::new(current)
    }

    /// Return the timestamp that will be handed out next.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn peek(&self) -> Timestamp {
        Timestamp::new(self.next.load(Ordering::Acquire))
    }

    /// Return the exclusive upper bound (`last_contiguous_published + 1`) safe to expose to readers.
    #[inline]
    pub(crate) fn visible_next(&self) -> u64 {
        self.visible_next.load(Ordering::Acquire)
    }

    /// Convert a sampled `visible_next` watermark into a consistent [`ReadView`].
    #[inline]
    pub(crate) fn resolve_read_view(
        &self,
        visible_next: u64,
        is_inmem_empty: impl FnOnce() -> bool,
    ) -> ReadView {
        if visible_next > 0 {
            return ReadView::new(Timestamp::new(visible_next - 1));
        }
        if is_inmem_empty() || self.next.load(Ordering::Acquire) > 0 {
            ReadView::skip_inmem_at_min()
        } else {
            ReadView::new(Timestamp::MIN)
        }
    }

    /// Advance the clock so that it will hand out at least `candidate`.
    ///
    /// Useful after recovery where the highest observed commit is already known.
    #[inline]
    pub(crate) fn advance_to_at_least(&self, candidate: Timestamp) {
        let guard = self.in_flight.lock();
        // Use a loop with compare_exchange to avoid losing larger candidates.
        let mut current = self.next.load(Ordering::Acquire);
        while candidate.get() > current {
            match self.next.compare_exchange(
                current,
                candidate.get(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    current = candidate.get();
                    break;
                }
                Err(actual) => current = actual,
            }
        }
        if guard.is_empty() {
            self.visible_next.store(current, Ordering::Release);
        }
    }
}

/// Scoped reservation for an in-flight commit timestamp that advances the read watermark on publish.
#[must_use]
pub(crate) struct CommitLease<'a> {
    clock: &'a CommitClock,
    ts: Timestamp,
    finished: bool,
}

impl CommitLease<'_> {
    #[inline]
    pub(crate) fn timestamp(&self) -> Timestamp {
        self.ts
    }

    #[inline]
    pub(crate) fn publish(mut self) {
        self.finished = true;
        self.clock.finish_commit(self.ts);
    }
}

impl Drop for CommitLease<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.finished {
            self.clock.finish_commit(self.ts);
        }
    }
}

impl Default for CommitClock {
    fn default() -> Self {
        Self::new(Timestamp::MIN)
    }
}

/// Immutable view acquired by readers to evaluate MVCC visibility.
#[derive(Debug, Clone, Copy)]
pub struct ReadView {
    read_ts: Timestamp,
    skip_inmem: bool,
}

impl ReadView {
    /// Build a read view pinned at `read_ts`.
    #[inline]
    pub(crate) const fn new(read_ts: Timestamp) -> Self {
        Self {
            read_ts,
            skip_inmem: false,
        }
    }

    /// Build a read view at `Timestamp::MIN` that skips in-memory segments when nothing is published yet.
    #[inline]
    pub(crate) const fn skip_inmem_at_min() -> Self {
        Self {
            read_ts: Timestamp::MIN,
            skip_inmem: true,
        }
    }

    /// Commit timestamp visible to the view (inclusive).
    #[inline]
    pub(crate) const fn read_ts(&self) -> Timestamp {
        self.read_ts
    }

    /// Whether in-memory layers must be skipped because no commit has published yet.
    #[inline]
    pub(crate) const fn skip_inmem(&self) -> bool {
        self.skip_inmem
    }
}
