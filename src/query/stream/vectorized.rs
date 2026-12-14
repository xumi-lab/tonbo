//! Native Arrow vectorized scan execution & multi-prefix first-visible-row gather.
//!
//! Eliminates row-by-row `DynRow` / `DynCell` unboxing on `ScanBuilder::collect` and
//! `Snapshot::gather_first_per_prefix` while preserving 100% of Tonbo's MVCC visibility,
//! tombstone precedence, schema evolution (including `tonbo.field_id` matching and null
//! backfilling), and SQL three-valued predicate semantics.

use std::{
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, HashMap, HashSet},
    ops::Bound,
    sync::Arc,
};

use aisle::{CmpOp, Expr};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    RecordBatchOptions, StringArray, StringViewArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use arrow_select::{filter::filter_record_batch, interleave::interleave};
use datafusion_common::ScalarValue;
use fusio::executor::{Executor, Timer};

use super::{
    SourcePriority,
    package::{TriState, compare_i128_f64, is_float_scalar, scalar_to_f64, scalar_to_i128},
};
use crate::{
    db::{DBError, DbInner, scan::find_bloom_filter_column},
    extractor::KeyExtractError,
    inmem::immutable::ImmutableSegment,
    key::KeyOwned,
    mode::{adapt_record_batch_to_schema, find_matching_field_index, schema_projection_indices},
    mvcc::Timestamp,
    query::scan::{ScanPlan, ScanSelection, projection_with_predicate},
    transaction::Snapshot as TxSnapshot,
};

const VECTORIZED_GATHER_CHUNK_ROWS: usize = 8192;

pub(crate) struct SstVectorizedRun {
    pub(crate) data_batches: Vec<(RecordBatch, UInt64Array)>,
    pub(crate) delete_batches: Vec<(RecordBatch, UInt64Array)>,
}

#[derive(Clone, Copy)]
enum ByteKeyColumn<'a> {
    Binary(&'a BinaryArray),
    Utf8(&'a StringArray),
}

impl<'a> ByteKeyColumn<'a> {
    #[inline]
    fn from_array(arr: &'a dyn Array) -> Option<Self> {
        if let Some(bin) = arr.as_any().downcast_ref::<BinaryArray>() {
            Some(Self::Binary(bin))
        } else {
            arr.as_any().downcast_ref::<StringArray>().map(Self::Utf8)
        }
    }

    #[inline]
    fn value_bytes(&self, row: usize) -> &'a [u8] {
        match self {
            Self::Binary(arr) => arr.value(row),
            Self::Utf8(arr) => arr.value(row).as_bytes(),
        }
    }
}

#[inline]
fn key_owned_bytes(key: &KeyOwned) -> Option<&[u8]> {
    key.as_bytes().or_else(|| key.as_utf8().map(str::as_bytes))
}

struct ByteKeyBounds {
    lower: Bound<Vec<u8>>,
    upper: Bound<Vec<u8>>,
}

impl ByteKeyBounds {
    fn unbounded() -> Self {
        Self {
            lower: Bound::Unbounded,
            upper: Bound::Unbounded,
        }
    }

    fn from_selection(selection: &ScanSelection) -> Option<Self> {
        match selection {
            ScanSelection::AllRows | ScanSelection::Sst(_) => Some(Self::unbounded()),
            ScanSelection::KeyRange(kr) => {
                let lower = match &kr.start {
                    Bound::Included(k) => Bound::Included(key_owned_bytes(k)?.to_vec()),
                    Bound::Excluded(k) => Bound::Excluded(key_owned_bytes(k)?.to_vec()),
                    Bound::Unbounded => Bound::Unbounded,
                };
                let upper = match &kr.end {
                    Bound::Included(k) => Bound::Included(key_owned_bytes(k)?.to_vec()),
                    Bound::Excluded(k) => Bound::Excluded(key_owned_bytes(k)?.to_vec()),
                    Bound::Unbounded => Bound::Unbounded,
                };
                Some(Self { lower, upper })
            }
        }
    }

    #[inline]
    fn is_unbounded(&self) -> bool {
        matches!(self.lower, Bound::Unbounded) && matches!(self.upper, Bound::Unbounded)
    }

    #[inline]
    fn contains(&self, key: &[u8]) -> bool {
        let lo_ok = match &self.lower {
            Bound::Included(lo) => key >= lo.as_slice(),
            Bound::Excluded(lo) => key > lo.as_slice(),
            Bound::Unbounded => true,
        };
        if !lo_ok {
            return false;
        }
        match &self.upper {
            Bound::Included(hi) => key <= hi.as_slice(),
            Bound::Excluded(hi) => key < hi.as_slice(),
            Bound::Unbounded => true,
        }
    }

    fn narrow_sorted_range(&self, col: &ByteKeyColumn<'_>, len: usize) -> (usize, usize) {
        let start = match &self.lower {
            Bound::Included(lo) => find_first_ge(col, 0, len, lo),
            Bound::Excluded(lo) => find_first_gt(col, 0, len, lo),
            Bound::Unbounded => 0,
        };
        let end = match &self.upper {
            Bound::Included(hi) => find_first_gt(col, start, len, hi),
            Bound::Excluded(hi) => find_first_ge(col, start, len, hi),
            Bound::Unbounded => len,
        };
        (start, end)
    }
}

#[inline]
fn find_first_ge(col: &ByteKeyColumn<'_>, mut lo: usize, mut hi: usize, target: &[u8]) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if col.value_bytes(mid) < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn find_first_gt(col: &ByteKeyColumn<'_>, mut lo: usize, mut hi: usize, target: &[u8]) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if col.value_bytes(mid) <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn build_exec_scan_schema(scan_schema: &SchemaRef, key_field: &Arc<Field>) -> (SchemaRef, usize) {
    if let Some(idx) = find_matching_field_index(scan_schema.as_ref(), key_field.as_ref()) {
        (Arc::clone(scan_schema), idx)
    } else {
        let mut fields: Vec<Arc<Field>> = scan_schema.fields().iter().cloned().collect();
        let idx = fields.len();
        fields.push(Arc::clone(key_field));
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            scan_schema.metadata().clone(),
        ));
        (schema, idx)
    }
}

fn project_batch_by_indices(
    batch: &RecordBatch,
    proj_indices: Option<&[usize]>,
    target_schema: &SchemaRef,
) -> Result<RecordBatch, ArrowError> {
    let Some(indices) = proj_indices else {
        if batch.schema().as_ref() == target_schema.as_ref() {
            return Ok(batch.clone());
        }
        let cols: Vec<ArrayRef> = batch.columns().to_vec();
        return build_batch_relaxing_nullability(target_schema, cols, batch.num_rows());
    };

    let mut cols = Vec::with_capacity(indices.len());
    for &idx in indices {
        cols.push(Arc::clone(batch.column(idx)));
    }
    build_batch_relaxing_nullability(target_schema, cols, batch.num_rows())
}

fn build_batch_relaxing_nullability(
    target_schema: &SchemaRef,
    columns: Vec<ArrayRef>,
    num_rows: usize,
) -> Result<RecordBatch, ArrowError> {
    let mut adjusted_fields: Option<Vec<Arc<Field>>> = None;
    for (idx, col) in columns.iter().enumerate() {
        let target_field = target_schema.field(idx);
        if col.null_count() > 0 && !target_field.is_nullable() {
            let fields = adjusted_fields
                .get_or_insert_with(|| target_schema.fields().iter().cloned().collect());
            fields[idx] = Arc::new(target_field.clone().with_nullable(true));
        }
    }
    let output_schema = if let Some(fields) = adjusted_fields {
        Arc::new(Schema::new_with_metadata(
            fields,
            target_schema.metadata().clone(),
        ))
    } else {
        Arc::clone(target_schema)
    };
    let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
    RecordBatch::try_new_with_options(output_schema, columns, &options)
}

fn interleave_batches_to_schema(
    target_schema: &SchemaRef,
    batches: &[RecordBatch],
    indices: &[(usize, usize)],
) -> Result<RecordBatch, ArrowError> {
    if indices.is_empty() || batches.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(target_schema)));
    }
    if target_schema.fields().is_empty() {
        let options = RecordBatchOptions::new().with_row_count(Some(indices.len()));
        return RecordBatch::try_new_with_options(Arc::clone(target_schema), Vec::new(), &options);
    }

    // Zero-copy slice fast path when all rows come contiguously from a single batch.
    let first_batch_idx = indices[0].0;
    let first_row_idx = indices[0].1;
    let is_contiguous_single_batch = indices
        .iter()
        .enumerate()
        .all(|(offset, &(b, r))| b == first_batch_idx && r == first_row_idx + offset);
    if is_contiguous_single_batch {
        let sliced = batches[first_batch_idx].slice(first_row_idx, indices.len());
        if sliced.schema().as_ref() == target_schema.as_ref() {
            return Ok(sliced);
        }
        return build_batch_relaxing_nullability(
            target_schema,
            sliced.columns().to_vec(),
            sliced.num_rows(),
        );
    }

    let num_cols = target_schema.fields().len();
    let mut columns = Vec::with_capacity(num_cols);
    for col_idx in 0..num_cols {
        let col_refs: Vec<&dyn Array> = batches
            .iter()
            .map(|batch| batch.column(col_idx).as_ref())
            .collect();
        columns.push(interleave(&col_refs, indices)?);
    }
    build_batch_relaxing_nullability(target_schema, columns, indices.len())
}

// ─── Typed Vectorized 3-Valued SQL Predicate Evaluator ──────────────────────

struct TriMask {
    len: usize,
    true_bits: Vec<bool>,
    unknown_bits: Vec<bool>,
}

impl TriMask {
    fn all_true(len: usize) -> Self {
        Self {
            len,
            true_bits: vec![true; len],
            unknown_bits: vec![false; len],
        }
    }

    fn all_false(len: usize) -> Self {
        Self {
            len,
            true_bits: vec![false; len],
            unknown_bits: vec![false; len],
        }
    }

    fn all_unknown(len: usize) -> Self {
        Self {
            len,
            true_bits: vec![false; len],
            unknown_bits: vec![true; len],
        }
    }

    fn not(mut self) -> Self {
        for (t, &u) in self.true_bits.iter_mut().zip(self.unknown_bits.iter()) {
            *t = !*t && !u;
        }
        self
    }

    fn and(&self, other: &Self) -> Self {
        let mut true_bits = vec![false; self.len];
        let mut unknown_bits = vec![false; self.len];
        for i in 0..self.len {
            let t1 = self.true_bits[i];
            let u1 = self.unknown_bits[i];
            let t2 = other.true_bits[i];
            let u2 = other.unknown_bits[i];
            let nt = t1 && t2;
            true_bits[i] = nt;
            unknown_bits[i] = !nt && (t1 || u1) && (t2 || u2);
        }
        Self {
            len: self.len,
            true_bits,
            unknown_bits,
        }
    }

    fn or(&self, other: &Self) -> Self {
        let mut true_bits = vec![false; self.len];
        let mut unknown_bits = vec![false; self.len];
        for i in 0..self.len {
            let t1 = self.true_bits[i];
            let u1 = self.unknown_bits[i];
            let t2 = other.true_bits[i];
            let u2 = other.unknown_bits[i];
            let nt = t1 || t2;
            true_bits[i] = nt;
            unknown_bits[i] = !nt && (u1 || u2);
        }
        Self {
            len: self.len,
            true_bits,
            unknown_bits,
        }
    }
}

#[inline]
fn ordering_matches(ord: Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::NotEq => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::LtEq => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::GtEq => ord != Ordering::Less,
    }
}

fn is_supported_eval_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Null
            | DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

fn scalar_has_nan_or_exotic_str_bin(val: &ScalarValue) -> bool {
    match val {
        ScalarValue::Float32(Some(f)) => f.is_nan(),
        ScalarValue::Float64(Some(f)) => f.is_nan(),
        ScalarValue::Float16(_) => true,
        ScalarValue::LargeUtf8(Some(_))
        | ScalarValue::Utf8View(Some(_))
        | ScalarValue::LargeBinary(Some(_))
        | ScalarValue::BinaryView(Some(_)) => true,
        _ => false,
    }
}

fn build_column_index_map(schema: &SchemaRef) -> HashMap<String, usize> {
    schema
        .fields()
        .iter()
        .enumerate()
        .map(|(idx, field)| (field.name().clone(), idx))
        .collect()
}

fn check_predicate_supported(
    expr: &Expr,
    schema: &SchemaRef,
    col_map: &HashMap<String, usize>,
) -> bool {
    match expr {
        Expr::True | Expr::False => true,
        Expr::Cmp { column, value, .. } => {
            let Some(&idx) = col_map.get(column) else {
                return false;
            };
            is_supported_eval_type(schema.field(idx).data_type())
                && !scalar_has_nan_or_exotic_str_bin(value)
        }
        Expr::Between {
            column, low, high, ..
        } => {
            let Some(&idx) = col_map.get(column) else {
                return false;
            };
            is_supported_eval_type(schema.field(idx).data_type())
                && !scalar_has_nan_or_exotic_str_bin(low)
                && !scalar_has_nan_or_exotic_str_bin(high)
        }
        Expr::InList { column, values } => {
            let Some(&idx) = col_map.get(column) else {
                return false;
            };
            is_supported_eval_type(schema.field(idx).data_type())
                && values.iter().all(|v| !scalar_has_nan_or_exotic_str_bin(v))
        }
        Expr::StartsWith { column, .. } => {
            let Some(&idx) = col_map.get(column) else {
                return false;
            };
            matches!(
                schema.field(idx).data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
        }
        Expr::IsNull { column, .. } => col_map.contains_key(column),
        Expr::Not(child) => check_predicate_supported(child, schema, col_map),
        Expr::And(children) | Expr::Or(children) => children
            .iter()
            .all(|c| check_predicate_supported(c, schema, col_map)),
        _ => false,
    }
}

fn eval_expr_mask(
    expr: &Expr,
    batch: &RecordBatch,
    col_map: &HashMap<String, usize>,
) -> Option<TriMask> {
    let len = batch.num_rows();
    match expr {
        Expr::True => Some(TriMask::all_true(len)),
        Expr::False => Some(TriMask::all_false(len)),
        Expr::Cmp { column, op, value } => {
            let &idx = col_map.get(column)?;
            eval_cmp_array(batch.column(idx).as_ref(), len, *op, value)
        }
        Expr::Between {
            column,
            low,
            high,
            inclusive,
        } => {
            let &idx = col_map.get(column)?;
            let col = batch.column(idx).as_ref();
            let op_low = if *inclusive { CmpOp::GtEq } else { CmpOp::Gt };
            let op_high = if *inclusive { CmpOp::LtEq } else { CmpOp::Lt };
            let lower = eval_cmp_array(col, len, op_low, low)?;
            let upper = eval_cmp_array(col, len, op_high, high)?;
            Some(lower.and(&upper))
        }
        Expr::InList { column, values } => {
            let &idx = col_map.get(column)?;
            eval_in_list_array(batch.column(idx).as_ref(), len, values)
        }
        Expr::StartsWith { column, prefix } => {
            let &idx = col_map.get(column)?;
            eval_starts_with_array(batch.column(idx).as_ref(), len, prefix)
        }
        Expr::IsNull { column, negated } => {
            let &idx = col_map.get(column)?;
            let col = batch.column(idx).as_ref();
            let mut true_bits = vec![false; len];
            for (i, out) in true_bits.iter_mut().enumerate() {
                let is_null = col.is_null(i);
                *out = if *negated { !is_null } else { is_null };
            }
            Some(TriMask {
                len,
                true_bits,
                unknown_bits: vec![false; len],
            })
        }
        Expr::Not(child) => Some(eval_expr_mask(child, batch, col_map)?.not()),
        Expr::And(children) => {
            let mut acc = TriMask::all_true(len);
            for child in children {
                let mask = eval_expr_mask(child, batch, col_map)?;
                acc = acc.and(&mask);
            }
            Some(acc)
        }
        Expr::Or(children) => {
            let mut acc = TriMask::all_false(len);
            for child in children {
                let mask = eval_expr_mask(child, batch, col_map)?;
                acc = acc.or(&mask);
            }
            Some(acc)
        }
        _ => None,
    }
}

macro_rules! eval_int_cmp {
    ($arr:expr, $len:expr, $op:expr, $rhs:expr) => {{
        if let Some(rhs_i) = scalar_to_i128($rhs) {
            let mut true_bits = vec![false; $len];
            let mut unknown_bits = vec![false; $len];
            for i in 0..$len {
                if $arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    let ord = i128::from($arr.value(i)).cmp(&rhs_i);
                    true_bits[i] = ordering_matches(ord, $op);
                }
            }
            Some(TriMask {
                len: $len,
                true_bits,
                unknown_bits,
            })
        } else if is_float_scalar($rhs) {
            let Some(rhs_f) = scalar_to_f64($rhs) else {
                return Some(TriMask::all_unknown($len));
            };
            let mut true_bits = vec![false; $len];
            let mut unknown_bits = vec![false; $len];
            for i in 0..$len {
                if $arr.is_null(i) {
                    unknown_bits[i] = true;
                } else if let Some(ord) = compare_i128_f64(i128::from($arr.value(i)), rhs_f) {
                    true_bits[i] = ordering_matches(ord, $op);
                } else {
                    unknown_bits[i] = true;
                }
            }
            Some(TriMask {
                len: $len,
                true_bits,
                unknown_bits,
            })
        } else {
            Some(TriMask::all_unknown($len))
        }
    }};
}

macro_rules! eval_float_cmp {
    ($arr:expr, $len:expr, $op:expr, $rhs:expr) => {{
        if is_float_scalar($rhs) {
            let Some(rhs_f) = scalar_to_f64($rhs) else {
                return Some(TriMask::all_unknown($len));
            };
            let mut true_bits = vec![false; $len];
            let mut unknown_bits = vec![false; $len];
            for i in 0..$len {
                if $arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    let v = f64::from($arr.value(i));
                    if v.is_nan() {
                        return None;
                    }
                    if let Some(ord) = v.partial_cmp(&rhs_f) {
                        true_bits[i] = ordering_matches(ord, $op);
                    } else {
                        unknown_bits[i] = true;
                    }
                }
            }
            Some(TriMask {
                len: $len,
                true_bits,
                unknown_bits,
            })
        } else if let Some(rhs_i) = scalar_to_i128($rhs) {
            let mut true_bits = vec![false; $len];
            let mut unknown_bits = vec![false; $len];
            for i in 0..$len {
                if $arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    let v = f64::from($arr.value(i));
                    if v.is_nan() {
                        return None;
                    }
                    if let Some(ord) = compare_i128_f64(rhs_i, v).map(Ordering::reverse) {
                        true_bits[i] = ordering_matches(ord, $op);
                    } else {
                        unknown_bits[i] = true;
                    }
                }
            }
            Some(TriMask {
                len: $len,
                true_bits,
                unknown_bits,
            })
        } else {
            Some(TriMask::all_unknown($len))
        }
    }};
}

macro_rules! eval_str_cmp {
    ($arr:expr, $len:expr, $op:expr, $rhs:expr) => {{
        let ScalarValue::Utf8(Some(rhs_s)) = $rhs else {
            return Some(TriMask::all_unknown($len));
        };
        let mut true_bits = vec![false; $len];
        let mut unknown_bits = vec![false; $len];
        for i in 0..$len {
            if $arr.is_null(i) {
                unknown_bits[i] = true;
            } else {
                let ord = $arr.value(i).cmp(rhs_s.as_str());
                true_bits[i] = ordering_matches(ord, $op);
            }
        }
        Some(TriMask {
            len: $len,
            true_bits,
            unknown_bits,
        })
    }};
}

macro_rules! eval_bin_cmp {
    ($arr:expr, $len:expr, $op:expr, $rhs:expr) => {{
        let ScalarValue::Binary(Some(rhs_b)) = $rhs else {
            return Some(TriMask::all_unknown($len));
        };
        let mut true_bits = vec![false; $len];
        let mut unknown_bits = vec![false; $len];
        for i in 0..$len {
            if $arr.is_null(i) {
                unknown_bits[i] = true;
            } else {
                let ord = $arr.value(i).cmp(rhs_b.as_slice());
                true_bits[i] = ordering_matches(ord, $op);
            }
        }
        Some(TriMask {
            len: $len,
            true_bits,
            unknown_bits,
        })
    }};
}

fn eval_cmp_array(col: &dyn Array, len: usize, op: CmpOp, value: &ScalarValue) -> Option<TriMask> {
    if value.is_null() {
        return Some(TriMask::all_unknown(len));
    }
    match col.data_type() {
        DataType::Null => Some(TriMask::all_unknown(len)),
        DataType::Boolean => {
            let arr = col.as_any().downcast_ref::<BooleanArray>()?;
            let ScalarValue::Boolean(Some(rhs_b)) = value else {
                return Some(TriMask::all_unknown(len));
            };
            let mut true_bits = vec![false; len];
            let mut unknown_bits = vec![false; len];
            for i in 0..len {
                if arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    true_bits[i] = ordering_matches(arr.value(i).cmp(rhs_b), op);
                }
            }
            Some(TriMask {
                len,
                true_bits,
                unknown_bits,
            })
        }
        DataType::Int8 => eval_int_cmp!(col.as_any().downcast_ref::<Int8Array>()?, len, op, value),
        DataType::Int16 => {
            eval_int_cmp!(col.as_any().downcast_ref::<Int16Array>()?, len, op, value)
        }
        DataType::Int32 => {
            eval_int_cmp!(col.as_any().downcast_ref::<Int32Array>()?, len, op, value)
        }
        DataType::Int64 => {
            eval_int_cmp!(col.as_any().downcast_ref::<Int64Array>()?, len, op, value)
        }
        DataType::UInt8 => {
            eval_int_cmp!(col.as_any().downcast_ref::<UInt8Array>()?, len, op, value)
        }
        DataType::UInt16 => {
            eval_int_cmp!(col.as_any().downcast_ref::<UInt16Array>()?, len, op, value)
        }
        DataType::UInt32 => {
            eval_int_cmp!(col.as_any().downcast_ref::<UInt32Array>()?, len, op, value)
        }
        DataType::UInt64 => {
            eval_int_cmp!(col.as_any().downcast_ref::<UInt64Array>()?, len, op, value)
        }
        DataType::Float32 => {
            eval_float_cmp!(col.as_any().downcast_ref::<Float32Array>()?, len, op, value)
        }
        DataType::Float64 => {
            let arr = col.as_any().downcast_ref::<Float64Array>()?;
            if is_float_scalar(value) {
                let Some(rhs_f) = scalar_to_f64(value) else {
                    return Some(TriMask::all_unknown(len));
                };
                let mut true_bits = vec![false; len];
                let mut unknown_bits = vec![false; len];
                for i in 0..len {
                    if arr.is_null(i) {
                        unknown_bits[i] = true;
                    } else {
                        let v = arr.value(i);
                        if v.is_nan() {
                            return None;
                        }
                        if let Some(ord) = v.partial_cmp(&rhs_f) {
                            true_bits[i] = ordering_matches(ord, op);
                        } else {
                            unknown_bits[i] = true;
                        }
                    }
                }
                Some(TriMask {
                    len,
                    true_bits,
                    unknown_bits,
                })
            } else if let Some(rhs_i) = scalar_to_i128(value) {
                let mut true_bits = vec![false; len];
                let mut unknown_bits = vec![false; len];
                for i in 0..len {
                    if arr.is_null(i) {
                        unknown_bits[i] = true;
                    } else {
                        let v = arr.value(i);
                        if v.is_nan() {
                            return None;
                        }
                        if let Some(ord) = compare_i128_f64(rhs_i, v).map(Ordering::reverse) {
                            true_bits[i] = ordering_matches(ord, op);
                        } else {
                            unknown_bits[i] = true;
                        }
                    }
                }
                Some(TriMask {
                    len,
                    true_bits,
                    unknown_bits,
                })
            } else {
                Some(TriMask::all_unknown(len))
            }
        }
        DataType::Utf8 => {
            eval_str_cmp!(col.as_any().downcast_ref::<StringArray>()?, len, op, value)
        }
        DataType::LargeUtf8 => eval_str_cmp!(
            col.as_any().downcast_ref::<LargeStringArray>()?,
            len,
            op,
            value
        ),
        DataType::Utf8View => eval_str_cmp!(
            col.as_any().downcast_ref::<StringViewArray>()?,
            len,
            op,
            value
        ),
        DataType::Binary => {
            eval_bin_cmp!(col.as_any().downcast_ref::<BinaryArray>()?, len, op, value)
        }
        DataType::LargeBinary => eval_bin_cmp!(
            col.as_any().downcast_ref::<LargeBinaryArray>()?,
            len,
            op,
            value
        ),
        DataType::BinaryView => eval_bin_cmp!(
            col.as_any().downcast_ref::<BinaryViewArray>()?,
            len,
            op,
            value
        ),
        _ => None,
    }
}

macro_rules! eval_int_in_list {
    ($arr:expr, $len:expr, $int_set:expr, $float_list:expr, $saw_null:expr) => {{
        let mut true_bits = vec![false; $len];
        let mut unknown_bits = vec![false; $len];
        for i in 0..$len {
            if $arr.is_null(i) {
                unknown_bits[i] = true;
            } else {
                let lhs = i128::from($arr.value(i));
                let matched = $int_set.contains(&lhs)
                    || $float_list
                        .iter()
                        .any(|&f| compare_i128_f64(lhs, f) == Some(Ordering::Equal));
                if matched {
                    true_bits[i] = true;
                } else if $saw_null {
                    unknown_bits[i] = true;
                }
            }
        }
        Some(TriMask {
            len: $len,
            true_bits,
            unknown_bits,
        })
    }};
}

fn eval_in_list_array(col: &dyn Array, len: usize, values: &[ScalarValue]) -> Option<TriMask> {
    if values.is_empty() {
        return Some(TriMask::all_false(len));
    }
    match col.data_type() {
        DataType::Null => Some(TriMask::all_unknown(len)),
        DataType::Boolean => {
            let arr = col.as_any().downcast_ref::<BooleanArray>()?;
            let mut has_true = false;
            let mut has_false = false;
            let mut saw_null = false;
            for v in values {
                match v {
                    ScalarValue::Boolean(Some(true)) => has_true = true,
                    ScalarValue::Boolean(Some(false)) => has_false = true,
                    _ => saw_null = true,
                }
            }
            let mut true_bits = vec![false; len];
            let mut unknown_bits = vec![false; len];
            for i in 0..len {
                if arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    let matched = if arr.value(i) { has_true } else { has_false };
                    if matched {
                        true_bits[i] = true;
                    } else if saw_null {
                        unknown_bits[i] = true;
                    }
                }
            }
            Some(TriMask {
                len,
                true_bits,
                unknown_bits,
            })
        }
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => {
            let mut int_set: HashSet<i128> = HashSet::with_capacity(values.len());
            let mut float_list: Vec<f64> = Vec::new();
            let mut saw_null = false;
            for v in values {
                if v.is_null() {
                    saw_null = true;
                } else if let Some(iv) = scalar_to_i128(v) {
                    int_set.insert(iv);
                } else if is_float_scalar(v)
                    && let Some(fv) = scalar_to_f64(v)
                {
                    if fv.is_nan() {
                        saw_null = true;
                    } else {
                        float_list.push(fv);
                    }
                } else {
                    saw_null = true;
                }
            }
            match col.data_type() {
                DataType::Int8 => eval_int_in_list!(
                    col.as_any().downcast_ref::<Int8Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::Int16 => eval_int_in_list!(
                    col.as_any().downcast_ref::<Int16Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::Int32 => eval_int_in_list!(
                    col.as_any().downcast_ref::<Int32Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::Int64 => eval_int_in_list!(
                    col.as_any().downcast_ref::<Int64Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::UInt8 => eval_int_in_list!(
                    col.as_any().downcast_ref::<UInt8Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::UInt16 => eval_int_in_list!(
                    col.as_any().downcast_ref::<UInt16Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::UInt32 => eval_int_in_list!(
                    col.as_any().downcast_ref::<UInt32Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                DataType::UInt64 => eval_int_in_list!(
                    col.as_any().downcast_ref::<UInt64Array>()?,
                    len,
                    int_set,
                    float_list,
                    saw_null
                ),
                _ => None,
            }
        }
        DataType::Float32 | DataType::Float64 => {
            let mut float_targets: Vec<f64> = Vec::new();
            let mut int_targets: Vec<i128> = Vec::new();
            let mut saw_null = false;
            for v in values {
                if v.is_null() {
                    saw_null = true;
                } else if is_float_scalar(v)
                    && let Some(fv) = scalar_to_f64(v)
                {
                    if fv.is_nan() {
                        saw_null = true;
                    } else {
                        float_targets.push(fv);
                    }
                } else if let Some(iv) = scalar_to_i128(v) {
                    int_targets.push(iv);
                } else {
                    saw_null = true;
                }
            }
            let mut true_bits = vec![false; len];
            let mut unknown_bits = vec![false; len];
            if let Some(arr) = col.as_any().downcast_ref::<Float64Array>() {
                for i in 0..len {
                    if arr.is_null(i) {
                        unknown_bits[i] = true;
                    } else {
                        let fv = arr.value(i);
                        if fv.is_nan() {
                            return None;
                        }
                        let matched = float_targets.contains(&fv)
                            || int_targets
                                .iter()
                                .any(|&iv| compare_i128_f64(iv, fv) == Some(Ordering::Equal));
                        if matched {
                            true_bits[i] = true;
                        } else if saw_null {
                            unknown_bits[i] = true;
                        }
                    }
                }
                Some(TriMask {
                    len,
                    true_bits,
                    unknown_bits,
                })
            } else {
                let arr = col.as_any().downcast_ref::<Float32Array>()?;
                for i in 0..len {
                    if arr.is_null(i) {
                        unknown_bits[i] = true;
                    } else {
                        let fv = f64::from(arr.value(i));
                        if fv.is_nan() {
                            return None;
                        }
                        let matched = float_targets.contains(&fv)
                            || int_targets
                                .iter()
                                .any(|&iv| compare_i128_f64(iv, fv) == Some(Ordering::Equal));
                        if matched {
                            true_bits[i] = true;
                        } else if saw_null {
                            unknown_bits[i] = true;
                        }
                    }
                }
                Some(TriMask {
                    len,
                    true_bits,
                    unknown_bits,
                })
            }
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let mut str_set: HashSet<&str> = HashSet::with_capacity(values.len());
            let mut saw_null = false;
            for v in values {
                match v {
                    ScalarValue::Utf8(Some(s)) => {
                        str_set.insert(s.as_str());
                    }
                    _ => saw_null = true,
                }
            }
            let mut true_bits = vec![false; len];
            let mut unknown_bits = vec![false; len];
            macro_rules! scan_strs {
                ($arr:expr) => {
                    for i in 0..len {
                        if $arr.is_null(i) {
                            unknown_bits[i] = true;
                        } else if str_set.contains($arr.value(i)) {
                            true_bits[i] = true;
                        } else if saw_null {
                            unknown_bits[i] = true;
                        }
                    }
                };
            }
            match col.data_type() {
                DataType::Utf8 => scan_strs!(col.as_any().downcast_ref::<StringArray>()?),
                DataType::LargeUtf8 => scan_strs!(col.as_any().downcast_ref::<LargeStringArray>()?),
                DataType::Utf8View => scan_strs!(col.as_any().downcast_ref::<StringViewArray>()?),
                _ => return None,
            }
            Some(TriMask {
                len,
                true_bits,
                unknown_bits,
            })
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            let mut bin_set: HashSet<&[u8]> = HashSet::with_capacity(values.len());
            let mut saw_null = false;
            for v in values {
                match v {
                    ScalarValue::Binary(Some(b)) => {
                        bin_set.insert(b.as_slice());
                    }
                    _ => saw_null = true,
                }
            }
            let mut true_bits = vec![false; len];
            let mut unknown_bits = vec![false; len];
            macro_rules! scan_bins {
                ($arr:expr) => {
                    for i in 0..len {
                        if $arr.is_null(i) {
                            unknown_bits[i] = true;
                        } else if bin_set.contains($arr.value(i)) {
                            true_bits[i] = true;
                        } else if saw_null {
                            unknown_bits[i] = true;
                        }
                    }
                };
            }
            match col.data_type() {
                DataType::Binary => scan_bins!(col.as_any().downcast_ref::<BinaryArray>()?),
                DataType::LargeBinary => {
                    scan_bins!(col.as_any().downcast_ref::<LargeBinaryArray>()?)
                }
                DataType::BinaryView => scan_bins!(col.as_any().downcast_ref::<BinaryViewArray>()?),
                _ => return None,
            }
            Some(TriMask {
                len,
                true_bits,
                unknown_bits,
            })
        }
        _ => None,
    }
}

fn eval_starts_with_array(col: &dyn Array, len: usize, prefix: &str) -> Option<TriMask> {
    let mut true_bits = vec![false; len];
    let mut unknown_bits = vec![false; len];
    macro_rules! scan_prefix {
        ($arr:expr) => {
            for i in 0..len {
                if $arr.is_null(i) {
                    unknown_bits[i] = true;
                } else {
                    true_bits[i] = $arr.value(i).starts_with(prefix);
                }
            }
        };
    }
    match col.data_type() {
        DataType::Utf8 => scan_prefix!(col.as_any().downcast_ref::<StringArray>()?),
        DataType::LargeUtf8 => scan_prefix!(col.as_any().downcast_ref::<LargeStringArray>()?),
        DataType::Utf8View => scan_prefix!(col.as_any().downcast_ref::<StringViewArray>()?),
        _ => return None,
    }
    Some(TriMask {
        len,
        true_bits,
        unknown_bits,
    })
}

fn eval_expr_at_row(
    expr: &Expr,
    batch: &RecordBatch,
    row_idx: usize,
    col_map: &HashMap<String, usize>,
) -> Result<TriState, DBError> {
    match expr {
        Expr::True => Ok(TriState::True),
        Expr::False => Ok(TriState::False),
        Expr::Cmp { column, op, value } => {
            let idx = lookup_col(column, col_map)?;
            eval_cmp_cell(batch.column(idx).as_ref(), row_idx, *op, value)
        }
        Expr::Between {
            column,
            low,
            high,
            inclusive,
        } => {
            let idx = lookup_col(column, col_map)?;
            let col = batch.column(idx).as_ref();
            let op_low = if *inclusive { CmpOp::GtEq } else { CmpOp::Gt };
            let op_high = if *inclusive { CmpOp::LtEq } else { CmpOp::Lt };
            let lower = eval_cmp_cell(col, row_idx, op_low, low)?;
            if lower == TriState::False {
                return Ok(TriState::False);
            }
            let upper = eval_cmp_cell(col, row_idx, op_high, high)?;
            Ok(lower.and(upper))
        }
        Expr::InList { column, values } => {
            let idx = lookup_col(column, col_map)?;
            let col = batch.column(idx).as_ref();
            if col.is_null(row_idx) {
                return Ok(TriState::Unknown);
            }
            let mut saw_null = false;
            for v in values {
                if v.is_null() {
                    saw_null = true;
                    continue;
                }
                match eval_cmp_cell(col, row_idx, CmpOp::Eq, v)? {
                    TriState::True => return Ok(TriState::True),
                    TriState::Unknown => saw_null = true,
                    TriState::False => {}
                }
            }
            Ok(if saw_null {
                TriState::Unknown
            } else {
                TriState::False
            })
        }
        Expr::StartsWith { column, prefix } => {
            let idx = lookup_col(column, col_map)?;
            let col = batch.column(idx).as_ref();
            if col.is_null(row_idx) {
                return Ok(TriState::Unknown);
            }
            let matched = if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
                a.value(row_idx).starts_with(prefix)
            } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
                a.value(row_idx).starts_with(prefix)
            } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
                a.value(row_idx).starts_with(prefix)
            } else {
                return Err(DBError::UnsupportedPredicate {
                    reason: format!("StartsWith requires string column '{column}'"),
                });
            };
            Ok(TriState::from_bool(matched))
        }
        Expr::IsNull { column, negated } => {
            let idx = lookup_col(column, col_map)?;
            let is_null = batch.column(idx).is_null(row_idx);
            Ok(TriState::from_bool(if *negated {
                !is_null
            } else {
                is_null
            }))
        }
        Expr::Not(child) => Ok(eval_expr_at_row(child, batch, row_idx, col_map)?.not()),
        Expr::And(children) => {
            let mut acc = TriState::True;
            for child in children {
                acc = acc.and(eval_expr_at_row(child, batch, row_idx, col_map)?);
                if acc == TriState::False {
                    return Ok(TriState::False);
                }
            }
            Ok(acc)
        }
        Expr::Or(children) => {
            let mut acc = TriState::False;
            for child in children {
                acc = acc.or(eval_expr_at_row(child, batch, row_idx, col_map)?);
                if acc == TriState::True {
                    return Ok(TriState::True);
                }
            }
            Ok(acc)
        }
        other => Err(DBError::UnsupportedPredicate {
            reason: format!("unsupported predicate in gather_first_per_prefix: {other:?}"),
        }),
    }
}

#[inline]
fn lookup_col(column: &str, col_map: &HashMap<String, usize>) -> Result<usize, DBError> {
    col_map.get(column).copied().ok_or_else(|| {
        DBError::Key(KeyExtractError::NoSuchField {
            name: column.to_string(),
        })
    })
}

fn eval_cmp_cell(
    col: &dyn Array,
    row_idx: usize,
    op: CmpOp,
    value: &ScalarValue,
) -> Result<TriState, DBError> {
    if col.is_null(row_idx) || value.is_null() {
        return Ok(TriState::Unknown);
    }
    let single = col.slice(row_idx, 1);
    let Some(mask) = eval_cmp_array(single.as_ref(), 1, op, value) else {
        return Err(DBError::UnsupportedPredicate {
            reason: format!("unsupported column type {:?} in filter", col.data_type()),
        });
    };
    if mask.true_bits[0] {
        Ok(TriState::True)
    } else if mask.unknown_bits[0] {
        Ok(TriState::Unknown)
    } else {
        Ok(TriState::False)
    }
}

#[inline]
fn eval_cmp_cell_fast(
    col: &dyn Array,
    row_idx: usize,
    op: CmpOp,
    value: &ScalarValue,
) -> Result<TriState, DBError> {
    if col.is_null(row_idx) || value.is_null() {
        return Ok(TriState::Unknown);
    }
    if let (Some(arr), ScalarValue::Boolean(Some(rhs))) =
        (col.as_any().downcast_ref::<BooleanArray>(), value)
    {
        return Ok(TriState::from_bool(ordering_matches(
            arr.value(row_idx).cmp(rhs),
            op,
        )));
    }
    if let (Some(arr), ScalarValue::Int64(Some(rhs))) =
        (col.as_any().downcast_ref::<Int64Array>(), value)
    {
        return Ok(TriState::from_bool(ordering_matches(
            arr.value(row_idx).cmp(rhs),
            op,
        )));
    }
    if let (Some(arr), ScalarValue::Utf8(Some(rhs))) =
        (col.as_any().downcast_ref::<StringArray>(), value)
    {
        return Ok(TriState::from_bool(ordering_matches(
            arr.value(row_idx).cmp(rhs.as_str()),
            op,
        )));
    }
    if let (Some(arr), ScalarValue::Binary(Some(rhs))) =
        (col.as_any().downcast_ref::<BinaryArray>(), value)
    {
        return Ok(TriState::from_bool(ordering_matches(
            arr.value(row_idx).cmp(rhs.as_slice()),
            op,
        )));
    }
    eval_cmp_cell(col, row_idx, op, value)
}

fn eval_row_filter_fast(
    expr: &Expr,
    batch: &RecordBatch,
    row_idx: usize,
    col_map: &HashMap<String, usize>,
) -> Result<bool, DBError> {
    if let Expr::Cmp { column, op, value } = expr {
        let idx = lookup_col(column, col_map)?;
        return Ok(eval_cmp_cell_fast(batch.column(idx).as_ref(), row_idx, *op, value)?.is_true());
    }
    Ok(eval_expr_at_row(expr, batch, row_idx, col_map)?.is_true())
}

// ─── Vectorized `ScanBuilder::collect` Pipeline ─────────────────────────────

pub(crate) async fn collect_vectorized_scan<FS, E>(
    db: &DbInner<FS, E>,
    plan: &ScanPlan,
) -> Result<Option<Vec<RecordBatch>>, DBError>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    let key_schema = db.extractor().key_schema();
    if key_schema.fields().len() != 1 {
        return Ok(None);
    }
    let key_field = &key_schema.fields()[0];
    if !matches!(key_field.data_type(), DataType::Binary | DataType::Utf8) {
        return Ok(None);
    }

    let result_schema = plan
        .projected_schema
        .clone()
        .unwrap_or_else(|| db.current_schema());
    let (exec_scan_schema, pk_idx_in_exec) = build_exec_scan_schema(&plan.scan_schema, key_field);
    let col_map = build_column_index_map(&exec_scan_schema);

    if let Some(ref pred) = plan.residual_predicate
        && !check_predicate_supported(pred, &exec_scan_schema, &col_map)
    {
        return Ok(None);
    }

    let Some(key_bounds) = ByteKeyBounds::from_selection(&plan.mutable_selection) else {
        return Ok(None);
    };

    if plan.limit == Some(0) {
        return Ok(Some(Vec::new()));
    }

    let has_mutable = !plan.mutable_row_set.is_empty();
    let has_immutables = !plan.immutable_segments.is_empty();
    let has_ssts = !plan.sst_selections.is_empty();
    if !has_mutable && !has_immutables && !has_ssts {
        return Ok(Some(Vec::new()));
    }

    let result_proj_indices = if exec_scan_schema.as_ref() == result_schema.as_ref() {
        None
    } else {
        Some(schema_projection_indices(
            &exec_scan_schema,
            &result_schema,
        )?)
    };

    let mem_snap = if has_mutable {
        let Some(snap) = plan.super_version.mem().try_snapshot_vectorized() else {
            return Ok(None);
        };
        Some(snap)
    } else {
        None
    };

    let read_ts_raw = plan.read_ts.get();

    // ── Single-Version Fast Path (`DynMem` only, 100% unique keys, zero deletes) ──
    if !has_immutables
        && !has_ssts
        && let Some(ref snap) = mem_snap
        && snap.deletes.is_empty()
        && snap.replaces == 0
        && snap.total_batch_rows == snap.index_len
    {
        return collect_single_version_dynmem_fast(
            snap,
            &exec_scan_schema,
            pk_idx_in_exec,
            &result_schema,
            result_proj_indices.as_deref(),
            &key_bounds,
            plan.residual_predicate.as_ref(),
            &col_map,
            read_ts_raw,
            plan.limit,
        );
    }

    // ── General Multi-Source Vectorized Merge Path ──
    let immutables: &[Arc<ImmutableSegment>] = &plan.immutable_segments;

    let sst_runs = if has_ssts {
        db.collect_sst_vectorized_runs(plan, &exec_scan_schema)
            .await?
    } else {
        Vec::new()
    };

    let mut data_batches: Vec<RecordBatch> = Vec::new();
    let mut delete_batches: Vec<RecordBatch> = Vec::new();

    // Record source descriptors referencing indices into `data_batches` and `delete_batches`.
    let mut dyn_data_slots: Vec<(usize, UInt64Array)> = Vec::new();
    let mut dyn_del_slots: Vec<(usize, usize, UInt64Array)> = Vec::new();
    if let Some(snap) = mem_snap {
        for (raw_b, ts_arr) in snap.batches {
            if raw_b.num_rows() == 0 {
                continue;
            }
            let adapted = adapt_record_batch_to_schema(&raw_b, &exec_scan_schema)?;
            let idx = data_batches.len();
            data_batches.push(adapted);
            dyn_data_slots.push((idx, ts_arr));
        }
        for (del_b, ts_arr) in snap.deletes {
            if del_b.num_rows() == 0 {
                continue;
            }
            let Some(del_pk_idx) =
                find_matching_field_index(del_b.schema().as_ref(), key_field.as_ref())
            else {
                return Ok(None);
            };
            let idx = delete_batches.len();
            delete_batches.push(del_b);
            dyn_del_slots.push((idx, del_pk_idx, ts_arr));
        }
    }

    struct ImmDesc {
        seg_idx: usize,
        data_batch_idx: Option<usize>,
        del_batch_info: Option<(usize, usize, UInt64Array)>,
    }
    let mut imm_descs = Vec::with_capacity(immutables.len());
    for (seg_idx, seg) in immutables.iter().enumerate() {
        let data_batch_idx = if seg.storage().num_rows() > 0 {
            let adapted = adapt_record_batch_to_schema(seg.storage(), &exec_scan_schema)?;
            let idx = data_batches.len();
            data_batches.push(adapted);
            Some(idx)
        } else {
            None
        };
        let del_batch_info = if !seg.delete_sidecar().is_empty() {
            let del_rb = seg
                .delete_sidecar()
                .to_record_batch()
                .map_err(KeyExtractError::Arrow)?;
            let Some(del_pk_idx) =
                find_matching_field_index(del_rb.schema().as_ref(), key_field.as_ref())
            else {
                return Ok(None);
            };
            let Some(ts_col) = del_rb
                .column_by_name(crate::mvcc::MVCC_COMMIT_COL)
                .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
                .cloned()
            else {
                return Ok(None);
            };
            let idx = delete_batches.len();
            delete_batches.push(del_rb);
            Some((idx, del_pk_idx, ts_col))
        } else {
            None
        };
        imm_descs.push(ImmDesc {
            seg_idx,
            data_batch_idx,
            del_batch_info,
        });
    }

    struct SstDesc {
        data_chunks: Vec<(usize, UInt64Array)>,
        del_chunks: Vec<(usize, usize, UInt64Array)>,
    }
    let mut sst_descs = Vec::with_capacity(sst_runs.len());
    for run in sst_runs {
        let mut data_chunks = Vec::with_capacity(run.data_batches.len());
        for (adapted_b, ts_col) in run.data_batches {
            let idx = data_batches.len();
            data_batches.push(adapted_b);
            data_chunks.push((idx, ts_col));
        }
        let mut del_chunks = Vec::with_capacity(run.delete_batches.len());
        for (del_b, ts_col) in run.delete_batches {
            let Some(del_pk_idx) =
                find_matching_field_index(del_b.schema().as_ref(), key_field.as_ref())
            else {
                return Ok(None);
            };
            let idx = delete_batches.len();
            delete_batches.push(del_b);
            del_chunks.push((idx, del_pk_idx, ts_col));
        }
        sst_descs.push(SstDesc {
            data_chunks,
            del_chunks,
        });
    }

    // Freeze batch pools and construct zero-copy borrowed cursors.
    let data_batches = data_batches;
    let delete_batches = delete_batches;

    let mut runs: Vec<MergeRun<'_>> = Vec::new();

    // 1. DynMem sorted run (if non-empty).
    if !dyn_data_slots.is_empty() || !dyn_del_slots.is_empty() {
        let mut entries: Vec<MaterializedRunItem<'_>> = Vec::new();
        let mut seq_tie = 0usize;
        for (b_idx, ts_arr) in &dyn_data_slots {
            let b = &data_batches[*b_idx];
            let Some(pk_col) = ByteKeyColumn::from_array(b.column(pk_idx_in_exec).as_ref()) else {
                return Ok(None);
            };
            for r in 0..b.num_rows() {
                let ts = ts_arr.value(r);
                if ts > read_ts_raw {
                    continue;
                }
                let kb = pk_col.value_bytes(r);
                if !key_bounds.contains(kb) {
                    continue;
                }
                entries.push(MaterializedRunItem {
                    key: kb,
                    commit_ts: ts,
                    is_tombstone: false,
                    data_batch_idx: *b_idx,
                    row_idx: r,
                    seq_tie,
                });
                seq_tie += 1;
            }
        }
        for (del_b_idx, del_pk_idx, ts_arr) in &dyn_del_slots {
            let b = &delete_batches[*del_b_idx];
            let Some(pk_col) = ByteKeyColumn::from_array(b.column(*del_pk_idx).as_ref()) else {
                return Ok(None);
            };
            for r in 0..b.num_rows() {
                let ts = ts_arr.value(r);
                if ts > read_ts_raw {
                    continue;
                }
                let kb = pk_col.value_bytes(r);
                if !key_bounds.contains(kb) {
                    continue;
                }
                entries.push(MaterializedRunItem {
                    key: kb,
                    commit_ts: ts,
                    is_tombstone: true,
                    data_batch_idx: usize::MAX,
                    row_idx: 0,
                    seq_tie,
                });
                seq_tie += 1;
            }
        }
        if !entries.is_empty() {
            entries.sort_unstable_by(|a, b| {
                a.key
                    .cmp(b.key)
                    .then_with(|| b.commit_ts.cmp(&a.commit_ts))
                    .then_with(|| b.is_tombstone.cmp(&a.is_tombstone))
                    .then_with(|| b.seq_tie.cmp(&a.seq_tie))
            });
            runs.push(MergeRun {
                priority: SourcePriority::Mutable,
                source_group: 0,
                cursor: RunCursor::Materialized { entries, pos: 0 },
            });
        }
    }

    // 2. ImmutableMemTable sorted runs.
    let mut next_group = 1usize;
    for desc in &imm_descs {
        let group = next_group;
        next_group += 1;
        let seg = &immutables[desc.seg_idx];
        if let Some((del_b_idx, del_pk_idx, ref ts_col)) = desc.del_batch_info {
            let b = &delete_batches[del_b_idx];
            let Some(pk_col) = ByteKeyColumn::from_array(b.column(del_pk_idx).as_ref()) else {
                return Ok(None);
            };
            let (start, end) = key_bounds.narrow_sorted_range(&pk_col, b.num_rows());
            if start < end {
                runs.push(MergeRun {
                    priority: SourcePriority::Immutable,
                    source_group: group,
                    cursor: RunCursor::Chunks {
                        chunks: vec![SortedChunk {
                            pk_col,
                            ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                            tombstones: None,
                            is_delete_only: true,
                            data_batch_idx: usize::MAX,
                            row_pos: start,
                            row_end: end,
                        }],
                        chunk_idx: 0,
                        read_ts_raw,
                        bounds: None,
                    },
                });
            }
        }
        if let Some(b_idx) = desc.data_batch_idx {
            let b = &data_batches[b_idx];
            let Some(pk_col) = ByteKeyColumn::from_array(b.column(pk_idx_in_exec).as_ref()) else {
                return Ok(None);
            };
            let (start, end) = key_bounds.narrow_sorted_range(&pk_col, b.num_rows());
            if start < end {
                let mvcc = seg.mvcc_columns();
                runs.push(MergeRun {
                    priority: SourcePriority::Immutable,
                    source_group: group,
                    cursor: RunCursor::Chunks {
                        chunks: vec![SortedChunk {
                            pk_col,
                            ts_source: TsSource::Timestamps(mvcc.commit_ts.as_slice()),
                            tombstones: Some(mvcc.tombstone.as_slice()),
                            is_delete_only: false,
                            data_batch_idx: b_idx,
                            row_pos: start,
                            row_end: end,
                        }],
                        chunk_idx: 0,
                        read_ts_raw,
                        bounds: None,
                    },
                });
            }
        }
    }

    // 3. SST sorted runs.
    for desc in &sst_descs {
        let group = next_group;
        next_group += 1;
        if !desc.del_chunks.is_empty() {
            let mut chunks = Vec::with_capacity(desc.del_chunks.len());
            for (del_b_idx, del_pk_idx, ts_col) in &desc.del_chunks {
                let b = &delete_batches[*del_b_idx];
                let Some(pk_col) = ByteKeyColumn::from_array(b.column(*del_pk_idx).as_ref()) else {
                    return Ok(None);
                };
                let (start, end) = key_bounds.narrow_sorted_range(&pk_col, b.num_rows());
                if start < end {
                    chunks.push(SortedChunk {
                        pk_col,
                        ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                        tombstones: None,
                        is_delete_only: true,
                        data_batch_idx: usize::MAX,
                        row_pos: start,
                        row_end: end,
                    });
                }
            }
            if !chunks.is_empty() {
                runs.push(MergeRun {
                    priority: SourcePriority::Sstable,
                    source_group: group,
                    cursor: RunCursor::Chunks {
                        chunks,
                        chunk_idx: 0,
                        read_ts_raw,
                        bounds: None,
                    },
                });
            }
        }

        if !desc.data_chunks.is_empty() {
            let mut chunks = Vec::with_capacity(desc.data_chunks.len());
            for (b_idx, ts_col) in &desc.data_chunks {
                let b = &data_batches[*b_idx];
                let Some(pk_col) = ByteKeyColumn::from_array(b.column(pk_idx_in_exec).as_ref())
                else {
                    return Ok(None);
                };
                let (start, end) = key_bounds.narrow_sorted_range(&pk_col, b.num_rows());
                if start < end {
                    chunks.push(SortedChunk {
                        pk_col,
                        ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                        tombstones: None,
                        is_delete_only: false,
                        data_batch_idx: *b_idx,
                        row_pos: start,
                        row_end: end,
                    });
                }
            }
            if !chunks.is_empty() {
                runs.push(MergeRun {
                    priority: SourcePriority::Sstable,
                    source_group: group,
                    cursor: RunCursor::Chunks {
                        chunks,
                        chunk_idx: 0,
                        read_ts_raw,
                        bounds: None,
                    },
                });
            }
        }
    }

    if runs.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let mut heap: BinaryHeap<Reverse<RunHeapItem<'_>>> = BinaryHeap::with_capacity(runs.len());
    for (run_idx, run) in runs.iter_mut().enumerate() {
        if let Some(peek) = run.cursor.next_visible() {
            heap.push(Reverse(RunHeapItem {
                key: peek.key,
                commit_ts: peek.commit_ts,
                priority: run.priority,
                is_tombstone: peek.is_tombstone,
                source_group: run.source_group,
                run_idx,
                data_batch_idx: peek.data_batch_idx,
                row_idx: peek.row_idx,
            }));
        }
    }

    let gather_chunk_cap = match (plan.residual_predicate.is_some(), plan.limit) {
        (true, Some(lim)) => lim.clamp(64, VECTORIZED_GATHER_CHUNK_ROWS),
        (false, Some(lim)) => lim.clamp(1, VECTORIZED_GATHER_CHUNK_ROWS),
        (_, None) => VECTORIZED_GATHER_CHUNK_ROWS,
    };

    let mut pending_locs: Vec<(usize, usize)> = Vec::with_capacity(gather_chunk_cap.min(1024));
    let mut out_batches: Vec<RecordBatch> = Vec::new();
    let mut total_emitted = 0usize;
    let mut skip_key_buf: Vec<u8> = Vec::with_capacity(64);
    let mut has_prev_key = false;

    let flush_chunk = |locs: &mut Vec<(usize, usize)>,
                       out: &mut Vec<RecordBatch>,
                       emitted: &mut usize|
     -> Result<Option<bool>, DBError> {
        if locs.is_empty() {
            return Ok(Some(false));
        }
        let mut batch = interleave_batches_to_schema(&exec_scan_schema, &data_batches, locs)
            .map_err(KeyExtractError::Arrow)?;
        locs.clear();

        if let Some(ref pred) = plan.residual_predicate {
            let Some(mask) = eval_expr_mask(pred, &batch, &col_map) else {
                return Ok(None);
            };
            let kept = mask.true_bits.iter().filter(|&&b| b).count();
            if kept == 0 {
                return Ok(Some(false));
            }
            if kept < batch.num_rows() {
                let bool_arr = BooleanArray::from(mask.true_bits);
                batch = filter_record_batch(&batch, &bool_arr).map_err(KeyExtractError::Arrow)?;
            }
        }

        if let Some(lim) = plan.limit {
            let remaining = lim.saturating_sub(*emitted);
            if batch.num_rows() > remaining {
                batch = batch.slice(0, remaining);
            }
        }
        if batch.num_rows() > 0 {
            let projected =
                project_batch_by_indices(&batch, result_proj_indices.as_deref(), &result_schema)
                    .map_err(KeyExtractError::Arrow)?;
            *emitted += projected.num_rows();
            out.push(projected);
        }
        let hit_limit = plan.limit.is_some_and(|lim| *emitted >= lim);
        Ok(Some(hit_limit))
    };

    while let Some(Reverse(item)) = heap.pop() {
        let is_dup = has_prev_key && skip_key_buf.as_slice() == item.key;

        if !is_dup {
            skip_key_buf.clear();
            skip_key_buf.extend_from_slice(item.key);
            has_prev_key = true;

            if !item.is_tombstone {
                pending_locs.push((item.data_batch_idx, item.row_idx));
            }
        }

        if let Some(next_peek) = runs[item.run_idx].cursor.next_visible() {
            heap.push(Reverse(RunHeapItem {
                key: next_peek.key,
                commit_ts: next_peek.commit_ts,
                priority: runs[item.run_idx].priority,
                is_tombstone: next_peek.is_tombstone,
                source_group: runs[item.run_idx].source_group,
                run_idx: item.run_idx,
                data_batch_idx: next_peek.data_batch_idx,
                row_idx: next_peek.row_idx,
            }));
        }

        if plan.residual_predicate.is_none()
            && let Some(lim) = plan.limit
            && total_emitted + pending_locs.len() >= lim
        {
            break;
        }

        if pending_locs.len() >= gather_chunk_cap {
            let Some(hit_limit) =
                flush_chunk(&mut pending_locs, &mut out_batches, &mut total_emitted)?
            else {
                return Ok(None);
            };
            if hit_limit {
                return Ok(Some(out_batches));
            }
        }
    }

    if !pending_locs.is_empty() {
        let Some(_) = flush_chunk(&mut pending_locs, &mut out_batches, &mut total_emitted)? else {
            return Ok(None);
        };
    }

    Ok(Some(out_batches))
}

#[allow(clippy::too_many_arguments)]
fn collect_single_version_dynmem_fast(
    snap: &crate::inmem::mutable::memtable::DynMemVectorSnapshot,
    exec_scan_schema: &SchemaRef,
    pk_idx_in_exec: usize,
    result_schema: &SchemaRef,
    result_proj_indices: Option<&[usize]>,
    key_bounds: &ByteKeyBounds,
    residual_predicate: Option<&Expr>,
    col_map: &HashMap<String, usize>,
    read_ts_raw: u64,
    limit: Option<usize>,
) -> Result<Option<Vec<RecordBatch>>, DBError> {
    if limit == Some(0) {
        return Ok(Some(Vec::new()));
    }
    let pk_col_name = exec_scan_schema.field(pk_idx_in_exec).name().as_str();
    let bounds_unbounded = key_bounds.is_unbounded();

    // Fast pre-pass: check whether all non-empty candidate batches are internally strictly
    // `_pk`-ascending and mutually non-overlapping once ordered by `first_key` (`O(B log B)`).
    // When true, we can binary-search narrow `[start, end)` per batch, stop immediately at
    // `limit`, and project zero-copy without any row-level quicksort or `interleave`!
    struct PreBatchDesc<'a> {
        slot_idx: usize,
        start_row: usize,
        end_row: usize,
        all_ts_visible: bool,
        first_key: &'a [u8],
        last_key: &'a [u8],
    }

    let mut all_internally_sorted = true;
    let mut pre_descs: Vec<PreBatchDesc<'_>> = Vec::with_capacity(snap.batches.len());
    for (slot_idx, (raw_batch, commit_ts_arr)) in snap.batches.iter().enumerate() {
        let n = raw_batch.num_rows();
        if n == 0 {
            continue;
        }
        let ts_slice = commit_ts_arr.values().as_ref();
        let all_ts_visible = ts_slice.iter().all(|&ts| ts <= read_ts_raw);
        if !all_ts_visible && ts_slice.iter().all(|&ts| ts > read_ts_raw) {
            continue;
        }
        let Some(raw_pk_arr) = raw_batch.column_by_name(pk_col_name) else {
            all_internally_sorted = false;
            break;
        };
        let Some(pk_col) = ByteKeyColumn::from_array(raw_pk_arr.as_ref()) else {
            return Ok(None);
        };
        let mut sorted = true;
        for r in 1..n {
            if pk_col.value_bytes(r - 1) >= pk_col.value_bytes(r) {
                sorted = false;
                break;
            }
        }
        if !sorted {
            all_internally_sorted = false;
            break;
        }
        let (start_row, end_row) = if bounds_unbounded {
            (0, n)
        } else {
            key_bounds.narrow_sorted_range(&pk_col, n)
        };
        if start_row >= end_row {
            continue;
        }
        pre_descs.push(PreBatchDesc {
            slot_idx,
            start_row,
            end_row,
            all_ts_visible,
            first_key: pk_col.value_bytes(start_row),
            last_key: pk_col.value_bytes(end_row - 1),
        });
    }

    if all_internally_sorted {
        if pre_descs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if pre_descs.len() > 1 {
            pre_descs.sort_unstable_by(|a, b| a.first_key.cmp(b.first_key));
        }
        let non_overlapping = pre_descs.windows(2).all(|w| w[0].last_key < w[1].first_key);
        if non_overlapping {
            let mut out = Vec::with_capacity(pre_descs.len());
            let mut emitted = 0usize;
            for desc in pre_descs {
                if let Some(lim) = limit
                    && emitted >= lim
                {
                    break;
                }
                let (raw_batch, commit_ts_arr) = &snap.batches[desc.slot_idx];
                let slice_len = desc.end_row - desc.start_row;
                let sliced_raw = if desc.start_row == 0 && desc.end_row == raw_batch.num_rows() {
                    raw_batch.clone()
                } else {
                    raw_batch.slice(desc.start_row, slice_len)
                };
                let mut batch = adapt_record_batch_to_schema(&sliced_raw, exec_scan_schema)?;

                if !desc.all_ts_visible || residual_predicate.is_some() {
                    let ts_sub = &commit_ts_arr.values()[desc.start_row..desc.end_row];
                    let pred_mask = match residual_predicate {
                        Some(pred) => {
                            let Some(m) = eval_expr_mask(pred, &batch, col_map) else {
                                return Ok(None);
                            };
                            Some(m)
                        }
                        None => None,
                    };
                    let mut keep = Vec::with_capacity(slice_len);
                    let mut kept_count = 0usize;
                    match (desc.all_ts_visible, pred_mask.as_ref()) {
                        (true, Some(pm)) => {
                            for &flag in &pm.true_bits[..slice_len] {
                                keep.push(flag);
                                kept_count += usize::from(flag);
                            }
                        }
                        (false, Some(pm)) => {
                            for i in 0..slice_len {
                                let ok = ts_sub[i] <= read_ts_raw && pm.true_bits[i];
                                keep.push(ok);
                                kept_count += usize::from(ok);
                            }
                        }
                        (false, None) => {
                            for &ts in ts_sub {
                                let ok = ts <= read_ts_raw;
                                keep.push(ok);
                                kept_count += usize::from(ok);
                            }
                        }
                        (true, None) => {
                            kept_count = slice_len;
                        }
                    }
                    if kept_count == 0 {
                        continue;
                    }
                    if kept_count < slice_len {
                        let mask = BooleanArray::from(keep);
                        batch =
                            filter_record_batch(&batch, &mask).map_err(KeyExtractError::Arrow)?;
                    }
                }

                if batch.num_rows() == 0 {
                    continue;
                }
                if let Some(lim) = limit {
                    let rem = lim.saturating_sub(emitted);
                    if rem == 0 {
                        break;
                    }
                    if batch.num_rows() > rem {
                        batch = batch.slice(0, rem);
                    }
                }
                let projected =
                    project_batch_by_indices(&batch, result_proj_indices, result_schema)
                        .map_err(KeyExtractError::Arrow)?;
                emitted += projected.num_rows();
                out.push(projected);
            }
            return Ok(Some(out));
        }
    }

    let mut filtered_batches: Vec<RecordBatch> = Vec::with_capacity(snap.batches.len());

    for (raw_batch, commit_ts_arr) in &snap.batches {
        let n = raw_batch.num_rows();
        if n == 0 {
            continue;
        }
        let ts_slice = commit_ts_arr.values().as_ref();
        let all_ts_visible = ts_slice.iter().all(|&ts| ts <= read_ts_raw);
        if !all_ts_visible && ts_slice.iter().all(|&ts| ts > read_ts_raw) {
            continue;
        }

        let mut batch = adapt_record_batch_to_schema(raw_batch, exec_scan_schema)?;

        if all_ts_visible && bounds_unbounded && residual_predicate.is_none() {
            filtered_batches.push(batch);
            continue;
        }

        let Some(pk_col) = ByteKeyColumn::from_array(batch.column(pk_idx_in_exec).as_ref()) else {
            return Ok(None);
        };

        let mut keep = vec![true; n];
        let mut any_kept = false;
        for (i, keep_flag) in keep.iter_mut().enumerate() {
            let ok = ts_slice[i] <= read_ts_raw
                && (bounds_unbounded || key_bounds.contains(pk_col.value_bytes(i)));
            *keep_flag = ok;
            any_kept |= ok;
        }
        if !any_kept {
            continue;
        }

        if let Some(pred) = residual_predicate {
            let Some(pred_mask) = eval_expr_mask(pred, &batch, col_map) else {
                return Ok(None);
            };
            any_kept = false;
            for i in 0..n {
                let ok = keep[i] && pred_mask.true_bits[i];
                keep[i] = ok;
                any_kept |= ok;
            }
            if !any_kept {
                continue;
            }
        }

        let kept_count = keep.iter().filter(|&&b| b).count();
        if kept_count < n {
            let mask = BooleanArray::from(keep);
            batch = filter_record_batch(&batch, &mask).map_err(KeyExtractError::Arrow)?;
        }
        if batch.num_rows() > 0 {
            filtered_batches.push(batch);
        }
    }

    if filtered_batches.is_empty() {
        return Ok(Some(Vec::new()));
    }

    // Check if surviving batches are internally `_pk`-sorted and non-overlapping once ordered by
    // `first_key`.
    let mut post_sorted = true;
    let mut batch_order: Vec<usize> = (0..filtered_batches.len()).collect();
    for b in &filtered_batches {
        let Some(pk_col) = ByteKeyColumn::from_array(b.column(pk_idx_in_exec).as_ref()) else {
            return Ok(None);
        };
        for r in 1..b.num_rows() {
            if pk_col.value_bytes(r - 1) >= pk_col.value_bytes(r) {
                post_sorted = false;
                break;
            }
        }
        if !post_sorted {
            break;
        }
    }
    if post_sorted && batch_order.len() > 1 {
        batch_order.sort_unstable_by(|&ia, &ib| {
            let Some(ca) =
                ByteKeyColumn::from_array(filtered_batches[ia].column(pk_idx_in_exec).as_ref())
            else {
                return std::cmp::Ordering::Equal;
            };
            let Some(cb) =
                ByteKeyColumn::from_array(filtered_batches[ib].column(pk_idx_in_exec).as_ref())
            else {
                return std::cmp::Ordering::Equal;
            };
            ca.value_bytes(0).cmp(cb.value_bytes(0))
        });
        for w in batch_order.windows(2) {
            let ba = &filtered_batches[w[0]];
            let bb = &filtered_batches[w[1]];
            let Some(ca) = ByteKeyColumn::from_array(ba.column(pk_idx_in_exec).as_ref()) else {
                return Ok(None);
            };
            let Some(cb) = ByteKeyColumn::from_array(bb.column(pk_idx_in_exec).as_ref()) else {
                return Ok(None);
            };
            if ca.value_bytes(ba.num_rows() - 1) >= cb.value_bytes(0) {
                post_sorted = false;
                break;
            }
        }
    }

    if post_sorted {
        let mut out = Vec::with_capacity(batch_order.len());
        let mut emitted = 0usize;
        for idx in batch_order {
            let mut b = filtered_batches[idx].clone();
            if let Some(lim) = limit {
                let rem = lim.saturating_sub(emitted);
                if rem == 0 {
                    break;
                }
                if b.num_rows() > rem {
                    b = b.slice(0, rem);
                }
            }
            let projected = project_batch_by_indices(&b, result_proj_indices, result_schema)
                .map_err(KeyExtractError::Arrow)?;
            emitted += projected.num_rows();
            out.push(projected);
        }
        return Ok(Some(out));
    }

    // Sort `(key_bytes, batch_idx, row_idx)` views across filtered batches, truncate to `limit`,
    // project columns once per batch, and gather via `interleave`.
    let total_rows: usize = filtered_batches.iter().map(RecordBatch::num_rows).sum();
    let mut keyed_locs: Vec<(&[u8], usize, usize)> = Vec::with_capacity(total_rows);
    for (b_idx, b) in filtered_batches.iter().enumerate() {
        let Some(pk_col) = ByteKeyColumn::from_array(b.column(pk_idx_in_exec).as_ref()) else {
            return Ok(None);
        };
        for r in 0..b.num_rows() {
            keyed_locs.push((pk_col.value_bytes(r), b_idx, r));
        }
    }
    keyed_locs.sort_unstable_by(|a, b| a.0.cmp(b.0));
    if let Some(lim) = limit
        && keyed_locs.len() > lim
    {
        keyed_locs.truncate(lim);
    }

    let projected_sources: Vec<RecordBatch> = filtered_batches
        .iter()
        .map(|b| project_batch_by_indices(b, result_proj_indices, result_schema))
        .collect::<Result<Vec<_>, _>>()
        .map_err(KeyExtractError::Arrow)?;

    let mut out = Vec::new();
    let mut indices_buf: Vec<(usize, usize)> =
        Vec::with_capacity(keyed_locs.len().min(VECTORIZED_GATHER_CHUNK_ROWS));
    for chunk in keyed_locs.chunks(VECTORIZED_GATHER_CHUNK_ROWS) {
        indices_buf.clear();
        indices_buf.extend(chunk.iter().map(|&(_, b, r)| (b, r)));
        let gathered =
            interleave_batches_to_schema(result_schema, &projected_sources, &indices_buf)
                .map_err(KeyExtractError::Arrow)?;
        if gathered.num_rows() > 0 {
            out.push(gathered);
        }
    }
    Ok(Some(out))
}

// ─── Sorted Run Cursor Primitives for Multi-Source Merge ────────────────────

#[derive(Clone, Copy)]
struct MaterializedRunItem<'a> {
    key: &'a [u8],
    commit_ts: u64,
    is_tombstone: bool,
    data_batch_idx: usize,
    row_idx: usize,
    seq_tie: usize,
}

#[derive(Clone, Copy)]
enum TsSource<'a> {
    UInt64(&'a [u64]),
    Timestamps(&'a [Timestamp]),
}

impl<'a> TsSource<'a> {
    #[inline]
    fn get(&self, row: usize) -> u64 {
        match self {
            Self::UInt64(slice) => slice[row],
            Self::Timestamps(slice) => slice[row].get(),
        }
    }
}

struct SortedChunk<'a> {
    pk_col: ByteKeyColumn<'a>,
    ts_source: TsSource<'a>,
    tombstones: Option<&'a [bool]>,
    is_delete_only: bool,
    data_batch_idx: usize,
    row_pos: usize,
    row_end: usize,
}

struct PeekedRunItem<'a> {
    key: &'a [u8],
    commit_ts: u64,
    is_tombstone: bool,
    data_batch_idx: usize,
    row_idx: usize,
}

enum RunCursor<'a> {
    Materialized {
        entries: Vec<MaterializedRunItem<'a>>,
        pos: usize,
    },
    Chunks {
        chunks: Vec<SortedChunk<'a>>,
        chunk_idx: usize,
        read_ts_raw: u64,
        bounds: Option<&'a ByteKeyBounds>,
    },
}

impl<'a> RunCursor<'a> {
    fn next_visible(&mut self) -> Option<PeekedRunItem<'a>> {
        match self {
            Self::Materialized { entries, pos } => {
                let item = entries.get(*pos)?;
                *pos += 1;
                Some(PeekedRunItem {
                    key: item.key,
                    commit_ts: item.commit_ts,
                    is_tombstone: item.is_tombstone,
                    data_batch_idx: item.data_batch_idx,
                    row_idx: item.row_idx,
                })
            }
            Self::Chunks {
                chunks,
                chunk_idx,
                read_ts_raw,
                bounds,
            } => {
                while *chunk_idx < chunks.len() {
                    let chunk = &mut chunks[*chunk_idx];
                    while chunk.row_pos < chunk.row_end {
                        let r = chunk.row_pos;
                        chunk.row_pos += 1;
                        let ts = chunk.ts_source.get(r);
                        if ts > *read_ts_raw {
                            continue;
                        }
                        let key = chunk.pk_col.value_bytes(r);
                        if let Some(b) = bounds
                            && !b.contains(key)
                        {
                            continue;
                        }
                        let is_tomb =
                            chunk.is_delete_only || chunk.tombstones.is_some_and(|flags| flags[r]);
                        return Some(PeekedRunItem {
                            key,
                            commit_ts: ts,
                            is_tombstone: is_tomb,
                            data_batch_idx: chunk.data_batch_idx,
                            row_idx: r,
                        });
                    }
                    *chunk_idx += 1;
                }
                None
            }
        }
    }
}

struct MergeRun<'a> {
    priority: SourcePriority,
    source_group: usize,
    cursor: RunCursor<'a>,
}

struct RunHeapItem<'a> {
    key: &'a [u8],
    commit_ts: u64,
    priority: SourcePriority,
    is_tombstone: bool,
    source_group: usize,
    run_idx: usize,
    data_batch_idx: usize,
    row_idx: usize,
}

impl Ord for RunHeapItem<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key
            .cmp(other.key)
            .then_with(|| other.commit_ts.cmp(&self.commit_ts))
            .then_with(|| self.priority.cmp(&other.priority))
            .then_with(|| self.source_group.cmp(&other.source_group))
            .then_with(|| other.is_tombstone.cmp(&self.is_tombstone))
            .then_with(|| self.run_idx.cmp(&other.run_idx))
    }
}

impl PartialOrd for RunHeapItem<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RunHeapItem<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RunHeapItem<'_> {}

// ─── `Snapshot::gather_first_per_prefix` Implementation ─────────────────────

pub(crate) async fn gather_first_per_prefix<FS, E>(
    snapshot: &TxSnapshot,
    db: &DbInner<FS, E>,
    ranges: &[(Vec<u8>, Vec<u8>)],
    filter: Option<&Expr>,
    projection: Option<SchemaRef>,
) -> Result<RecordBatch, DBError>
where
    FS: crate::manifest::ManifestFs<E>,
    E: Executor + Timer + Clone + 'static,
    <FS as fusio::fs::Fs>::File: fusio::durability::FileCommit,
{
    let key_schema = db.extractor().key_schema();
    if key_schema.fields().len() != 1 || key_schema.field(0).data_type() != &DataType::Binary {
        return Err(DBError::UnsupportedPredicate {
            reason: "gather_first_per_prefix requires a single-column Binary primary key"
                .to_string(),
        });
    }
    if let Some(f) = filter
        && let Some(col) = find_bloom_filter_column(f)
    {
        return Err(DBError::UnsupportedPredicate {
            reason: format!("bloom filter predicates are not supported yet (column '{col}')"),
        });
    }

    let current_schema = db.current_schema();
    let result_schema = projection.unwrap_or_else(|| Arc::clone(&current_schema));
    let scan_schema = projection_with_predicate(&current_schema, &result_schema, filter)?;
    if ranges.is_empty() {
        return Ok(RecordBatch::new_empty(result_schema));
    }

    // Compute overall [min_lo, max_hi) envelope across non-empty intervals.
    let mut min_lo: Option<&[u8]> = None;
    let mut max_hi: Option<&[u8]> = None;
    let mut non_empty_count = 0usize;
    let mut ranges_monotonic = true;
    let mut prev_hi: Option<&[u8]> = None;

    for (lo, hi) in ranges {
        if lo >= hi {
            continue;
        }
        if let Some(p_hi) = prev_hi
            && lo.as_slice() < p_hi
        {
            ranges_monotonic = false;
        }
        prev_hi = Some(hi.as_slice());
        min_lo = Some(match min_lo {
            Some(cur) if cur <= lo.as_slice() => cur,
            _ => lo.as_slice(),
        });
        max_hi = Some(match max_hi {
            Some(cur) if cur >= hi.as_slice() => cur,
            _ => hi.as_slice(),
        });
        non_empty_count += 1;
    }

    let (Some(min_lo_bytes), Some(max_hi_bytes)) = (min_lo, max_hi) else {
        return Ok(RecordBatch::new_empty(result_schema));
    };

    let key_field = &key_schema.fields()[0];
    let pk_col_name = key_field.name().as_str();
    let (exec_scan_schema, pk_idx_in_exec) = build_exec_scan_schema(&scan_schema, key_field);
    let col_map = build_column_index_map(&exec_scan_schema);
    let result_proj_indices = if exec_scan_schema.as_ref() == result_schema.as_ref() {
        None
    } else {
        Some(schema_projection_indices(
            &exec_scan_schema,
            &result_schema,
        )?)
    };

    let read_ts = snapshot.read_timestamp();
    let read_ts_raw = read_ts.get();
    let env_min_key = KeyOwned::from(min_lo_bytes);
    let env_max_key = KeyOwned::from(max_hi_bytes);

    let overlaps_envelope = |min_k: &KeyOwned, max_k: &KeyOwned| -> bool {
        max_k >= &env_min_key && min_k < &env_max_key
    };

    // Prune SSTs against `[min_lo, max_hi)` and `read_ts` before doing any async metadata/IO work.
    let any_sst_overlaps = snapshot
        .table_snapshot()
        .latest_version
        .as_ref()
        .map(|v| v.ssts())
        .unwrap_or(&[])
        .iter()
        .flatten()
        .any(|entry| {
            if let Some(min_ts) = entry.stats().and_then(|s| s.min_commit_ts)
                && min_ts > read_ts
            {
                return false;
            }
            if let Some(stats) = entry.stats()
                && let (Some(min_k), Some(max_k)) = (stats.min_key.as_ref(), stats.max_key.as_ref())
            {
                return overlaps_envelope(min_k, max_k);
            }
            true
        });

    let sst_runs = if any_sst_overlaps {
        let sst_pred = if non_empty_count <= 32 {
            let clauses: Vec<Expr> = ranges
                .iter()
                .filter(|(lo, hi)| lo < hi)
                .map(|(lo, hi)| {
                    Expr::and(vec![
                        Expr::gt_eq(pk_col_name, ScalarValue::Binary(Some(lo.clone()))),
                        Expr::lt(pk_col_name, ScalarValue::Binary(Some(hi.clone()))),
                    ])
                })
                .collect();
            if clauses.len() == 1 {
                clauses.into_iter().next().unwrap_or(Expr::True)
            } else {
                Expr::or(clauses)
            }
        } else {
            Expr::and(vec![
                Expr::gt_eq(
                    pk_col_name,
                    ScalarValue::Binary(Some(min_lo_bytes.to_vec())),
                ),
                Expr::lt(
                    pk_col_name,
                    ScalarValue::Binary(Some(max_hi_bytes.to_vec())),
                ),
            ])
        };

        let sst_plan = snapshot
            .plan_scan(db, &sst_pred, Some(&exec_scan_schema), None)
            .await?;
        db.collect_sst_vectorized_runs(&sst_plan, &exec_scan_schema)
            .await?
    } else {
        Vec::new()
    };

    let skip_inmem = snapshot.read_view().skip_inmem();
    let sv = snapshot.super_version();
    let immutables: Vec<Arc<ImmutableSegment>> = if skip_inmem {
        Vec::new()
    } else {
        sv.immutables()
            .iter()
            .filter(|seg| {
                if seg.entry_count() == 0 {
                    return false;
                }
                if let Some((min_ts, _)) = seg.commit_ts_bounds()
                    && min_ts > read_ts
                {
                    return false;
                }
                if let (Some(min_k), Some(max_k)) = (seg.min_key(), seg.max_key()) {
                    return overlaps_envelope(&min_k, &max_k);
                }
                true
            })
            .cloned()
            .collect()
    };

    let mem_ref = sv.mem();
    let has_mutable = !skip_inmem
        && mem_ref.row_count() > 0
        && mem_ref
            .commit_ts_bounds()
            .is_none_or(|(min_ts, _)| min_ts <= read_ts)
        && {
            let (min_k, max_k) = mem_ref.key_bounds();
            match (min_k.as_ref(), max_k.as_ref()) {
                (Some(lo), Some(hi)) => overlaps_envelope(lo, hi),
                _ => true,
            }
        };

    if !has_mutable && immutables.is_empty() && sst_runs.is_empty() {
        return Ok(RecordBatch::new_empty(result_schema));
    }

    // Build adapted pool for Immutable + SST batches upfront; DynMem slots are adapted lazily.
    let mut pool_batches: Vec<RecordBatch> = Vec::new();
    let mut delete_batches: Vec<RecordBatch> = Vec::new();

    struct ImmSeekDesc {
        seg_idx: usize,
        pool_idx: Option<usize>,
        del_info: Option<(usize, usize, UInt64Array)>,
    }
    let mut imm_descs = Vec::with_capacity(immutables.len());
    for (seg_idx, seg) in immutables.iter().enumerate() {
        let pool_idx = if seg.storage().num_rows() > 0 {
            let adapted = adapt_record_batch_to_schema(seg.storage(), &exec_scan_schema)?;
            let idx = pool_batches.len();
            pool_batches.push(adapted);
            Some(idx)
        } else {
            None
        };
        let del_info = if !seg.delete_sidecar().is_empty() {
            let del_rb = seg
                .delete_sidecar()
                .to_record_batch()
                .map_err(KeyExtractError::Arrow)?;
            let del_pk_idx =
                find_matching_field_index(del_rb.schema().as_ref(), key_field.as_ref())
                    .ok_or_else(|| {
                        DBError::Key(KeyExtractError::NoSuchField {
                            name: pk_col_name.to_string(),
                        })
                    })?;
            let ts_col = del_rb
                .column_by_name(crate::mvcc::MVCC_COMMIT_COL)
                .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
                .cloned()
                .ok_or_else(|| {
                    DBError::Key(KeyExtractError::NoSuchField {
                        name: crate::mvcc::MVCC_COMMIT_COL.to_string(),
                    })
                })?;
            let idx = delete_batches.len();
            delete_batches.push(del_rb);
            Some((idx, del_pk_idx, ts_col))
        } else {
            None
        };
        imm_descs.push(ImmSeekDesc {
            seg_idx,
            pool_idx,
            del_info,
        });
    }

    struct SstSeekDesc {
        data_chunks: Vec<(usize, UInt64Array)>,
        del_chunks: Vec<(usize, usize, UInt64Array)>,
    }
    let mut sst_descs = Vec::with_capacity(sst_runs.len());
    for run in sst_runs {
        let mut data_chunks = Vec::with_capacity(run.data_batches.len());
        for (adapted_b, ts_col) in run.data_batches {
            let idx = pool_batches.len();
            pool_batches.push(adapted_b);
            data_chunks.push((idx, ts_col));
        }
        let mut del_chunks = Vec::with_capacity(run.delete_batches.len());
        for (del_b, ts_col) in run.delete_batches {
            let del_pk_idx = find_matching_field_index(del_b.schema().as_ref(), key_field.as_ref())
                .ok_or_else(|| {
                    DBError::Key(KeyExtractError::NoSuchField {
                        name: pk_col_name.to_string(),
                    })
                })?;
            let idx = delete_batches.len();
            delete_batches.push(del_b);
            del_chunks.push((idx, del_pk_idx, ts_col));
        }
        sst_descs.push(SstSeekDesc {
            data_chunks,
            del_chunks,
        });
    }

    let mem_guard = has_mutable.then(|| mem_ref.read());
    let mut dyn_slot_to_pool: HashMap<usize, usize> = HashMap::new();
    let mut winner_locs: Vec<(usize, usize)> = Vec::with_capacity(non_empty_count);

    // Build seekable cursors over Immutable + SST chunks (indices into `pool_batches` /
    // `delete_batches` so `pool_batches` can still grow when lazily adapting `DynMem` slots!).
    let mut seek_sources: Vec<SeekableSource<'_>> = Vec::new();
    let mut next_group = 1usize;
    for desc in &imm_descs {
        let group = next_group;
        next_group += 1;
        let seg = &immutables[desc.seg_idx];
        if let Some((del_b_idx, del_pk_idx, ref ts_col)) = desc.del_info {
            seek_sources.push(SeekableSource::new(
                SourcePriority::Immutable,
                group,
                vec![SeekChunk {
                    is_delete_only: true,
                    batch_idx: del_b_idx,
                    pk_col_idx: del_pk_idx,
                    ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                    tombstones: None,
                    num_rows: delete_batches[del_b_idx].num_rows(),
                }],
            ));
        }
        if let Some(p_idx) = desc.pool_idx {
            let mvcc = seg.mvcc_columns();
            seek_sources.push(SeekableSource::new(
                SourcePriority::Immutable,
                group,
                vec![SeekChunk {
                    is_delete_only: false,
                    batch_idx: p_idx,
                    pk_col_idx: pk_idx_in_exec,
                    ts_source: TsSource::Timestamps(mvcc.commit_ts.as_slice()),
                    tombstones: Some(mvcc.tombstone.as_slice()),
                    num_rows: pool_batches[p_idx].num_rows(),
                }],
            ));
        }
    }
    for desc in &sst_descs {
        let group = next_group;
        next_group += 1;
        if !desc.del_chunks.is_empty() {
            let chunks = desc
                .del_chunks
                .iter()
                .map(|(del_b_idx, del_pk_idx, ts_col)| SeekChunk {
                    is_delete_only: true,
                    batch_idx: *del_b_idx,
                    pk_col_idx: *del_pk_idx,
                    ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                    tombstones: None,
                    num_rows: delete_batches[*del_b_idx].num_rows(),
                })
                .collect();
            seek_sources.push(SeekableSource::new(SourcePriority::Sstable, group, chunks));
        }
        if !desc.data_chunks.is_empty() {
            let chunks = desc
                .data_chunks
                .iter()
                .map(|(p_idx, ts_col)| SeekChunk {
                    is_delete_only: false,
                    batch_idx: *p_idx,
                    pk_col_idx: pk_idx_in_exec,
                    ts_source: TsSource::UInt64(ts_col.values().as_ref()),
                    tombstones: None,
                    num_rows: pool_batches[*p_idx].num_rows(),
                })
                .collect();
            seek_sources.push(SeekableSource::new(SourcePriority::Sstable, group, chunks));
        }
    }

    let mut min_key_buf: Vec<u8> = Vec::with_capacity(64);

    for (lo, hi) in ranges {
        if lo >= hi {
            continue;
        }
        let lo_slice = lo.as_slice();
        let hi_slice = hi.as_slice();

        let mut dyn_iter = mem_guard
            .as_ref()
            .map(|g| g.range_binary_visible(lo_slice, hi_slice, read_ts));
        let mut dyn_peek = dyn_iter.as_mut().and_then(Iterator::next);

        if !ranges_monotonic {
            for src in &mut seek_sources {
                src.reset();
            }
        }
        for src in &mut seek_sources {
            src.seek_range(
                lo_slice,
                hi_slice,
                read_ts_raw,
                &pool_batches,
                &delete_batches,
            );
        }

        loop {
            // 1. Identify lowest `_pk` across `dyn_peek` and all `seek_sources`.
            let mut has_candidate = false;
            if let Some(ref dp) = dyn_peek
                && let Some(kb) = dp.key.as_bytes()
            {
                min_key_buf.clear();
                min_key_buf.extend_from_slice(kb);
                has_candidate = true;
            }
            for src in &seek_sources {
                if let Some(kb) = src.peek_key(&pool_batches, &delete_batches)
                    && (!has_candidate || kb < min_key_buf.as_slice())
                {
                    min_key_buf.clear();
                    min_key_buf.extend_from_slice(kb);
                    has_candidate = true;
                }
            }
            if !has_candidate {
                break;
            }

            // 2. Reconcile MVCC winner for `min_key_buf` across all sources sitting on
            // `min_key_buf`.
            // Tuple: `(commit_ts, Reverse(priority), Reverse(group), is_tombstone, CandidateRow)`
            enum WinnerLoc {
                Tombstone,
                DynSlot(usize, usize),
                Pool(usize, usize),
            }
            let mut best_rank: Option<(u64, Reverse<SourcePriority>, Reverse<usize>, bool)> = None;
            let mut best_loc = WinnerLoc::Tombstone;

            if let Some(ref dp) = dyn_peek
                && dp.key.as_bytes() == Some(min_key_buf.as_slice())
            {
                let is_tomb = dp.row_loc.is_none();
                best_rank = Some((
                    dp.commit_ts.get(),
                    Reverse(SourcePriority::Mutable),
                    Reverse(0),
                    is_tomb,
                ));
                best_loc = match dp.row_loc {
                    Some((slot_idx, r_idx)) => WinnerLoc::DynSlot(slot_idx, r_idx),
                    None => WinnerLoc::Tombstone,
                };
                dyn_peek = dyn_iter.as_mut().and_then(Iterator::next);
            }

            for src in &mut seek_sources {
                while let Some(item) =
                    src.peek_if_key_eq(min_key_buf.as_slice(), &pool_batches, &delete_batches)
                {
                    let rank = (
                        item.commit_ts,
                        Reverse(src.priority),
                        Reverse(src.group),
                        item.is_tombstone,
                    );
                    if best_rank.is_none_or(|cur| rank > cur) {
                        best_rank = Some(rank);
                        best_loc = if item.is_tombstone {
                            WinnerLoc::Tombstone
                        } else {
                            WinnerLoc::Pool(item.batch_idx, item.row_idx)
                        };
                    }
                    src.advance(hi_slice, read_ts_raw, &pool_batches, &delete_batches);
                }
            }

            let (pool_idx, row_idx) = match best_loc {
                WinnerLoc::Tombstone => continue,
                WinnerLoc::Pool(p_idx, r_idx) => (p_idx, r_idx),
                WinnerLoc::DynSlot(slot_idx, r_idx) => {
                    let p_idx = if let Some(&cached) = dyn_slot_to_pool.get(&slot_idx) {
                        cached
                    } else {
                        let guard = mem_guard.as_ref().ok_or_else(|| {
                            DBError::Key(KeyExtractError::Arrow(ArrowError::ComputeError(
                                "missing DynMem guard".to_string(),
                            )))
                        })?;
                        let raw_b = guard.batch_storage(slot_idx).ok_or_else(|| {
                            DBError::Key(KeyExtractError::Arrow(ArrowError::ComputeError(
                                "uninitialized DynMem batch slot".to_string(),
                            )))
                        })?;
                        let adapted = adapt_record_batch_to_schema(raw_b, &exec_scan_schema)?;
                        let idx = pool_batches.len();
                        pool_batches.push(adapted);
                        dyn_slot_to_pool.insert(slot_idx, idx);
                        idx
                    };
                    (p_idx, r_idx)
                }
            };

            if let Some(f) = filter
                && !eval_row_filter_fast(f, &pool_batches[pool_idx], row_idx, &col_map)?
            {
                continue;
            }

            winner_locs.push((pool_idx, row_idx));
            break;
        }
    }

    drop(mem_guard);

    if winner_locs.is_empty() {
        return Ok(RecordBatch::new_empty(result_schema));
    }

    let projected_pool: Vec<RecordBatch> = pool_batches
        .iter()
        .map(|b| project_batch_by_indices(b, result_proj_indices.as_deref(), &result_schema))
        .collect::<Result<Vec<_>, _>>()
        .map_err(KeyExtractError::Arrow)?;

    interleave_batches_to_schema(&result_schema, &projected_pool, &winner_locs)
        .map_err(|e| DBError::Key(KeyExtractError::Arrow(e)))
}

struct SeekChunk<'a> {
    is_delete_only: bool,
    batch_idx: usize,
    pk_col_idx: usize,
    ts_source: TsSource<'a>,
    tombstones: Option<&'a [bool]>,
    num_rows: usize,
}

#[derive(Clone, Copy)]
struct SeekPeek {
    commit_ts: u64,
    is_tombstone: bool,
    batch_idx: usize,
    row_idx: usize,
}

struct SeekableSource<'a> {
    priority: SourcePriority,
    group: usize,
    chunks: Vec<SeekChunk<'a>>,
    chunk_floor: usize,
    row_floor: usize,
    active_chunk: usize,
    active_row: usize,
    peeked: Option<SeekPeek>,
}

impl<'a> SeekableSource<'a> {
    fn new(priority: SourcePriority, group: usize, chunks: Vec<SeekChunk<'a>>) -> Self {
        Self {
            priority,
            group,
            chunks,
            chunk_floor: 0,
            row_floor: 0,
            active_chunk: 0,
            active_row: 0,
            peeked: None,
        }
    }

    fn reset(&mut self) {
        self.chunk_floor = 0;
        self.row_floor = 0;
        self.peeked = None;
    }

    #[inline]
    fn chunk_pk_col<'b>(
        chunk: &SeekChunk<'_>,
        pool_batches: &'b [RecordBatch],
        delete_batches: &'b [RecordBatch],
    ) -> Option<ByteKeyColumn<'b>> {
        let b = if chunk.is_delete_only {
            &delete_batches[chunk.batch_idx]
        } else {
            &pool_batches[chunk.batch_idx]
        };
        ByteKeyColumn::from_array(b.column(chunk.pk_col_idx).as_ref())
    }

    fn seek_range(
        &mut self,
        lo: &[u8],
        hi: &[u8],
        read_ts_raw: u64,
        pool_batches: &[RecordBatch],
        delete_batches: &[RecordBatch],
    ) {
        self.peeked = None;
        while self.chunk_floor < self.chunks.len() {
            let chunk = &self.chunks[self.chunk_floor];
            if chunk.num_rows == 0 {
                self.chunk_floor += 1;
                self.row_floor = 0;
                continue;
            }
            let Some(pk_col) = Self::chunk_pk_col(chunk, pool_batches, delete_batches) else {
                return;
            };
            if pk_col.value_bytes(chunk.num_rows - 1) < lo {
                self.chunk_floor += 1;
                self.row_floor = 0;
                continue;
            }
            let start_row = find_first_ge(&pk_col, self.row_floor, chunk.num_rows, lo);
            self.row_floor = start_row;
            self.active_chunk = self.chunk_floor;
            self.active_row = start_row;
            self.advance(hi, read_ts_raw, pool_batches, delete_batches);
            return;
        }
    }

    fn advance(
        &mut self,
        hi: &[u8],
        read_ts_raw: u64,
        pool_batches: &[RecordBatch],
        delete_batches: &[RecordBatch],
    ) {
        self.peeked = None;
        while self.active_chunk < self.chunks.len() {
            let chunk = &self.chunks[self.active_chunk];
            let Some(pk_col) = Self::chunk_pk_col(chunk, pool_batches, delete_batches) else {
                return;
            };
            while self.active_row < chunk.num_rows {
                let r = self.active_row;
                let kb = pk_col.value_bytes(r);
                if kb >= hi {
                    // Record floor so next monotonic range starts right here!
                    self.chunk_floor = self.active_chunk;
                    self.row_floor = r;
                    return;
                }
                self.active_row += 1;
                let ts = chunk.ts_source.get(r);
                if ts > read_ts_raw {
                    continue;
                }
                let is_tomb =
                    chunk.is_delete_only || chunk.tombstones.is_some_and(|flags| flags[r]);
                self.peeked = Some(SeekPeek {
                    commit_ts: ts,
                    is_tombstone: is_tomb,
                    batch_idx: chunk.batch_idx,
                    row_idx: r,
                });
                return;
            }
            self.active_chunk += 1;
            self.active_row = 0;
            self.chunk_floor = self.active_chunk;
            self.row_floor = 0;
        }
    }

    #[inline]
    fn peek_key<'b>(
        &self,
        pool_batches: &'b [RecordBatch],
        delete_batches: &'b [RecordBatch],
    ) -> Option<&'b [u8]> {
        let peek = self.peeked?;
        let chunk = &self.chunks[self.active_chunk];
        let pk_col = Self::chunk_pk_col(chunk, pool_batches, delete_batches)?;
        Some(pk_col.value_bytes(peek.row_idx))
    }

    #[inline]
    fn peek_if_key_eq(
        &self,
        target_key: &[u8],
        pool_batches: &[RecordBatch],
        delete_batches: &[RecordBatch],
    ) -> Option<SeekPeek> {
        let peek = self.peeked?;
        let chunk = &self.chunks[self.active_chunk];
        let pk_col = Self::chunk_pk_col(chunk, pool_batches, delete_batches)?;
        (pk_col.value_bytes(peek.row_idx) == target_key).then_some(peek)
    }
}

#[cfg(all(test, feature = "tokio"))]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        Array, BinaryArray, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use arrow_select::concat::concat_batches;
    use fusio::executor::tokio::TokioExecutor;
    use futures::TryStreamExt;
    use tempfile::TempDir;

    use crate::db::{DB, DbBuilder, Expr, ScalarValue};

    fn normalize_batches(schema: &Arc<Schema>, batches: &[RecordBatch]) -> RecordBatch {
        if batches.is_empty() {
            RecordBatch::new_empty(Arc::clone(schema))
        } else {
            concat_batches(schema, batches).expect("concat batches")
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn vectorized_collect_matches_stream_across_mem_immutable_sst_updates_deletes_and_filters()
     {
        let dir = TempDir::new().expect("tempdir");
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int64, true),
            Field::new("score", DataType::Float64, true),
            Field::new("tag", DataType::Utf8, true),
            Field::new("active", DataType::Boolean, false),
        ]));

        let db: DB<fusio::disk::LocalFs, TokioExecutor> =
            DbBuilder::from_schema_key_name(Arc::clone(&base_schema), "id")
                .expect("builder")
                .on_disk(dir.path().to_string_lossy().to_string())
                .expect("on_disk")
                .open_with_executor(Arc::new(TokioExecutor::default()))
                .await
                .expect("open db");

        // 1. Single-version DynMem fast path (unsorted + sorted batches, replaces == 0).
        let b1 = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(StringArray::from(vec!["k03", "k01", "k05"])),
                Arc::new(Int64Array::from(vec![Some(30), Some(10), None])),
                Arc::new(Float64Array::from(vec![Some(3.5), Some(1.5), Some(5.0)])),
                Arc::new(StringArray::from(vec![
                    Some("alpha"),
                    Some("beta"),
                    Some("alphabet"),
                ])),
                Arc::new(BooleanArray::from(vec![true, true, false])),
            ],
        )
        .expect("b1");
        let b2 = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(StringArray::from(vec!["k04", "k02"])),
                Arc::new(Int64Array::from(vec![Some(40), Some(20)])),
                Arc::new(Float64Array::from(vec![None, Some(2.0)])),
                Arc::new(StringArray::from(vec![None, Some("alpha_two")])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        )
        .expect("b2");
        db.ingest(b1).await.expect("ingest b1");
        db.ingest(b2).await.expect("ingest b2");

        let proj_no_pk = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int64, true),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let fast_vec = db
            .scan()
            .filter(Expr::gt_eq("v", ScalarValue::Int64(Some(20))))
            .projection(Arc::clone(&proj_no_pk))
            .limit(2)
            .collect()
            .await
            .expect("fast collect");
        let fast_stream: Vec<RecordBatch> = db
            .scan()
            .filter(Expr::gt_eq("v", ScalarValue::Int64(Some(20))))
            .projection(Arc::clone(&proj_no_pk))
            .limit(2)
            .stream()
            .await
            .expect("fast stream")
            .try_collect()
            .await
            .expect("fast stream collect");
        assert_eq!(
            normalize_batches(&proj_no_pk, &fast_vec),
            normalize_batches(&proj_no_pk, &fast_stream)
        );

        // 2. Seal & flush current state to L0 SST.
        db.inner()
            .seal_mutable_to_immutable_for_test()
            .expect("seal for sst");
        db.inner()
            .flush_immutables_for_test(1)
            .await
            .expect("flush sst");

        // 3. Insert updates + deletes and seal into an ImmutableMemTable.
        let b_imm = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(StringArray::from(vec!["k02", "k03", "k06"])),
                Arc::new(Int64Array::from(vec![Some(200), Some(0), Some(60)])),
                Arc::new(Float64Array::from(vec![Some(20.0), Some(0.0), Some(6.0)])),
                Arc::new(StringArray::from(vec![
                    Some("imm"),
                    Some("del"),
                    Some("six"),
                ])),
                Arc::new(BooleanArray::from(vec![true, false, true])),
            ],
        )
        .expect("b_imm");
        db.ingest_with_tombstones(b_imm, vec![false, true, false])
            .await
            .expect("ingest imm");
        db.inner()
            .seal_mutable_to_immutable_for_test()
            .expect("seal imm");

        // 4. Evolve schema with a new nullable column and write updates + deletes in DynMem.
        let evolved_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("v", DataType::Int64, true),
            Field::new("score", DataType::Float64, true),
            Field::new("tag", DataType::Utf8, true),
            Field::new("active", DataType::Boolean, false),
            Field::new("extra", DataType::Utf8, true),
        ]));
        db.evolve_schema(Arc::clone(&evolved_schema), 1)
            .await
            .expect("evolve schema");

        let b_dyn = RecordBatch::try_new(
            Arc::clone(&evolved_schema),
            vec![
                Arc::new(StringArray::from(vec!["k01", "k06", "k07"])),
                Arc::new(Int64Array::from(vec![Some(101), Some(0), Some(70)])),
                Arc::new(Float64Array::from(vec![Some(10.1), Some(0.0), Some(7.5)])),
                Arc::new(StringArray::from(vec![
                    Some("alpha_v2"),
                    Some("gone"),
                    Some("seven"),
                ])),
                Arc::new(BooleanArray::from(vec![true, false, true])),
                Arc::new(StringArray::from(vec![Some("e1"), None, Some("e7")])),
            ],
        )
        .expect("b_dyn");
        db.ingest_with_tombstones(b_dyn, vec![false, true, false])
            .await
            .expect("ingest dyn");

        let predicates = vec![
            Expr::True,
            Expr::False,
            Expr::eq("id", ScalarValue::Utf8(Some("k02".to_string()))),
            Expr::between(
                "id",
                ScalarValue::Utf8(Some("k01".to_string())),
                ScalarValue::Utf8(Some("k05".to_string())),
                true,
            ),
            Expr::not(Expr::gt("v", ScalarValue::Int64(Some(50)))),
            Expr::in_list(
                "id",
                vec![
                    ScalarValue::Utf8(Some("k01".to_string())),
                    ScalarValue::Utf8(Some("k04".to_string())),
                    ScalarValue::Utf8(None),
                ],
            ),
            Expr::starts_with("tag", "alpha"),
            Expr::is_null("extra"),
            Expr::is_not_null("extra"),
            Expr::or(vec![
                Expr::and(vec![
                    Expr::eq("active", ScalarValue::Boolean(Some(true))),
                    Expr::gt("score", ScalarValue::Int64(Some(5))),
                ]),
                Expr::is_null("v"),
            ]),
        ];

        let proj_subset = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int64, true),
            Field::new("extra", DataType::Utf8, true),
        ]));

        for pred in predicates {
            for limit in [None, Some(0), Some(1), Some(3), Some(50)] {
                for proj in [None, Some(Arc::clone(&proj_subset))] {
                    let target_schema = proj.clone().unwrap_or_else(|| Arc::clone(&evolved_schema));

                    let mut b_vec = db.scan().filter(pred.clone());
                    let mut b_str = db.scan().filter(pred.clone());
                    if let Some(ref p) = proj {
                        b_vec = b_vec.projection(Arc::clone(p));
                        b_str = b_str.projection(Arc::clone(p));
                    }
                    if let Some(l) = limit {
                        b_vec = b_vec.limit(l);
                        b_str = b_str.limit(l);
                    }

                    let got_vec = b_vec.collect().await.expect("vectorized collect");
                    let got_str: Vec<RecordBatch> = b_str
                        .stream()
                        .await
                        .expect("stream")
                        .try_collect()
                        .await
                        .expect("stream collect");

                    assert_eq!(
                        normalize_batches(&target_schema, &got_vec),
                        normalize_batches(&target_schema, &got_str),
                        "mismatch for pred={pred:?}, limit={limit:?}, proj={}",
                        proj.is_some()
                    );
                }
            }
        }
    }

    fn encode_test_mvcc_pk(entity_num: u32, seq: u32) -> Vec<u8> {
        let mut pk = Vec::with_capacity(13);
        pk.extend_from_slice(&entity_num.to_be_bytes());
        pk.push(0x00);
        pk.extend_from_slice(&(u64::MAX - u64::from(seq)).to_be_bytes());
        pk
    }

    fn encode_test_prefix_bounds(entity_num: u32) -> (Vec<u8>, Vec<u8>) {
        let mut lo = Vec::with_capacity(5);
        lo.extend_from_slice(&entity_num.to_be_bytes());
        lo.push(0x00);
        let mut hi = Vec::with_capacity(5);
        hi.extend_from_slice(&entity_num.to_be_bytes());
        hi.push(0x01);
        (lo, hi)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gather_first_per_prefix_spans_dynmem_immutable_and_sst_with_purged_filter_and_evolution()
     {
        let dir = TempDir::new().expect("tempdir");
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("_pk", DataType::Binary, false),
            Field::new("entity_num", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("purged", DataType::Boolean, false),
        ]));

        let db: DB<fusio::disk::LocalFs, TokioExecutor> =
            DbBuilder::from_schema_key_name(Arc::clone(&base_schema), "_pk")
                .expect("builder")
                .on_disk(dir.path().to_string_lossy().to_string())
                .expect("on_disk")
                .open_with_executor(Arc::new(TokioExecutor::default()))
                .await
                .expect("open db");

        // Layer 1 (SST): entity 1 @ seq 1, entity 2 @ seq 1 & seq 2 (both live in SST).
        let sst_batch = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(BinaryArray::from(vec![
                    encode_test_mvcc_pk(1, 1).as_slice(),
                    encode_test_mvcc_pk(2, 2).as_slice(),
                    encode_test_mvcc_pk(2, 1).as_slice(),
                ])),
                Arc::new(Int64Array::from(vec![1, 2, 2])),
                Arc::new(StringArray::from(vec![
                    "e1-v1-sst",
                    "e2-v2-sst",
                    "e2-v1-sst",
                ])),
                Arc::new(BooleanArray::from(vec![false, false, false])),
            ],
        )
        .expect("sst_batch");
        db.ingest(sst_batch).await.expect("ingest sst_batch");
        db.inner()
            .seal_mutable_to_immutable_for_test()
            .expect("seal sst");
        db.inner()
            .flush_immutables_for_test(1)
            .await
            .expect("flush sst");

        // Layer 2 (ImmutableMemTable): entity 1 @ seq 2 (live), entity 3 @ seq 1 (live).
        let imm_batch = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(BinaryArray::from(vec![
                    encode_test_mvcc_pk(1, 2).as_slice(),
                    encode_test_mvcc_pk(3, 1).as_slice(),
                ])),
                Arc::new(Int64Array::from(vec![1, 3])),
                Arc::new(StringArray::from(vec!["e1-v2-imm", "e3-v1-imm"])),
                Arc::new(BooleanArray::from(vec![false, false])),
            ],
        )
        .expect("imm_batch");
        db.ingest(imm_batch).await.expect("ingest imm_batch");
        db.inner()
            .seal_mutable_to_immutable_for_test()
            .expect("seal imm");

        // Evolve schema with nullable `note` column before writing Layer 3 (`DynMem`).
        let evolved_schema = Arc::new(Schema::new(vec![
            Field::new("_pk", DataType::Binary, false),
            Field::new("entity_num", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("purged", DataType::Boolean, false),
            Field::new("note", DataType::Utf8, true),
        ]));
        db.evolve_schema(Arc::clone(&evolved_schema), 1)
            .await
            .expect("evolve schema");

        // Layer 3 (DynMem):
        // - entity 1 @ seq 3 (`purged = true` -> must fall back to entity 1 @ seq 2 in Immutable!)
        // - entity 2 @ seq 2 overwritten with `purged = true` -> must NOT resurrect SST's stale
        //   seq 2, must fall back to entity 2 @ seq 1 in SST with `note == NULL`!
        // - entity 3 @ seq 1 deleted via Tonbo tombstone -> entity 3 yields nothing!
        // - entity 5 @ seq 1 live with `note = Some("fresh-evolved")`!
        let dyn_batch = RecordBatch::try_new(
            Arc::clone(&evolved_schema),
            vec![
                Arc::new(BinaryArray::from(vec![
                    encode_test_mvcc_pk(1, 3).as_slice(),
                    encode_test_mvcc_pk(2, 2).as_slice(),
                    encode_test_mvcc_pk(3, 1).as_slice(),
                    encode_test_mvcc_pk(5, 1).as_slice(),
                ])),
                Arc::new(Int64Array::from(vec![1, 2, 3, 5])),
                Arc::new(StringArray::from(vec![
                    "e1-v3-purged",
                    "e2-v2-purged",
                    "e3-deleted",
                    "e5-v1-dyn",
                ])),
                Arc::new(BooleanArray::from(vec![true, true, false, false])),
                Arc::new(StringArray::from(vec![
                    Some("p1"),
                    Some("p2"),
                    None,
                    Some("fresh-evolved"),
                ])),
            ],
        )
        .expect("dyn_batch");
        db.ingest_with_tombstones(dyn_batch, vec![false, false, true, false])
            .await
            .expect("ingest dyn_batch");

        let snap = db.begin_snapshot().await.expect("snapshot");
        let ranges: Vec<(Vec<u8>, Vec<u8>)> = (1_u32..=5).map(encode_test_prefix_bounds).collect();
        let proj = Arc::new(Schema::new(vec![
            Field::new("entity_num", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("note", DataType::Utf8, true),
        ]));
        let not_purged = Expr::eq("purged", ScalarValue::Boolean(Some(false)));

        let empty_res = snap
            .gather_first_per_prefix(&db, &[], Some(&not_purged), Some(Arc::clone(&proj)))
            .await
            .expect("empty gather");
        assert_eq!(empty_res.num_rows(), 0);
        assert_eq!(empty_res.schema(), proj);

        let gathered = snap
            .gather_first_per_prefix(&db, &ranges, Some(&not_purged), Some(Arc::clone(&proj)))
            .await
            .expect("gather_first_per_prefix");
        assert_eq!(gathered.num_rows(), 3);

        let nums = gathered
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("entity_num col");
        let payloads = gathered
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("payload col");
        let notes = gathered
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("note col");

        assert_eq!(nums.value(0), 1);
        assert_eq!(payloads.value(0), "e1-v2-imm");
        assert!(notes.is_null(0));

        assert_eq!(nums.value(1), 2);
        assert_eq!(payloads.value(1), "e2-v1-sst");
        assert!(notes.is_null(1));

        assert_eq!(nums.value(2), 5);
        assert_eq!(payloads.value(2), "e5-v1-dyn");
        assert_eq!(notes.value(2), "fresh-evolved");
    }
}
