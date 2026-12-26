const std = @import("std");
const Matrix = @This();

const MatrixErrors = error{
    ColIndexOutOfRange,
    RowIndexOutOfRange,
    InvalidDimension,
};

matrix: []f64,
p_rows: []usize,
matrix_rows: usize,
matrix_cols: usize,
row_stride: usize, // Ensure that each row start at address multiply
raw_buff: []align(64) u8,
allocator: std.mem.Allocator,

/// Initialize matrix by allocating enough memory to hold the matrix.
pub fn init(allocator: std.mem.Allocator, row_size: usize, col_size: usize) !Matrix {
    if (row_size == 0 or col_size == 0) {
        return MatrixErrors.InvalidDimension;
    }

    // Align `cols` up to an 8-byte/element boundary:
    // 1. `+ 7` pushes non-multiples of 8 into the next bucket (e.g., 9 + 7 = 16).
    // 2. `& ~7` zeroes out the lowest 3 bits (...11111000) to floor to a multiple of 8.
    // const row_strid = ((col_size + 7) & ~@as(usize, 7));
    // Below is the readymade function for the calculation above
    const row_strid = std.mem.alignForward(usize, col_size, 8);

    // Count total number of elements for matrix with aligned columns. (actual size is possibly lower)
    const matrix_elements = try std.math.mul(usize, row_size, row_strid);

    // Calculate the size of matrix and p_rows in number of bytes
    const matrix_bytes = try std.math.mul(usize, matrix_elements, @sizeOf(f64));
    const p_rows_bytes = try std.math.mul(usize, row_size, @sizeOf(usize));

    // Calculate the total buffer size
    const total = try std.math.add(usize, matrix_bytes, p_rows_bytes);

    // Allocate buffer
    const raw_buff = try allocator.alignedAlloc(u8, .@"64", total);

    // Create raw slices of the buffer for matrix and p_rows
    const matrix_raw = raw_buff[0..matrix_bytes];
    const p_rows_raw = raw_buff[matrix_bytes..];

    // Ensure alignments. This works because @alignOf(usize) <= @alignOf(f64)
    // Why: matrix_bytes is a multiple of @sizeOf(f64) (8 bytes).
    // In Zig, a type's size is always a multiple of its alignment (@alignOf(f64) is 8),
    // so matrix_bytes is guaranteed to be aligned to @alignOf(f64).
    // Since @alignOf(usize) is 8 (on 64-bit) or 4 (on 32-bit),
    // @alignOf(usize) <= @alignOf(f64) is the exact rule that makes p_rows_raw safe!
    const p_rows_aligned: []align(@alignOf(usize)) u8 = @alignCast(p_rows_raw);

    // Create slices
    // We did not need @alignCast on matrix_raw because it starts at index 0 of a 64-byte aligned buffer.
    // We still need alignCast on p_rows_raw as it start after the matrix.
    // Even though the math ensures the alignment, alignCast is needed compile time.
    const matrix = std.mem.bytesAsSlice(f64, matrix_raw);
    const p_rows = std.mem.bytesAsSlice(usize, p_rows_aligned);

    for (0..row_size) |i| {
        p_rows[i] = i;
    }

    // Remove if it take toll on performance.
    @memset(matrix, 0.0);

    return .{
        .allocator = allocator,
        .matrix = matrix,
        .p_rows = p_rows,
        .matrix_rows = row_size,
        .matrix_cols = col_size,
        .row_stride = row_strid,
        .raw_buff = raw_buff,
    };
}

pub fn deinit(self: *Matrix) void {
    self.allocator.free(self.raw_buff);
}

/// Get a cell value in the matrix.
pub fn get(self: *const Matrix, row: usize, col: usize) !f64 {
    const index = try self.indexOf(row, col);
    return self.matrix[index];
}

/// Set a cell value in the matrix.
pub fn set(self: *Matrix, row: usize, col: usize, val: f64) !void {
    const index = try self.indexOf(row, col);
    self.matrix[index] = val;
}

/// Index of a matrix cell.
fn indexOf(self: *const Matrix, row: usize, col: usize) !usize {
    if (row >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (col >= self.matrix_cols) {
        return MatrixErrors.ColIndexOutOfRange;
    }
    return self.p_rows[row] * self.row_stride + col;
}

/// Get a row by row index based on zero.
fn getRow(self: *Matrix, row: usize) ![]f64 {
    if (row >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }

    const start = self.p_rows[row] * self.row_stride;

    return self.matrix[start..][0..self.matrix_cols];
}

/// swap two rows.
pub fn swapRows(self: *Matrix, row1: usize, row2: usize) !void {
    if (row1 >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (row2 >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (row1 == row2) {
        return;
    }

    std.mem.swap(usize, &self.p_rows[row1], &self.p_rows[row2]);
}

/// scale a row.
fn scaleRow(row: []f64, factor: f64) void {
    for (row) |*val| {
        val.* *= factor;
        if (isNearlyZero(val.*)) val.* = 0.0;
    }
}

/// To reduce the noise, any value less than 1e-9 is considered a zero value.
fn isNearlyZero(val: f64) bool {
    const EPSILON = 1e-9;
    if (@abs(val) < EPSILON) {
        return true;
    }
    return false;
}

/// Below function I kept it for the education purpose
/// Hard swap will not change the row index. That is intentional.
fn hardSwapRows(self: *Matrix, row1: usize, row2: usize) !void {
    if (row1 >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (row2 >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (row1 == row2) {
        return;
    }

    const offset_r1 = row1 * self.row_stride;
    const offset_r2 = row2 * self.row_stride;
    const r1 = self.matrix[offset_r1..][0..self.row_stride];
    const r2 = self.matrix[offset_r2..][0..self.row_stride];

    const vec_len = std.simd.suggestVectorLength(f64) orelse 1;
    var i: usize = 0;
    // Vector of type f64.
    const VecF64 = @Vector(vec_len, f64);

    while (i + vec_len <= self.row_stride) : (i += vec_len) {
        const ptr_r1: *align(@alignOf(VecF64)) VecF64 = @ptrCast(@alignCast(r1[i..][0..vec_len]));
        const ptr_r2: *align(@alignOf(VecF64)) VecF64 = @ptrCast(@alignCast(r2[i..][0..vec_len]));

        std.mem.swap(VecF64, ptr_r1, ptr_r2);
    }
}

test "test get and set matrix element value" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 5);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.ColIndexOutOfRange, matrix.set(2, 5, 20.0));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.set(5, 2, 20.0));

    try matrix.set(0, 0, 10.0);
    try std.testing.expectError(MatrixErrors.ColIndexOutOfRange, matrix.get(0, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.get(5, 0));

    const val = try matrix.get(0, 0);

    try std.testing.expectEqual(10, val);
}

test "test hardSwapRows in square matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 5);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(5, 10));

    for (0..25) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 10;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 5, valOrig2);
        initValue += 1;
    }
    try matrix.hardSwapRows(2, 3);

    initValue = 15;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 5, valOrig2);
        initValue += 1;
    }
}

test "test hardSwapRows tall matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 3);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(5, 10));

    for (0..15) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 6;
    for (0..3) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 3, valOrig2);
        initValue += 1;
    }
    try matrix.hardSwapRows(2, 3);

    initValue = 9;
    for (0..3) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 3, valOrig2);
        initValue += 1;
    }
}

test "test hardSwapRows wide matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 10);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.hardSwapRows(5, 11));

    for (0..50) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 20;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 10, valOrig2);
        initValue += 1;
    }
    try matrix.hardSwapRows(2, 3);

    initValue = 30;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 10, valOrig2);
        initValue += 1;
    }
}

test "test swapRows in square matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 5);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(5, 10));

    for (0..25) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 10;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 5, valOrig2);
        initValue += 1;
    }
    try matrix.swapRows(2, 3);

    initValue = 15;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 5, valOrig2);
        initValue += 1;
    }
}

test "test swapRows tall matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 3);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(5, 10));

    for (0..15) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 6;
    for (0..3) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 3, valOrig2);
        initValue += 1;
    }
    try matrix.swapRows(2, 3);

    initValue = 9;
    for (0..3) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 3, valOrig2);
        initValue += 1;
    }
}

test "test swapRows wide matrix" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 5, 10);
    defer matrix.deinit();

    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(10, 5));
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.swapRows(5, 11));

    for (0..50) |i| {
        try matrix.set(@divTrunc(i, matrix.matrix_cols), @rem(i, matrix.matrix_cols), @floatFromInt(i));
    }

    var initValue: f64 = 20;
    for (0..10) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 10, valOrig2);
        initValue += 1;
    }
    try matrix.swapRows(2, 3);

    initValue = 30;
    for (0..10) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 10, valOrig2);
        initValue += 1;
    }
}

test "getRow test" {
    const allocator = std.testing.allocator;
    var matrix = try Matrix.init(allocator, 3, 3);
    defer matrix.deinit();

    for (0..9) |i| {
        try matrix.set(i / matrix.matrix_cols, i % matrix.matrix_cols, @floatFromInt(i));
    }
    try std.testing.expectError(MatrixErrors.RowIndexOutOfRange, matrix.getRow(3));

    const row = try matrix.getRow(1);
    try std.testing.expectEqualSlices(f64, &.{ 3.0, 4.0, 5.0 }, row);
}

test "scaleRow test" {
    var row = [_]f64{ 3.0, 4.0, 5.0 };
    scaleRow(&row, 2.0);

    try std.testing.expectEqualSlices(f64, &.{ 6.0, 8.0, 10.0 }, &row);
}

test "isNearlyZero test" {
    try std.testing.expect(!isNearlyZero(3.0));
    try std.testing.expect(isNearlyZero(1e-10));
    try std.testing.expect(!isNearlyZero(1e-9));
    try std.testing.expect(!isNearlyZero(1e-8));
}

test "scaleRow with isNearlyZero test" {
    var row = [_]f64{
        1.0e-5,
        -5.0e-5,
        2.0e-4,
        0.0,
    };

    scaleRow(&row, 1.0e-5);

    const expect = [_]f64{ 0.0, 0.0, 2.0e-9, 0.0 };

    try std.testing.expectEqualSlices(f64, &expect, &row);
}
