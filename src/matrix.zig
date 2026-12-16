const std = @import("std");
const Matrix = @This();

const MatrixErrors = error{
    ColIndexOutOfRange,
    RowIndexOutOfRange,
    InvalidDimension,
};

matrix: []align(64) f64,
p_rows: []usize,
matrix_rows: usize,
matrix_cols: usize,
allocator: std.mem.Allocator,

pub fn init(allocator: std.mem.Allocator, row_size: usize, col_size: usize) !Matrix {
    if (row_size == 0 or col_size == 0) {
        return MatrixErrors.InvalidDimension;
    }
    const total = try std.math.mul(usize, row_size, col_size);

    const matrix = try allocator.alignedAlloc(f64, .@"64", total);
    errdefer allocator.free(matrix);
    const p_rows = try allocator.alloc(usize, row_size);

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
    };
}

pub fn deinit(self: *Matrix) void {
    self.allocator.free(self.matrix);
    self.allocator.free(self.p_rows);
}

pub fn get(self: *const Matrix, row: usize, col: usize) !f64 {
    const index = try self.indexOf(row, col);
    return self.matrix[index];
}

pub fn set(self: *Matrix, row: usize, col: usize, val: f64) !void {
    const index = try self.indexOf(row, col);
    self.matrix[index] = val;
}

fn indexOf(self: *const Matrix, row: usize, col: usize) !usize {
    if (row >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }
    if (col >= self.matrix_cols) {
        return MatrixErrors.ColIndexOutOfRange;
    }
    return self.p_rows[row] * self.matrix_cols + col;
}

// TODO: Add test
fn getRow(self: *Matrix, row: usize) ![]f64 {
    if (row >= self.matrix_rows) {
        return MatrixErrors.RowIndexOutOfRange;
    }

    const start = self.p_rows[row] * self.matrix_cols;

    return self.matrix[start..][0..self.matrix_cols];
}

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

// Below function I kept it for the education purpose
// Hard swap will not change the row index. That is intentional.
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

    // convert f64 to an unsigned int with the exact bit width of f64
    const IntF64 = @Int(.unsigned, @bitSizeOf(f64));

    const offset_r1 = row1 * self.matrix_cols;
    const offset_r2 = row2 * self.matrix_cols;
    const r1 = self.matrix[offset_r1..][0..self.matrix_cols];
    const r2 = self.matrix[offset_r2..][0..self.matrix_cols];

    const vec_len = std.simd.suggestVectorLength(IntF64) orelse 1;
    var i: usize = 0;

    if (vec_len > 1) {
        // Vector of type f64.
        const vecF64 = @Vector(vec_len, f64);
        // Vector of type unsigned integer with the same size of f64.
        const vecIntF64 = @Vector(vec_len, IntF64);

        while (i + vec_len <= self.matrix_cols) : (i += vec_len) {
            const ptr_r1: *[vec_len]f64 = r1[i..][0..vec_len];
            const ptr_r2: *[vec_len]f64 = r2[i..][0..vec_len];

            // Load as vecF64, reinterpret bits as vecIntF64
            var vr1: vecIntF64 = @bitCast(@as(vecF64, ptr_r1.*));
            var vr2: vecIntF64 = @bitCast(@as(vecF64, ptr_r2.*));

            std.mem.swap(vecIntF64, &vr1, &vr2);

            ptr_r1.* = @as(vecF64, @bitCast(vr1));
            ptr_r2.* = @as(vecF64, @bitCast(vr2));
        }
    }

    // Scalar tail loop using @bitCast on single elements
    while (i < self.matrix_cols) : (i += 1) {
        var r1_bits: IntF64 = @bitCast(r1[i]);
        var r2_bits: IntF64 = @bitCast(r2[i]);

        std.mem.swap(IntF64, &r1_bits, &r2_bits);

        r1[i] = @bitCast(r1_bits);
        r2[i] = @bitCast(r2_bits);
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
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue + 10, valOrig2);
        initValue += 1;
    }
    try matrix.swapRows(2, 3);

    initValue = 30;
    for (0..5) |i| {
        const valOrig = try matrix.get(2, i);
        try std.testing.expectEqual(initValue, valOrig);
        const valOrig2 = try matrix.get(3, i);
        try std.testing.expectEqual(initValue - 10, valOrig2);
        initValue += 1;
    }
}
