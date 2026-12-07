const std = @import("std");
const Matrix = @This();

const MatrixErrors = error{
    ColIndexOutOfRange,
    RowIndexOutOfRange,
    InvalidDimension,
};

matrix: []f64,
matrix_rows: usize,
matrix_cols: usize,
allocator: std.mem.Allocator,

pub fn init(allocator: std.mem.Allocator, row_size: usize, col_size: usize) !Matrix {
    if (row_size == 0 or col_size == 0) {
        return MatrixErrors.InvalidDimension;
    }
    const matrix = try allocator.alloc(f64, row_size * col_size);
    @memset(matrix, 0.0);
    return .{
        .allocator = allocator,
        .matrix = matrix,
        .matrix_rows = row_size,
        .matrix_cols = col_size,
    };
}

pub fn deinit(self: *Matrix) void {
    self.allocator.free(self.matrix);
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
    return row * self.matrix_cols + col;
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
