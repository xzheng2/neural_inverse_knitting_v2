# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Standalone pure-TensorFlow 2 implementation of sparse_image_warp.

This module provides a drop-in replacement for
``tfa.image.sparse_image_warp`` that depends only on core TensorFlow 2
ops (no tensorflow_addons dependency).

It bundles three components that were originally spread across
tensorflow_addons:
  1. interpolate_spline   -- polyharmonic spline interpolation
  2. dense_image_warp     -- bilinear interpolation driven by a flow field
  3. sparse_image_warp    -- the main entry point that ties them together
"""

import tensorflow as tf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_EPSILON = 1e-10


# ===========================================================================
# Polyharmonic spline interpolation
# ===========================================================================

def _cross_squared_distance_matrix(x, y):
    """Pairwise squared distance between rows of *x* and rows of *y*.

    Args:
        x: ``[batch_size, n, d]`` float ``Tensor``.
        y: ``[batch_size, m, d]`` float ``Tensor``.

    Returns:
        ``[batch_size, n, m]`` float ``Tensor`` of squared distances.
    """
    x_norm_sq = tf.reduce_sum(tf.square(x), 2)
    y_norm_sq = tf.reduce_sum(tf.square(y), 2)

    x_norm_sq = tf.expand_dims(x_norm_sq, 2)
    y_norm_sq = tf.expand_dims(y_norm_sq, 1)

    x_y_transpose = tf.matmul(x, y, adjoint_b=True)

    squared_dists = x_norm_sq - 2 * x_y_transpose + y_norm_sq
    return squared_dists


def _pairwise_squared_distance_matrix(x):
    """Pairwise squared distance among the rows of a single (batch) matrix.

    Args:
        x: ``[batch_size, n, d]`` float ``Tensor``.

    Returns:
        ``[batch_size, n, n]`` float ``Tensor`` of squared distances.
    """
    x_x_transpose = tf.matmul(x, x, adjoint_b=True)
    x_norm_sq = tf.linalg.diag_part(x_x_transpose)
    x_norm_sq_tile = tf.expand_dims(x_norm_sq, 2)

    squared_dists = (
        x_norm_sq_tile
        - 2 * x_x_transpose
        + tf.transpose(x_norm_sq_tile, [0, 2, 1])
    )
    return squared_dists


def _phi(r, order):
    """Coordinate-wise nonlinearity (radial basis function kernel).

    See https://en.wikipedia.org/wiki/Polyharmonic_spline

    Args:
        r: Squared-distance tensor.
        order: Interpolation order.

    Returns:
        ``phi_k`` evaluated coordinate-wise on ``r``.
    """
    with tf.name_scope("phi"):
        if order == 1:
            r = tf.maximum(r, _EPSILON)
            return tf.sqrt(r)
        elif order == 2:
            return 0.5 * r * tf.math.log(tf.maximum(r, _EPSILON))
        elif order == 4:
            return 0.5 * tf.square(r) * tf.math.log(tf.maximum(r, _EPSILON))
        elif order % 2 == 0:
            r = tf.maximum(r, _EPSILON)
            return 0.5 * tf.pow(r, 0.5 * order) * tf.math.log(r)
        else:
            r = tf.maximum(r, _EPSILON)
            return tf.pow(r, 0.5 * order)


def _solve_interpolation(train_points, train_values, order, regularization_weight):
    r"""Solve for polyharmonic interpolation coefficients.

    Args:
        train_points: ``[b, n, d]`` interpolation centres.
        train_values: ``[b, n, k]`` function values at the centres.
        order: Order of the interpolation.
        regularization_weight: Smoothness regularisation weight.

    Returns:
        w: ``[b, n, k]`` weights on each interpolation centre.
        v: ``[b, d+1, k]`` weights for the linear (+ bias) term.
    """
    b, n, _ = tf.unstack(tf.shape(train_points), num=3)

    d = train_points.shape[-1]
    if d is None:
        raise ValueError(
            "The dimensionality of the input points (d) must be "
            "statically-inferrable."
        )

    k = train_values.shape[-1]
    if k is None:
        raise ValueError(
            "The dimensionality of the output values (k) must be "
            "statically-inferrable."
        )

    c = train_points
    f = train_values

    with tf.name_scope("construct_linear_system"):
        matrix_a = _phi(_pairwise_squared_distance_matrix(c), order)  # [b, n, n]
        if regularization_weight > 0:
            batch_identity_matrix = tf.expand_dims(tf.eye(n, dtype=c.dtype), 0)
            matrix_a += regularization_weight * batch_identity_matrix

        ones = tf.ones_like(c[..., :1], dtype=c.dtype)
        matrix_b = tf.concat([c, ones], 2)  # [b, n, d + 1]

        # [b, n + d + 1, n]
        left_block = tf.concat(
            [matrix_a, tf.transpose(matrix_b, [0, 2, 1])], 1
        )

        num_b_cols = matrix_b.get_shape()[2]  # d + 1
        lhs_zeros = tf.zeros([b, num_b_cols, num_b_cols], train_points.dtype)
        right_block = tf.concat([matrix_b, lhs_zeros], 1)  # [b, n + d + 1, d + 1]
        lhs = tf.concat([left_block, right_block], 2)  # [b, n + d + 1, n + d + 1]

        rhs_zeros = tf.zeros([b, d + 1, k], train_points.dtype)
        rhs = tf.concat([f, rhs_zeros], 1)  # [b, n + d + 1, k]

    with tf.name_scope("solve_linear_system"):
        w_v = tf.linalg.solve(lhs, rhs)
        w = w_v[:, :n, :]
        v = w_v[:, n:, :]

    return w, v


def _apply_interpolation(query_points, train_points, w, v, order):
    """Evaluate the polyharmonic interpolant at *query_points*.

    Args:
        query_points: ``[b, m, d]`` locations to evaluate at.
        train_points: ``[b, n, d]`` interpolation centres.
        w: ``[b, n, k]`` RBF weights.
        v: ``[b, d+1, k]`` linear-term weights.
        order: Interpolation order.

    Returns:
        ``[b, m, k]`` interpolated values.
    """
    pairwise_dists = _cross_squared_distance_matrix(query_points, train_points)
    phi_pairwise_dists = _phi(pairwise_dists, order)

    rbf_term = tf.matmul(phi_pairwise_dists, w)

    query_points_pad = tf.concat(
        [query_points, tf.ones_like(query_points[..., :1], train_points.dtype)], 2
    )
    linear_term = tf.matmul(query_points_pad, v)

    return rbf_term + linear_term


def interpolate_spline(
    train_points,
    train_values,
    query_points,
    order,
    regularization_weight=0.0,
    name="interpolate_spline",
):
    r"""Interpolate signal using polyharmonic interpolation.

    The interpolant has the form

    .. math::
        f(x) = \sum_{i=1}^{n} w_i \phi(\|x - c_i\|) + v^T x + b

    Args:
        train_points: ``[batch_size, n, d]`` float ``Tensor``.
        train_values: ``[batch_size, n, k]`` float ``Tensor``.
        query_points: ``[batch_size, m, d]`` float ``Tensor``.
        order: Polynomial order used by the spline interpolation (1, 2, 3, ...).
        regularization_weight: Weight on the smoothness regulariser.
        name: Name scope for the ops.

    Returns:
        ``[batch_size, m, k]`` float ``Tensor`` of interpolated values.
    """
    with tf.name_scope(name or "interpolate_spline"):
        train_points = tf.convert_to_tensor(train_points)
        train_values = tf.convert_to_tensor(train_values)
        query_points = tf.convert_to_tensor(query_points)

        with tf.name_scope("solve"):
            w, v = _solve_interpolation(
                train_points, train_values, order, regularization_weight
            )

        with tf.name_scope("predict"):
            query_values = _apply_interpolation(
                query_points, train_points, w, v, order
            )

    return query_values


# ===========================================================================
# Bilinear interpolation helpers
# ===========================================================================

def _interpolate_bilinear(grid, query_points, indexing="ij", name=None):
    """Bilinear interpolation on a grid (similar to MATLAB ``interp2``).

    Args:
        grid: ``[batch, height, width, channels]`` float ``Tensor``.
        query_points: ``[batch, N, 2]`` float ``Tensor``.
        indexing: ``'ij'`` (row, col) or ``'xy'`` (Cartesian).
        name: Optional name scope.

    Returns:
        ``[batch, N, channels]`` float ``Tensor`` of interpolated values.
    """
    if indexing != "ij" and indexing != "xy":
        raise ValueError("Indexing mode must be 'ij' or 'xy'")

    grid = tf.convert_to_tensor(grid)
    query_points = tf.convert_to_tensor(query_points)

    with tf.name_scope(name or "interpolate_bilinear"):
        grid_shape = tf.shape(grid)
        query_shape = tf.shape(query_points)

        batch_size = grid_shape[0]
        height = grid_shape[1]
        width = grid_shape[2]
        channels = grid_shape[3]

        num_queries = query_shape[1]

        query_type = query_points.dtype
        grid_type = grid.dtype

        alphas = []
        floors = []
        ceils = []
        index_order = [0, 1] if indexing == "ij" else [1, 0]
        unstacked_query_points = tf.unstack(query_points, axis=2, num=2)

        for i, dim in enumerate(index_order):
            with tf.name_scope("dim-" + str(dim)):
                queries = unstacked_query_points[dim]

                size_in_indexing_dimension = grid_shape[i + 1]

                max_floor = tf.cast(size_in_indexing_dimension - 2, query_type)
                min_floor = tf.constant(0.0, dtype=query_type)
                floor = tf.math.minimum(
                    tf.math.maximum(min_floor, tf.math.floor(queries)), max_floor
                )
                int_floor = tf.cast(floor, tf.dtypes.int32)
                floors.append(int_floor)
                ceil = int_floor + 1
                ceils.append(ceil)

                alpha = tf.cast(queries - floor, grid_type)
                min_alpha = tf.constant(0.0, dtype=grid_type)
                max_alpha = tf.constant(1.0, dtype=grid_type)
                alpha = tf.math.minimum(
                    tf.math.maximum(min_alpha, alpha), max_alpha
                )

                alpha = tf.expand_dims(alpha, 2)
                alphas.append(alpha)

            flattened_grid = tf.reshape(
                grid, [batch_size * height * width, channels]
            )
            batch_offsets = tf.reshape(
                tf.range(batch_size) * height * width, [batch_size, 1]
            )

        def gather(y_coords, x_coords, name):
            with tf.name_scope("gather-" + name):
                linear_coordinates = (
                    batch_offsets + y_coords * width + x_coords
                )
                gathered_values = tf.gather(flattened_grid, linear_coordinates)
                return tf.reshape(
                    gathered_values, [batch_size, num_queries, channels]
                )

        top_left = gather(floors[0], floors[1], "top_left")
        top_right = gather(floors[0], ceils[1], "top_right")
        bottom_left = gather(ceils[0], floors[1], "bottom_left")
        bottom_right = gather(ceils[0], ceils[1], "bottom_right")

        with tf.name_scope("interpolate"):
            interp_top = alphas[1] * (top_right - top_left) + top_left
            interp_bottom = alphas[1] * (bottom_right - bottom_left) + bottom_left
            interp = alphas[0] * (interp_bottom - interp_top) + interp_top

        return interp


# ===========================================================================
# Dense image warp
# ===========================================================================

def _get_dim(x, idx):
    """Return a static dimension when available, otherwise dynamic."""
    if x.shape.ndims is None:
        return tf.shape(x)[idx]
    return x.shape[idx] or tf.shape(x)[idx]


def dense_image_warp(image, flow, name=None):
    """Warp an image using a per-pixel flow field.

    The pixel value at ``output[b, j, i, c]`` is taken from
    ``image[b, j - flow[b, j, i, 0], i - flow[b, j, i, 1], c]``
    using bilinear interpolation.

    Args:
        image: ``[batch, height, width, channels]`` float ``Tensor``.
        flow:  ``[batch, height, width, 2]`` float ``Tensor``.
        name: Optional name scope.

    Returns:
        ``[batch, height, width, channels]`` warped image with same dtype
        as *image*.
    """
    with tf.name_scope(name or "dense_image_warp"):
        image = tf.convert_to_tensor(image)
        flow = tf.convert_to_tensor(flow)
        batch_size = _get_dim(image, 0)
        height = _get_dim(image, 1)
        width = _get_dim(image, 2)
        channels = _get_dim(image, 3)

        grid_x, grid_y = tf.meshgrid(tf.range(width), tf.range(height))
        stacked_grid = tf.cast(tf.stack([grid_y, grid_x], axis=2), flow.dtype)
        batched_grid = tf.expand_dims(stacked_grid, axis=0)
        query_points_on_grid = batched_grid - flow
        query_points_flattened = tf.reshape(
            query_points_on_grid, [batch_size, height * width, 2]
        )

        interpolated = _interpolate_bilinear(image, query_points_flattened)
        interpolated = tf.reshape(
            interpolated, [batch_size, height, width, channels]
        )
        return interpolated


# ===========================================================================
# Image dimension helpers (replaces tfa.image.utils)
# ===========================================================================

def _get_ndims(image):
    return image.get_shape().ndims or tf.rank(image)


def _to_4d_image(image):
    """Convert a 2-D / 3-D / 4-D image tensor to 4-D."""
    ndims = image.get_shape().ndims
    if ndims is None:
        # Fully-dynamic rank path
        shape = tf.shape(image)
        original_rank = tf.rank(image)
        left_pad = tf.cast(tf.less_equal(original_rank, 3), dtype=tf.int32)
        right_pad = tf.cast(tf.equal(original_rank, 2), dtype=tf.int32)
        new_shape = tf.concat(
            [
                tf.ones(shape=left_pad, dtype=tf.int32),
                shape,
                tf.ones(shape=right_pad, dtype=tf.int32),
            ],
            axis=0,
        )
        return tf.reshape(image, new_shape)
    elif ndims == 2:
        return image[None, :, :, None]
    elif ndims == 3:
        return image[None, :, :, :]
    else:
        return image


def _from_4d_image(image, original_ndims):
    """Squeeze a 4-D image back to its original rank."""
    if isinstance(original_ndims, tf.Tensor):
        # Dynamic rank
        shape = tf.shape(image)
        begin = tf.cast(tf.less_equal(original_ndims, 3), dtype=tf.int32)
        end = 4 - tf.cast(tf.equal(original_ndims, 2), dtype=tf.int32)
        new_shape = shape[begin:end]
        return tf.reshape(image, new_shape)
    elif original_ndims == 2:
        return tf.squeeze(image, [0, 3])
    elif original_ndims == 3:
        return tf.squeeze(image, [0])
    else:
        return image


# ===========================================================================
# Sparse image warp (main entry point)
# ===========================================================================

def _get_grid_locations(image_height, image_width):
    """Build a dense (H, W, 2) grid of (y, x) coordinates."""
    y_range = tf.linspace(0, image_height - 1, image_height)
    x_range = tf.linspace(0, image_width - 1, image_width)
    y_grid, x_grid = tf.meshgrid(y_range, x_range, indexing="ij")
    return tf.stack((y_grid, x_grid), -1)


def _expand_to_minibatch(array, batch_size):
    """Tile an array to include a new leading batch dimension."""
    batch_size = tf.expand_dims(batch_size, 0)
    array_ones = tf.ones((tf.rank(array)), dtype=tf.dtypes.int32)
    tiles = tf.concat([batch_size, array_ones], axis=0)
    return tf.tile(tf.expand_dims(array, 0), tiles)


def _get_boundary_locations(image_height, image_width, num_points_per_edge):
    """Compute evenly-spaced boundary-point indices along the image edges."""
    image_height = tf.cast(image_height, tf.float32)
    image_width = tf.cast(image_width, tf.float32)
    y_range = tf.linspace(0.0, image_height - 1, num_points_per_edge + 2)
    x_range = tf.linspace(0.0, image_width - 1, num_points_per_edge + 2)
    ys, xs = tf.meshgrid(y_range, x_range, indexing="ij")
    is_boundary = tf.logical_or(
        tf.logical_or(tf.equal(xs, 0), tf.equal(xs, image_width - 1)),
        tf.logical_or(tf.equal(ys, 0), tf.equal(ys, image_height - 1)),
    )
    return tf.stack(
        [tf.boolean_mask(ys, is_boundary), tf.boolean_mask(xs, is_boundary)],
        axis=-1,
    )


def _add_zero_flow_controls_at_boundary(
    control_point_locations,
    control_point_flows,
    image_height,
    image_width,
    boundary_points_per_edge,
):
    """Augment control points with zero-flow points on the image boundary."""
    batch_size = tf.shape(control_point_locations)[0]

    boundary_point_locations = _get_boundary_locations(
        image_height, image_width, boundary_points_per_edge
    )
    boundary_point_flows = tf.zeros(
        [tf.shape(boundary_point_locations)[0], 2]
    )

    type_to_use = control_point_locations.dtype
    boundary_point_locations = tf.cast(
        _expand_to_minibatch(boundary_point_locations, batch_size), type_to_use
    )
    boundary_point_flows = tf.cast(
        _expand_to_minibatch(boundary_point_flows, batch_size), type_to_use
    )

    merged_control_point_locations = tf.concat(
        [control_point_locations, boundary_point_locations], 1
    )
    merged_control_point_flows = tf.concat(
        [control_point_flows, boundary_point_flows], 1
    )

    return merged_control_point_locations, merged_control_point_flows


def sparse_image_warp(
    image,
    source_control_point_locations,
    dest_control_point_locations,
    interpolation_order=2,
    regularization_weight=0.0,
    num_boundary_points=0,
    name="sparse_image_warp",
):
    """Image warping using correspondences between sparse control points.

    Apply a non-linear warp to the image, where the warp is specified by the
    source and destination locations of a (potentially small) number of control
    points.  First, a polyharmonic spline (``interpolate_spline``) is used to
    interpolate the displacements between the corresponding control points to a
    dense flow field.  Then, the image is warped using that dense flow field
    (``dense_image_warp``).

    This is a drop-in replacement for ``tfa.image.sparse_image_warp`` that does
    not require ``tensorflow_addons``.

    Args:
        image: A 2-D ``[height, width]``, 3-D ``[height, width, channels]``,
            or 4-D ``[batch_size, height, width, channels]`` float ``Tensor``.
        source_control_point_locations: ``[batch_size, num_control_points, 2]``
            float ``Tensor``.
        dest_control_point_locations: ``[batch_size, num_control_points, 2]``
            float ``Tensor``.
        interpolation_order: Polynomial order for the spline interpolation
            (1, 2, 3, ...).  Default is 2 (thin-plate spline).
        regularization_weight: Weight on the smoothness regulariser.
        num_boundary_points: How many zero-flow boundary points to include at
            each image edge.

            * ``0``: no boundary points
            * ``1``: 4 corners
            * ``2``: 4 corners + 1 midpoint per edge (8 total)
            * ``n``: 4 corners + (n-1) along each edge
        name: Optional name scope.

    Returns:
        warped_image: A float ``Tensor`` with the same shape and dtype as
            *image*.
        flow_field: ``[batch_size, height, width, 2]`` dense flow field.
    """
    image = tf.convert_to_tensor(image)
    original_ndims = _get_ndims(image)
    image = _to_4d_image(image)

    source_control_point_locations = tf.convert_to_tensor(
        source_control_point_locations
    )
    dest_control_point_locations = tf.convert_to_tensor(
        dest_control_point_locations
    )

    control_point_flows = (
        dest_control_point_locations - source_control_point_locations
    )

    clamp_boundaries = num_boundary_points > 0
    boundary_points_per_edge = num_boundary_points - 1

    with tf.name_scope(name or "sparse_image_warp"):
        image_shape = tf.shape(image)
        batch_size = image_shape[0]
        image_height = image_shape[1]
        image_width = image_shape[2]

        # Dense grid where the interpolant will be evaluated.
        grid_locations = _get_grid_locations(image_height, image_width)

        flattened_grid_locations = tf.reshape(
            grid_locations, [image_height * image_width, 2]
        )

        flattened_grid_locations = tf.cast(
            _expand_to_minibatch(flattened_grid_locations, batch_size),
            image.dtype,
        )

        if clamp_boundaries:
            (
                dest_control_point_locations,
                control_point_flows,
            ) = _add_zero_flow_controls_at_boundary(
                dest_control_point_locations,
                control_point_flows,
                image_height,
                image_width,
                boundary_points_per_edge,
            )

        flattened_flows = interpolate_spline(
            dest_control_point_locations,
            control_point_flows,
            flattened_grid_locations,
            interpolation_order,
            regularization_weight,
        )

        dense_flows = tf.reshape(
            flattened_flows, [batch_size, image_height, image_width, 2]
        )

        warped_image = dense_image_warp(image, dense_flows)

        return _from_4d_image(warped_image, original_ndims), dense_flows
