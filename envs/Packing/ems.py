import itertools

import numpy as np


def compute_corners(heightmap: np.ndarray):
    """Find heightmap corners (candidate EMS anchor points) and axis borders.

    A corner is a cell where the height changes along both x and y relative
    to a neighbour. The heightmap is padded with a sentinel border (see
    compute_ems's assert) so edge cells are always detected as corners too.
    """
    hm_shape = heightmap.shape
    extend_hm = np.ones((hm_shape[0]+2, hm_shape[1]+2)) * 10000
    extend_hm[1:-1, 1:-1] = heightmap

    x_diff_hm_1 = extend_hm[:-1] - extend_hm[1:]
    x_diff_hm_1 = x_diff_hm_1[:-1, 1:-1]

    x_diff_hm_2 = extend_hm[1:] - extend_hm[:-1]
    x_diff_hm_2 = x_diff_hm_2[1:, 1:-1]

    y_diff_hm_1 = extend_hm[:, :-1] - extend_hm[:, 1:]
    y_diff_hm_1 = y_diff_hm_1[1:-1, :-1]

    y_diff_hm_2 = extend_hm[:, 1:] - extend_hm[:, :-1]
    y_diff_hm_2 = y_diff_hm_2[1:-1, 1:]

    x_diff_hms = [x_diff_hm_1 != 0, x_diff_hm_2 != 0]
    y_diff_hms = [y_diff_hm_1 != 0, y_diff_hm_2 != 0]

    corner_hm = np.zeros_like(heightmap)
    for xhm in x_diff_hms:
        for yhm in y_diff_hms:
            corner_hm += xhm * yhm

    left_bottom_hm = (x_diff_hm_1 != 0) * (y_diff_hm_1 != 0)

    left_bottom_corners = np.where(left_bottom_hm > 0)
    left_bottom_corners = np.array(left_bottom_corners).transpose()

    corners = np.where(corner_hm > 0)
    corners = np.array(corners).transpose()

    x_borders = list(np.unique(np.where(x_diff_hm_1 != 0)[0]))
    y_borders = list(np.unique(np.where(y_diff_hm_1 != 0)[0]))

    x_borders.append(hm_shape[0])
    y_borders.append(hm_shape[1])

    return corners, left_bottom_corners, x_borders, y_borders


def compute_stair_corners(heightmap, corners):
    """Corners of the "staircase" envelope formed by filling below each corner.

    Used to catch EMS candidates that sit in the step between two different
    height levels, which plain corner detection on the raw heightmap misses.
    """
    corners, _, _, _ = compute_corners(heightmap)

    stair_hm = np.zeros_like(heightmap)
    corner_heights = heightmap[corners[:, 0], corners[:, 1]]
    sort_ids = np.argsort(corner_heights)
    sort_corners = corners[sort_ids]

    for c in sort_corners:
        cx, cy = c
        h = heightmap[cx, cy]
        stair_hm[:cx+1, :cy+1] = h

    _, slb_corner, _, _ = compute_corners(stair_hm)
    return slb_corner


def compute_empty_space(
        container_h,
        corners,
        x_borders,
        y_borders,
        heightmap,
        empty_space_list,
        x_side='left-right',
        y_side='left-right',
        min_ems_width=0,
        container_id=0
    ):
    """Grow each corner into a maximal empty rectangle and append it to empty_space_list.

    An EMS is [x1, y1, z1, x2, y2, z2]: left-bottom corner, right-top corner.
    x_side/y_side control which directions ('left', 'right', or both) the
    rectangle is allowed to grow in from each corner.
    """
    def check_valid_height_layer(height_layer):
        return (height_layer <= 0).all()

    for corner in corners:
        x, y = corner
        h = heightmap[x, y]
        if h == container_h:
            continue

        h_layer = heightmap - h

        for axes in itertools.permutations(range(2), 2):
            x_small = x
            x_large = x+1

            y_small = y
            y_large = y+1

            for axis in axes:
                if axis == 0:
                    if 'left' in x_side:
                        for xb in x_borders:
                            if x_small > xb:
                                if check_valid_height_layer(h_layer[xb:x, y_small:y_large]):
                                    x_small = xb
                            else: break

                    if 'right' in x_side:
                        for xb in x_borders[::-1]:
                            if x_large < xb:
                                if check_valid_height_layer(h_layer[x:xb, y_small:y_large]):
                                    x_large = xb
                            else: break

                elif axis == 1:
                    if 'left' in y_side:
                        for yb in y_borders:
                            if y_small > yb:
                                if check_valid_height_layer(h_layer[ x_small:x_large, yb:y]):
                                    y_small = yb
                            else: break

                    if 'right' in y_side:
                        for yb in y_borders[::-1]:
                            if y_large < yb:
                                if check_valid_height_layer(h_layer[ x_small:x_large, y:yb]):
                                    y_large = yb
                            else: break

            if check_valid_height_layer(h_layer[x_small:x_large, y_small:y_large]):
                new_ems = [x_small, y_small, h, x_large, y_large, container_h]

                if (x_large - x_small <= 0) or (y_large - y_small <= 0):
                    new_ems = None

                if min_ems_width > 0:
                    if x_large - x_small < min_ems_width or y_large - y_small < min_ems_width:
                        new_ems = None

                if new_ems is not None and new_ems not in empty_space_list:
                    empty_space_list.append(new_ems)


def compute_ems(
        heightmap: np.ndarray,
        container_h: int,
        min_ems_width: int = 0,
        id_map: np.ndarray = None
    ) -> list:
    """Return all Empty Maximal Spaces on heightmap as [x1,y1,z1,x2,y2,z2] lists.

    Combines three corner sources: left-bottom corners (growing right/right),
    all corners (growing both directions), and stair corners (growing
    right/right), to catch EMS candidates plain corner detection misses.
    """
    container_h = int(container_h)
    # compute_corners() pads the heightmap border with a sentinel of 10000 to
    # detect corners; container_h must stay well below that or border cells
    # become indistinguishable from real height differences.
    assert container_h < 10000, (
        f'container_h={container_h} too close to the border sentinel (10000) '
        'used in compute_corners(); corner detection would break'
    )
    empty_max_spaces = []

    m = id_map if id_map is not None else heightmap
    corners, left_bottom_corners, x_borders, y_borders = compute_corners(m)

    compute_empty_space(
        container_h,
        left_bottom_corners,
        x_borders,
        y_borders,
        heightmap,
        empty_max_spaces,
        'right',
        'right',
        min_ems_width=min_ems_width
    )

    compute_empty_space(
        container_h,
        corners,
        x_borders,
        y_borders,
        heightmap,
        empty_max_spaces,
        'left-right',
        'left-right',
        min_ems_width=min_ems_width
    )

    stair_corners = compute_stair_corners(heightmap, corners)
    compute_empty_space(
        container_h,
        stair_corners,
        x_borders,
        y_borders,
        heightmap,
        empty_max_spaces,
        'right',
        'right',
        min_ems_width=min_ems_width
    )

    return empty_max_spaces


def add_box(heightmap, box, pos):
    """Raise heightmap's footprint under box to its resting top face (test helper)."""
    bx, by, bz = box
    px, py, _ = pos

    z = heightmap[px: px+bx, py:py+by].max()
    heightmap[px: px+bx, py:py+by] = z + bz


if __name__ == '__main__':
    length = 10
    h = np.zeros([length, length])

    add_box(h, [9, 9, 9], [0, 0, 0])
    print(h)
    all_ems = compute_ems(h, length)
    for ems in all_ems:
        print(ems)
