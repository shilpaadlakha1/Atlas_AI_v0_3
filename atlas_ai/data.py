import numpy as np

NUM_CLASSES = 10
NUM_INPUT_CHANNELS = 6

TERRAIN_NAMES = [
    "deep_water",
    "shallow_water",
    "beach",
    "plains",
    "forest",
    "desert",
    "hills",
    "mountains",
    "snow",
    "river",
]


def smooth_noise(size, rng):
    """Create inexpensive layered geographical noise with several detail scales."""
    y, x = np.mgrid[0:size, 0:size]
    x = x / max(size - 1, 1)
    y = y / max(size - 1, 1)

    noise = np.zeros((size, size), dtype=np.float32)
    for frequency, weight in [
        (2, 0.42),
        (4, 0.27),
        (8, 0.18),
        (16, 0.13),
    ]:
        grid = rng.normal(0, 1, (frequency + 1, frequency + 1)).astype(np.float32)
        gx = x * frequency
        gy = y * frequency

        x0 = np.floor(gx).astype(np.int32)
        y0 = np.floor(gy).astype(np.int32)
        x1 = np.minimum(x0 + 1, frequency)
        y1 = np.minimum(y0 + 1, frequency)

        tx = gx - x0
        ty = gy - y0
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)

        top = grid[y0, x0] * (1.0 - tx) + grid[y0, x1] * tx
        bottom = grid[y1, x0] * (1.0 - tx) + grid[y1, x1] * tx
        noise += weight * (top * (1.0 - ty) + bottom * ty)

    noise -= float(noise.min())
    noise /= max(float(noise.max()), 1e-6)
    return noise.astype(np.float32)


def make_example(size, rng, climate=None, landmass=None):
    """Create a coherent synthetic world and explicitly labelled terrain guide."""
    if size < 16 or size % 4:
        raise ValueError("Size must be at least 16 and divisible by 4.")

    climate = float(rng.uniform(0.0, 1.0)) if climate is None else float(climate)
    landmass = float(rng.uniform(0.7, 1.3)) if landmass is None else float(landmass)

    if not 0.0 <= climate <= 1.0:
        raise ValueError("Climate must be between 0 and 1.")
    if not 0.5 <= landmass <= 1.4:
        raise ValueError("Landmass must be between 0.5 and 1.4.")

    y, x = np.mgrid[0:size, 0:size]
    x = (x - size / 2.0) / (size / 2.0)
    y = (y - size / 2.0) / (size / 2.0)

    broad = smooth_noise(size, rng)
    detail = smooth_noise(size, rng)
    moisture_noise = smooth_noise(size, rng)

    land_shape = np.full((size, size), -10.0, dtype=np.float32)

    # Vary between one broad continent and an island-rich archipelago.
    archipelago = bool(rng.random() < 0.58)
    if archipelago:
        continent_count = int(rng.integers(7, 13))
    else:
        continent_count = int(rng.integers(2, 5))

    for index in range(continent_count):
        if archipelago:
            cx = rng.uniform(-0.86, 0.86)
            cy = rng.uniform(-0.86, 0.86)
            rx = rng.uniform(0.10, 0.30) * landmass
            ry = rng.uniform(0.08, 0.28) * landmass
        else:
            cx = rng.uniform(-0.72, 0.72)
            cy = rng.uniform(-0.72, 0.72)
            rx = rng.uniform(0.28, 0.68) * landmass
            ry = rng.uniform(0.22, 0.56) * landmass

        angle = rng.uniform(0.0, 2.0 * np.pi)
        dx = x - cx
        dy = y - cy
        rotated_x = dx * np.cos(angle) + dy * np.sin(angle)
        rotated_y = -dx * np.sin(angle) + dy * np.cos(angle)
        distance = np.sqrt((rotated_x / rx) ** 2 + (rotated_y / ry) ** 2)

        coastline_waves = (
            0.10 * np.sin(5.0 * np.arctan2(dy, dx) + rng.uniform(0.0, np.pi))
            + 0.07 * np.sin(11.0 * np.arctan2(dy, dx) + rng.uniform(0.0, np.pi))
            + 0.07 * np.sin(18.0 * np.arctan2(dy, dx) + rng.uniform(0.0, np.pi))
        )

        shape = 1.0 - distance
        shape += coastline_waves
        shape += 0.10 * broad
        if index == 0 and not archipelago:
            shape += 0.05
        land_shape = np.maximum(land_shape, shape)

    land = (land_shape > 0.0).astype(np.float32)

    # A broad ridge field provides realistic mountain chains instead of random pixels.
    ridge = 1.0 - np.abs(2.0 * broad - 1.0)
    elevation = (
        0.32 * broad
        + 0.38 * detail
        + 0.30 * ridge
    ).astype(np.float32)
    elevation = np.clip(elevation, 0.0, 1.0)
    elevation *= land

    # Lakes are placed only in inland terrain and remove land from those cells.
    lake_mask = np.zeros((size, size), dtype=bool)
    lake_count = int(rng.integers(2, 5))
    for _ in range(lake_count):
        cx = rng.uniform(-0.68, 0.68)
        cy = rng.uniform(-0.68, 0.68)
        radius_x = rng.uniform(0.035, 0.11)
        radius_y = rng.uniform(0.035, 0.11)
        lake = ((x - cx) / radius_x) ** 2 + ((y - cy) / radius_y) ** 2 < 1.0
        lake_mask |= lake
    lake_mask &= land.astype(bool)
    lake_mask &= elevation < 0.72
    land[lake_mask] = 0.0

    shoreline = np.clip(land_shape * 3.0, -1.0, 1.0).astype(np.float32)

    moisture = np.clip(
        0.24
        + 0.52 * moisture_noise
        + 0.24 * broad
        - 0.20 * climate * moisture_noise,
        0.0,
        1.0,
    ).astype(np.float32)

    # Rivers start at high-elevation land and follow the local downhill gradient.
    river_mask = np.zeros((size, size), dtype=bool)
    river_count = int(rng.integers(4, 8))
    for _ in range(river_count):
        candidates = np.argwhere((land > 0.5) & (elevation > 0.52))
        if candidates.size == 0:
            candidates = np.argwhere(land > 0.5)
        if candidates.size == 0:
            continue

        weights = elevation[candidates[:, 0], candidates[:, 1]]
        weights = np.maximum(weights, 0.0)
        probabilities = weights / max(float(weights.sum()), 1e-6)
        start_index = int(rng.choice(len(candidates), p=probabilities))
        row, col = map(int, candidates[start_index])

        for _step in range(size * 2):
            river_mask[row, col] = True
            if row <= 1 or row >= size - 2 or col <= 1 or col >= size - 2:
                break
            if land[row, col] <= 0.5:
                break

            lowest_row, lowest_col = row, col
            lowest_value = elevation[row, col]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr = row + dr
                    nc = col + dc
                    if (dr == 0 and dc == 0) or land[nr, nc] <= 0.5:
                        continue
                    value = elevation[nr, nc]
                    if value < lowest_value:
                        lowest_value = value
                        lowest_row, lowest_col = nr, nc

            if lowest_row == row and lowest_col == col:
                nr = row
                nc = col
                for dc in (-1, 0, 1):
                    candidate_col = col + dc
                    if 0 <= candidate_col < size:
                        if land[nr, candidate_col] > 0.5:
                            nc = candidate_col
                # A short, varied bend prevents overly geometric rivers.
                nr = min(size - 1, max(0, row + int(rng.choice([-1, 0, 1]))))
            row, col = lowest_row, lowest_col

    climate_map = np.full((size, size), climate, dtype=np.float32)
    guide = np.stack([
        elevation,
        land,
        shoreline,
        climate_map,
        moisture,
        river_mask.astype(np.float32),
    ], axis=0).astype(np.float32)

    labels = np.zeros((size, size), dtype=np.int64)

    # Water: a graduated coastal shelf and open ocean.
    labels[(land == 0.0) & (land_shape <= -0.18)] = 0
    labels[(land == 0.0) & (land_shape > -0.18)] = 1

    # Lakes stay in the water domain.
    labels[lake_mask] = 1

    # A thin, normalized coastal strip creates detailed beaches.
    beach = (land > 0.5) & (land_shape >= 0.0) & (land_shape < 0.12)
    labels[beach] = 2

    inland_land = (land > 0.5) & (~beach)
    labels[inland_land & (elevation < 0.55)] = 3

    forest = inland_land & (moisture >= 0.46) & (elevation < 0.62)
    labels[forest] = 4

    desert = inland_land & (moisture < 0.46) & (climate > 0.32) & (elevation < 0.72)
    labels[desert] = 5

    hills = inland_land & (elevation >= 0.60) & (elevation < 0.72)
    labels[hills] = 6

    mountains = inland_land & (elevation >= 0.72) & (elevation < 0.84)
    labels[mountains] = 7

    snow_line = 0.82 - 0.12 * climate
    snow = inland_land & (elevation >= max(0.76, snow_line))
    labels[snow] = 8

    labels[river_mask & (land > 0.5)] = 9

    return guide, labels


def create_dataset(count=600, size=64, seed=1234):
    """Create a varied synthetic geographical dataset.

    The CLI still requires at least 30 examples; this helper remains usable for
    small tests and downstream integration code.
    """
    if count < 1:
        raise ValueError("Dataset must contain at least 1 example.")

    rng = np.random.default_rng(seed)
    inputs = np.empty((count, NUM_INPUT_CHANNELS, size, size), dtype=np.float32)
    targets = np.empty((count, size, size), dtype=np.int64)

    for index in range(count):
        guide, labels = make_example(size, rng)
        inputs[index] = guide
        targets[index] = labels

    return inputs, targets
