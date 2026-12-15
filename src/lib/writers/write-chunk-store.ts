import { resolve } from 'pathe';

import { ROW_STRIDE, encodeUnit, opacityByte, type EncodedUnit } from './chunk-store-unit';
import {
    DEFAULT_SHARED_PALETTE_SIZE,
    assignSharedHarmonicsPalette,
    encodeHarmonicsPalette,
    encodeHarmonicsPaletteFromFloat32,
    fitSharedHarmonicsPalette,
    type SharedHarmonicsPalette
} from './shared-palette';
import {
    Column,
    DataTable,
    buildGroupLadder,
    convertToSpace,
    getSHBands,
    shRestNames
} from '../data-table';
import { type FileSystem, writeFile } from '../io/write';
import { quantize1d } from '../spatial';
import type { DeviceCreator } from '../types';
import { Transform, WebPCodec } from '../utils';

const CHUNK_STORE_MAGIC = 'WFCN';
const CHUNK_STORE_VERSION = 2;
const CHUNK_STORE_COMPONENTS = [
    'means_l',
    'means_u',
    'sh0',
    'quats',
    'scales',
    'shN_labels',
    'identity'
] as const;

const DEFAULT_CHUNK_STORE_LEVELS = 5;
const DEFAULT_CHUNK_STORE_LEVEL_STEP = 4;
const DEFAULT_CHUNK_STORE_UNIT_ROWS = 16384;
const DEFAULT_REST_CELL_M = 0.25;
const DEFAULT_REST_BASE = 100000;
const NONE_ID = 0xffffffff;

const BASE_COLS = [
    'x', 'y', 'z',
    'scale_0', 'scale_1', 'scale_2',
    'rot_0', 'rot_1', 'rot_2', 'rot_3',
    'opacity',
    'f_dc_0', 'f_dc_1', 'f_dc_2'
] as const;

const ALL_COLS = [...BASE_COLS, ...shRestNames] as const;
const PROVENANCE_COL = '_wf_l0_row';

type ChunkMemberTables = {
    atomsOffsets: Uint32Array;
    atomsMembers: Uint32Array;
    chunksOffsets: Uint32Array;
    chunksMembers: Uint32Array;
};

type ChunkStoreGroupPlan = {
    /** Unified group id (chunk id for chunks, restBase + k for rest cells). */
    id: number;
    /** Chunk-set id (`>= 0`) or `-1` for a rest cell. */
    chunk: number;
    /** Kept level-0 row range start in `l0Rows` (row index). */
    start: number;
    /** Kept level-0 row count (`>= 1`). */
    count: number;
    /** Pre-drop level-0 row count before E1 opacity-0 drop. */
    countBefore: number;
    /** Number of splats in this chunk's splat list (`0` for rest cells). */
    chunkBits: number;
    /** Kept level-0 centre AABB `[minX, minY, minZ]`. */
    min: [number, number, number];
    /** Kept level-0 centre AABB `[maxX, maxY, maxZ]`. */
    max: [number, number, number];
};

type ChunkStoreLevelData = {
    /** Row-major Float32Array of shape `[totalLevelRows * 59]` in group order (groups back-to-back). */
    rows: Float32Array;
    /** For levels `k >= 1`, dominant kept level-0 global row index per level-k row; `null` for level 0. */
    dominantL0: Uint32Array | null;
    /** Per-group start row in this level's `rows` array. */
    starts: Uint32Array;
    /** Per-group row count at this level. */
    counts: Uint32Array;
};

type ChunkStoreLadderSet = {
    levels: number;
    /** Row ratio between adjacent stored levels (power of two >= 2). */
    levelStep: number;
    /** Store-wide effective level-0 splat spacing in metres (`computeStoreS0`). */
    s0: number;
    restCell: number;
    restBase: number;
    shBands: number;
    /** Total rows before E1 drop. */
    rowsBefore: number;
    /** Total kept level-0 rows after E1 drop. */
    rowsL0: number;
    /** Number of groups where E1 kept only the single most-opaque byte-0 floor row. */
    floorGroups: number;
    /** Groups in canonical id order (chunks ascending, then rest cells by `(iy, ix)`). */
    groups: ChunkStoreGroupPlan[];
    /** Store order: indices into `groups` sorted by 2D Hilbert order (tie-break by `group.id`). */
    storeOrder: Uint32Array;
    /** Per kept level-0 row: global source splat id. */
    l0Source: Uint32Array;
    /** Per kept level-0 row: atom id (`NONE_ID` for rest cells). */
    l0Atom: Uint32Array;
    /** Per kept level-0 row: atom index inside its chunk's `chunks-members` span (`NONE_ID` for rest cells). */
    l0AtomPlace: Uint32Array;
    /** Per kept level-0 row: bit position inside its chunk's splat list (`-1` for rest cells). */
    l0Bit: Float64Array;
    /** Per level `0..levels-1` row tables & provenance. */
    levelData: ChunkStoreLevelData[];
};

type WriteChunkStoreOptions = {
    /** Destination directory receiving `store.json`, `index.bin`, `tables.bin`, `palette/0.webp`, and `pack.bin`. */
    outputDir: string;
    /** Store name stored in `store.json`. Default: `'chunk-store'`. */
    name?: string;
    /** Level-0 Gaussian splat table. Converted to `Transform.PLY` if not already in PLY space. */
    dataTable: DataTable;
    /** Optional global `source_splat_id` per input row (defaults to `0..numRows - 1`). */
    sourceSplatIds?: Uint32Array;
    /** Optional atom/chunk CSR tables; omit for an unchunked all-rest-cell store. */
    memberTables?: ChunkMemberTables;
    /** Number of ladder levels (default `5`). */
    levels?: number;
    /** Row ratio between adjacent ladder levels, a power of two >= 2 (default `4`). */
    levelStep?: number;
    /** Maximum rows packed into one fetchable unit (default `16384`). */
    unitRows?: number;
    /** Rest cell grid side in metres (default `0.25`). */
    restCell?: number;
    /** First rest cell group id (default `100000`, bumped past `maxChunkId` if needed). */
    restBase?: number;
    /** Drop opacity-byte-0 rows at write time keeping floor 1 row per group (E1, default `true`). */
    dropOpacityZero?: boolean;
    /** Shared harmonics palette entry count (default `65536`). */
    paletteSize?: number;
    /** Harmonics k-means iterations when fitting internally (default `10`). */
    iterations?: number;
    /** Deterministic PRNG seed for harmonics k-means (default `0`). */
    seed?: number;
    /** Optional pre-fitted shared harmonics palette (or supply `paletteCentroids` + `levelLabels`). */
    sharedPalette?: SharedHarmonicsPalette;
    /** Optional pre-fitted flat `[entries * 45]` Float32 centroids (e.g. from `palette_gpu.py`). */
    paletteCentroids?: Float32Array;
    /** Optional pre-computed per-level palette entry indices (aligned with `ladderSet.levelData[l].rows`). */
    levelLabels?: Uint16Array[];
    /** Optional GPU device creator. */
    createDevice?: DeviceCreator;
    /** Optional pre-created WebPCodec. */
    codec?: WebPCodec;
    /** Also write individual `u/<u>/<component>.webp` & `u/<u>/identity.bin` files beside `pack.bin` (default `false`). */
    writeUnitFiles?: boolean;
    /** Node worker threads encoding units (default `WILDFLOW_WEBP_WORKERS`, else `min(6, cores - 1)`); output never depends on it. */
    workers?: number;
};

type ChunkStoreSummary = {
    name: string;
    version: number;
    levels: number;
    groups: number;
    units: number;
    rowsBefore: number;
    rowsL0: number;
    floorGroups: number;
    packTotal: number;
    indexBytes: number;
    tablesBytes: number;
    paletteBytes: number;
};

type ParsedChunkStoreIndex = {
    version: number;
    levels: number;
    groups: number;
    units: number;
    components: number;
    group: {
        id: Uint32Array;
        chunk: Int32Array;
        bounds: Float32Array;
        place: Uint32Array;
    };
    unit: {
        level: Uint32Array;
        set: Uint32Array;
        rows: Uint32Array;
        means: Float32Array;
        lengths: Uint32Array;
    };
    place: (groupRow: number, level: number) => [number, number, number];
};

type ParsedChunkStoreTableSet = {
    scales: Float32Array;
    sh0: Float32Array;
    shN: Float32Array;
    entries: number;
    paletteBytes: number;
};

type DecodedUnitIdentity = {
    rows: number;
    level: number;
    chunk: Int32Array;
    atom: Uint32Array;
    source: Float64Array;
};

// 2D Hilbert curve distance of `(x, y)` on a `2^order x 2^order` grid (`order <= 16`).
const hilbert2d = (x: number, y: number, order = 16): number => {
    const mask = (1 << order) - 1;
    let px = x & mask;
    let py = y & mask;
    let d = 0;
    for (let s = 1 << (order - 1); s > 0; s >>= 1) {
        const rx = (px & s) !== 0 ? 1 : 0;
        const ry = (py & s) !== 0 ? 1 : 0;
        d += s * s * ((3 * rx) ^ ry);
        if (ry === 0) {
            if (rx === 1) {
                px = (s - 1) - (px & (s - 1));
                py = (s - 1) - (py & (s - 1));
            }
            const t = px;
            px = py;
            py = t;
        }
    }
    return d;
};

// Computes deterministic 2D Hilbert store order over group AABB centres (tie-break by `group.id`).
const computeHilbertOrder = (groups: readonly Pick<ChunkStoreGroupPlan, 'id' | 'min' | 'max'>[]): Uint32Array => {
    const n = groups.length;
    if (n === 0) return new Uint32Array(0);

    const cx = new Float64Array(n);
    const cy = new Float64Array(n);
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < n; ++i) {
        const g = groups[i];
        const x = 0.5 * (g.min[0] + g.max[0]);
        const y = 0.5 * (g.min[1] + g.max[1]);
        cx[i] = x;
        cy[i] = y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }

    const spanX = maxX - minX;
    const spanY = maxY - minY;
    const keys = new Float64Array(n);
    for (let i = 0; i < n; ++i) {
        const qx = spanX > 0 ? Math.max(0, Math.min(65535, Math.floor(((cx[i] - minX) / spanX) * 65535))) : 0;
        const qy = spanY > 0 ? Math.max(0, Math.min(65535, Math.floor(((cy[i] - minY) / spanY) * 65535))) : 0;
        keys[i] = hilbert2d(qx, qy, 16);
    }

    const order = Array.from({ length: n }, (_, i) => i);
    order.sort((a, b) => (keys[a] - keys[b]) || (groups[a].id - groups[b].id));
    return Uint32Array.from(order);
};

const writeVarint = (out: number[], value: number) => {
    if (!(value >= 0) || !Number.isInteger(value)) {
        throw new Error(`Invalid unsigned varint value: ${value}`);
    }
    let v = value;
    while (v >= 128) {
        out.push((v & 127) | 128);
        v = Math.floor(v / 128);
    }
    out.push(v);
};

const inflateRaw = async (bytes: Uint8Array): Promise<Uint8Array> => {
    const ds = new DecompressionStream('deflate-raw');
    const writer = ds.writable.getWriter();
    const payload = new Uint8Array(bytes.byteLength);
    payload.set(bytes);
    const writePromise = writer.write(payload).then(() => writer.close());
    const reader = ds.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.byteLength;
    }
    await writePromise;
    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.byteLength;
    }
    return out;
};

const extractCols59 = (plyTable: DataTable): Float32Array[] => {
    const n = plyTable.numRows;
    const shBands = getSHBands(plyTable);
    const shCount = [0, 9, 24, 45][shBands];
    const cols: Float32Array[] = new Array(ROW_STRIDE);

    for (let c = 0; c < BASE_COLS.length; ++c) {
        const col = plyTable.getColumnByName(BASE_COLS[c]);
        if (!col) {
            throw new Error(`Chunk store writer requires column '${BASE_COLS[c]}'`);
        }
        cols[c] = col.data instanceof Float32Array ? col.data : Float32Array.from(col.data);
    }

    const zeros = shCount < 45 ? new Float32Array(n) : null;
    for (let s = 0; s < 45; ++s) {
        if (s < shCount) {
            const col = plyTable.getColumnByName(shRestNames[s])!;
            cols[BASE_COLS.length + s] = col.data instanceof Float32Array ? col.data : Float32Array.from(col.data);
        } else {
            cols[BASE_COLS.length + s] = zeros!;
        }
    }

    return cols;
};

const buildSourceRowLookup = (sourceIds: Uint32Array): ((srcId: number) => number) => {
    const n = sourceIds.length;
    if (n === 0) return () => -1;

    let minId = sourceIds[0];
    let maxId = sourceIds[0];
    let contiguous = true;
    for (let i = 1; i < n; ++i) {
        const v = sourceIds[i];
        if (v < minId) minId = v;
        if (v > maxId) maxId = v;
        if (v !== sourceIds[0] + i) contiguous = false;
    }

    if (contiguous) {
        const base = sourceIds[0];
        return (srcId: number) => {
            const rel = srcId - base;
            return rel >= 0 && rel < n ? rel : -1;
        };
    }

    const span = maxId - minId + 1;
    if (span <= Math.max(n * 4, 1_000_000) && span <= 64_000_000) {
        const table = new Int32Array(span).fill(-1);
        for (let i = 0; i < n; ++i) {
            const slot = sourceIds[i] - minId;
            if (table[slot] !== -1) {
                throw new Error(`Duplicate source_splat_id ${sourceIds[i]} in input rows`);
            }
            table[slot] = i;
        }
        return (srcId: number) => {
            const slot = srcId - minId;
            return slot >= 0 && slot < span ? table[slot] : -1;
        };
    }

    const map = new Map<number, number>();
    for (let i = 0; i < n; ++i) {
        const v = sourceIds[i];
        if (map.has(v)) {
            throw new Error(`Duplicate source_splat_id ${v} in input rows`);
        }
        map.set(v, i);
    }
    return (srcId: number) => map.get(srcId) ?? -1;
};

type RawGroupRow = {
    inRow: number;
    source: number;
    atom: number;
    atomPlace: number;
    bit: number;
};

const applyE1Filter = (
    rows: RawGroupRow[],
    opacityCol: Float32Array,
    dropOpacityZero: boolean
): { kept: RawGroupRow[]; isFloor: boolean } => {
    if (!dropOpacityZero) {
        return { kept: rows, isFloor: false };
    }
    const kept: RawGroupRow[] = [];
    for (let i = 0; i < rows.length; ++i) {
        if (opacityByte(opacityCol[rows[i].inRow]) > 0) {
            kept.push(rows[i]);
        }
    }
    if (kept.length > 0) {
        return { kept, isFloor: false };
    }
    let best = 0;
    let bestOp = opacityCol[rows[0].inRow];
    for (let i = 1; i < rows.length; ++i) {
        const op = opacityCol[rows[i].inRow];
        if (op > bestOp) {
            bestOp = op;
            best = i;
        }
    }
    return { kept: [rows[best]], isFloor: true };
};

// Stage 1: partitions level-0 splats into chunks + 0.25m rest cells, applies E1 opacity-0 drop (floor 1) and
// packs kept level-0 rows in FORMAT §10 order. Its own function so the input columns and per-row records are
// collectable before laddering begins.
const partitionLevel0 = (options: {
    dataTable: DataTable;
    sourceSplatIds?: Uint32Array;
    memberTables?: ChunkMemberTables;
    restCell?: number;
    restBase?: number;
    dropOpacityZero?: boolean;
}) => {
    const plyTable = convertToSpace(options.dataTable, Transform.PLY);
    const N = plyTable.numRows;
    if (N === 0) {
        throw new Error('Chunk store requires at least one Gaussian splat');
    }

    const restCell = options.restCell ?? DEFAULT_REST_CELL_M;
    const dropOpacityZero = options.dropOpacityZero ?? true;
    const shBands = getSHBands(plyTable);
    const cols59 = extractCols59(plyTable);
    const xCol = cols59[0];
    const yCol = cols59[1];
    const zCol = cols59[2];
    const opacityCol = cols59[10];

    let sourceIds: Uint32Array;
    if (options.sourceSplatIds) {
        if (options.sourceSplatIds.length !== N) {
            throw new Error(`sourceSplatIds length (${options.sourceSplatIds.length}) != numRows (${N})`);
        }
        sourceIds = options.sourceSplatIds;
    } else {
        sourceIds = new Uint32Array(N);
        for (let i = 0; i < N; ++i) sourceIds[i] = i;
    }

    const rowAssigned = new Uint8Array(N);
    const rawGroups: {
        id: number;
        chunk: number;
        chunkBits: number;
        rows: RawGroupRow[];
    }[] = [];

    let maxChunkId = -1;
    if (options.memberTables) {
        const { atomsOffsets, atomsMembers, chunksOffsets, chunksMembers } = options.memberTables;
        if (atomsOffsets.length < 1 || chunksOffsets.length < 1) {
            throw new Error('Invalid memberTables: CSR offset arrays must have length >= 1');
        }
        const numAtoms = atomsOffsets.length - 1;
        const numChunks = chunksOffsets.length - 1;
        const atomSeen = new Uint8Array(numAtoms);
        const rowOfSource = buildSourceRowLookup(sourceIds);

        for (let c = 0; c < numChunks; ++c) {
            const cLo = chunksOffsets[c];
            const cHi = chunksOffsets[c + 1];
            const groupRows: RawGroupRow[] = [];
            let bit = 0;

            for (let m = cLo; m < cHi; ++m) {
                const a = chunksMembers[m];
                if (a >= numAtoms) {
                    throw new Error(`chunks-members[${m}] = ${a} past atom count ${numAtoms}`);
                }
                if (atomSeen[a]) {
                    throw new Error(`Atom ${a} belongs to more than one chunk`);
                }
                atomSeen[a] = 1;
                const aPlace = m - cLo;
                const aLo = atomsOffsets[a];
                const aHi = atomsOffsets[a + 1];
                for (let k = aLo; k < aHi; ++k, ++bit) {
                    const srcId = atomsMembers[k];
                    const inRow = rowOfSource(srcId);
                    if (inRow >= 0) {
                        if (rowAssigned[inRow]) {
                            throw new Error(`Source splat ${srcId} belongs to more than one group`);
                        }
                        rowAssigned[inRow] = 1;
                        groupRows.push({ inRow, source: srcId, atom: a, atomPlace: aPlace, bit });
                    }
                }
            }

            if (groupRows.length > 0) {
                rawGroups.push({ id: c, chunk: c, chunkBits: bit, rows: groupRows });
                if (c > maxChunkId) maxChunkId = c;
            }
        }
    }

    // Rest cells: every splat not owned by any chunk (or all splats when unchunked).
    const cells = new Map<string, { ix: number; iy: number; rows: RawGroupRow[] }>();
    for (let i = 0; i < N; ++i) {
        if (rowAssigned[i]) continue;
        const ix = Math.floor(xCol[i] / restCell);
        const iy = Math.floor(yCol[i] / restCell);
        const key = `${iy},${ix}`;
        let cell = cells.get(key);
        if (!cell) {
            cell = { ix, iy, rows: [] };
            cells.set(key, cell);
        }
        cell.rows.push({
            inRow: i,
            source: sourceIds[i],
            atom: NONE_ID,
            atomPlace: NONE_ID,
            bit: -1
        });
    }

    const effectiveRestBase = Math.max(options.restBase ?? DEFAULT_REST_BASE, maxChunkId + 1);
    const sortedCells = [...cells.values()].sort((a, b) => (a.iy - b.iy) || (a.ix - b.ix));
    for (let k = 0; k < sortedCells.length; ++k) {
        const cell = sortedCells[k];
        cell.rows.sort((a, b) => a.source - b.source);
        rawGroups.push({
            id: effectiveRestBase + k,
            chunk: -1,
            chunkBits: 0,
            rows: cell.rows
        });
    }

    // Apply E1 opacity-0 drop (keeping floor 1 row per group) and pack kept level-0 rows.
    const groups: ChunkStoreGroupPlan[] = [];
    const keptPerGroup: RawGroupRow[][] = [];
    let totalKeptL0 = 0;
    let floorGroups = 0;

    for (let g = 0; g < rawGroups.length; ++g) {
        const rg = rawGroups[g];
        const { kept, isFloor } = applyE1Filter(rg.rows, opacityCol, dropOpacityZero);
        if (isFloor) floorGroups++;
        const min: [number, number, number] = [Infinity, Infinity, Infinity];
        const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < kept.length; ++i) {
            const r = kept[i].inRow;
            const vx = xCol[r];
            const vy = yCol[r];
            const vz = zCol[r];
            if (vx < min[0]) min[0] = vx;
            if (vy < min[1]) min[1] = vy;
            if (vz < min[2]) min[2] = vz;
            if (vx > max[0]) max[0] = vx;
            if (vy > max[1]) max[1] = vy;
            if (vz > max[2]) max[2] = vz;
        }
        groups.push({
            id: rg.id,
            chunk: rg.chunk,
            start: totalKeptL0,
            count: kept.length,
            countBefore: rg.rows.length,
            chunkBits: rg.chunkBits,
            min,
            max
        });
        keptPerGroup.push(kept);
        totalKeptL0 += kept.length;
    }

    const l0Rows = new Float32Array(totalKeptL0 * ROW_STRIDE);
    const l0Source = new Uint32Array(totalKeptL0);
    const l0Atom = new Uint32Array(totalKeptL0);
    const l0AtomPlace = new Uint32Array(totalKeptL0);
    const l0Bit = new Float64Array(totalKeptL0);

    let cursor = 0;
    for (let g = 0; g < keptPerGroup.length; ++g) {
        const kept = keptPerGroup[g];
        for (let i = 0; i < kept.length; ++i, ++cursor) {
            const item = kept[i];
            const base = cursor * ROW_STRIDE;
            for (let c = 0; c < ROW_STRIDE; ++c) {
                l0Rows[base + c] = cols59[c][item.inRow];
            }
            l0Source[cursor] = item.source;
            l0Atom[cursor] = item.atom;
            l0AtomPlace[cursor] = item.atomPlace;
            l0Bit[cursor] = item.bit;
        }
    }

    return {
        restCell,
        restBase: effectiveRestBase,
        shBands,
        rowsBefore: N,
        rowsL0: totalKeptL0,
        floorGroups,
        groups,
        l0Rows,
        l0Source,
        l0Atom,
        l0AtomPlace,
        l0Bit
    };
};

const STORE_S0_RELIEF = 1.3;

/**
 * Store-wide effective level-0 splat spacing in metres: `sqrt(occupied XY cell area * relief / rows)`. The
 * occupied-cell footprint ignores empty water inside the store's bounds, and the relief factor stands in for
 * reef surface rising out of that footprint (nearest-neighbour spacing would read stacked splats as dense).
 *
 * @param l0Rows - Packed level-0 rows (`ROW_STRIDE` floats each, x and y first).
 * @param rowsL0 - Level-0 row count.
 * @param cellSideM - Footprint cell side in metres (the store's rest cell).
 * @returns Positive finite spacing in metres.
 */
const computeStoreS0 = (l0Rows: Float32Array, rowsL0: number, cellSideM: number): number => {
    let minX = Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < rowsL0; ++i) {
        const base = i * ROW_STRIDE;
        minX = Math.min(minX, l0Rows[base]);
        minY = Math.min(minY, l0Rows[base + 1]);
        maxY = Math.max(maxY, l0Rows[base + 1]);
    }
    // Cells keyed relative to the footprint's minimum corner: one exact integer per cell in any frame.
    const ix0 = Math.floor(minX / cellSideM);
    const iy0 = Math.floor(minY / cellSideM);
    const spanY = Math.floor(maxY / cellSideM) - iy0 + 1;
    const occupied = new Set<number>();
    for (let i = 0; i < rowsL0; ++i) {
        const base = i * ROW_STRIDE;
        const ix = Math.floor(l0Rows[base] / cellSideM) - ix0;
        const iy = Math.floor(l0Rows[base + 1] / cellSideM) - iy0;
        occupied.add(ix * spanY + iy);
    }
    const areaM2 = occupied.size * cellSideM * cellSideM * STORE_S0_RELIEF;
    return Math.sqrt(Math.max(1e-6, areaM2) / Math.max(1, rowsL0));
};

// Stage 1+2: partitions level-0 rows (`partitionLevel0`), computes Hilbert store order, and builds per-group
// ladders (`ceil(n / levelStep^l)`, floor 1) with exact `uint32` dominant level-0 row provenance.
const buildChunkStoreLadders = async (options: {
    dataTable: DataTable;
    sourceSplatIds?: Uint32Array;
    memberTables?: ChunkMemberTables;
    levels?: number;
    levelStep?: number;
    restCell?: number;
    restBase?: number;
    dropOpacityZero?: boolean;
    createDevice?: DeviceCreator;
}): Promise<ChunkStoreLadderSet> => {
    const levels = options.levels ?? DEFAULT_CHUNK_STORE_LEVELS;
    if (levels < 1) {
        throw new Error(`Chunk store requires levels >= 1, got ${levels}`);
    }
    const levelStep = options.levelStep ?? DEFAULT_CHUNK_STORE_LEVEL_STEP;
    const l0 = partitionLevel0(options);
    const { groups, l0Rows } = l0;
    const numGroups = groups.length;
    const storeOrder = computeHilbertOrder(groups);

    const levelCounts = Array.from({ length: levels }, () => new Uint32Array(numGroups));
    const levelStarts = Array.from({ length: levels }, () => new Uint32Array(numGroups));
    const perLevelGroupTables: DataTable[][] = Array.from({ length: levels }, () => new Array(numGroups));

    for (let g = 0; g < numGroups; ++g) {
        const G = groups[g];
        levelCounts[0][g] = G.count;
        levelStarts[0][g] = G.start;

        const groupCols: Column[] = ALL_COLS.map((name, c) => {
            const arr = new Float32Array(G.count);
            for (let i = 0; i < G.count; ++i) {
                arr[i] = l0Rows[(G.start + i) * ROW_STRIDE + c];
            }
            return new Column(name, arr);
        });
        const prov = new Uint32Array(G.count);
        for (let i = 0; i < G.count; ++i) prov[i] = G.start + i;
        groupCols.push(new Column(PROVENANCE_COL, prov));

        const groupTable = new DataTable(groupCols, Transform.PLY);
        const ladderTables = await buildGroupLadder(groupTable, levels, options.createDevice, levelStep);
        for (let l = 1; l < levels; ++l) {
            perLevelGroupTables[l][g] = ladderTables[l];
            levelCounts[l][g] = ladderTables[l].numRows;
        }
    }

    const levelData: ChunkStoreLevelData[] = [{
        rows: l0Rows,
        dominantL0: null,
        starts: levelStarts[0],
        counts: levelCounts[0]
    }];

    for (let l = 1; l < levels; ++l) {
        let total = 0;
        for (let g = 0; g < numGroups; ++g) {
            levelStarts[l][g] = total;
            total += levelCounts[l][g];
        }
        const rows = new Float32Array(total * ROW_STRIDE);
        const dominantL0 = new Uint32Array(total);
        for (let g = 0; g < numGroups; ++g) {
            const t = perLevelGroupTables[l][g];
            const cnt = t.numRows;
            const start = levelStarts[l][g];
            const colArrays = ALL_COLS.map(name => t.getColumnByName(name)!.data);
            const domData = t.getColumnByName(PROVENANCE_COL)!.data;
            for (let i = 0; i < cnt; ++i) {
                const dst = (start + i) * ROW_STRIDE;
                for (let c = 0; c < ROW_STRIDE; ++c) {
                    rows[dst + c] = colArrays[c][i];
                }
                dominantL0[start + i] = domData[i] >>> 0;
            }
        }
        perLevelGroupTables[l] = [];
        levelData.push({
            rows,
            dominantL0,
            starts: levelStarts[l],
            counts: levelCounts[l]
        });
    }

    return {
        levels,
        levelStep,
        s0: computeStoreS0(l0Rows, l0.rowsL0, l0.restCell),
        restCell: l0.restCell,
        restBase: l0.restBase,
        shBands: l0.shBands,
        rowsBefore: l0.rowsBefore,
        rowsL0: l0.rowsL0,
        floorGroups: l0.floorGroups,
        groups,
        storeOrder,
        l0Source: l0.l0Source,
        l0Atom: l0.l0Atom,
        l0AtomPlace: l0.l0AtomPlace,
        l0Bit: l0.l0Bit,
        levelData
    };
};

type UnitPlan = {
    level: number;
    rows: number;
    members: [number, number, number][]; // [groupIdx, offsetInUnit, count]
};

const planUnits = (
    ladderSet: ChunkStoreLadderSet,
    unitRows: number
): { units: UnitPlan[]; place: [number, number, number][][] } => {
    const { levels, groups, storeOrder, levelData } = ladderSet;
    const units: UnitPlan[] = [];
    const place: [number, number, number][][] = groups.map(() => new Array(levels));

    for (let l = levels - 1; l >= 0; --l) {
        let cur: UnitPlan | null = null;
        for (let s = 0; s < storeOrder.length; ++s) {
            const g = storeOrder[s];
            const n = levelData[l].counts[g];
            if (cur && cur.rows + n > unitRows) {
                cur = null;
            }
            if (!cur) {
                cur = { level: l, rows: 0, members: [] };
                units.push(cur);
            }
            place[g][l] = [units.length - 1, cur.rows, n];
            cur.members.push([g, cur.rows, n]);
            cur.rows += n;
            if (n >= unitRows) {
                cur = null;
            }
        }
    }

    return { units, place };
};

const identityOrderForGroupLevel = (
    ladderSet: ChunkStoreLadderSet,
    groupIdx: number,
    level: number,
    start: number,
    count: number
): Uint32Array => {
    const dom = ladderSet.levelData[level].dominantL0;
    const isChunk = ladderSet.groups[groupIdx].chunk >= 0;
    const keys = new Float64Array(count);
    for (let i = 0; i < count; ++i) {
        const z = dom ? dom[start + i] : start + i;
        keys[i] = isChunk ? ladderSet.l0Bit[z] : ladderSet.l0Source[z];
    }
    const order = Array.from({ length: count }, (_, i) => i);
    order.sort((a, b) => (keys[a] - keys[b]) || (a - b));
    return Uint32Array.from(order);
};

const appendIdentityPart = (
    ladderSet: ChunkStoreLadderSet,
    groupIdx: number,
    level: number,
    dominantL0Rows: Uint32Array,
    out: number[]
) => {
    const G = ladderSet.groups[groupIdx];
    const count = dominantL0Rows.length;

    if (G.chunk < 0) {
        // Rest cell (any level): source splat ids as varints, first absolute then deltas.
        let prev = 0;
        for (let i = 0; i < count; ++i) {
            const src = ladderSet.l0Source[dominantL0Rows[i]];
            writeVarint(out, i === 0 ? src : src - prev);
            prev = src;
        }
        return;
    }

    if (level === 0) {
        // Chunk level 0: kept-bit LSB bitset over the chunk's splat list.
        const bitBytes = new Uint8Array(Math.ceil(G.chunkBits / 8));
        for (let i = 0; i < count; ++i) {
            const bit = ladderSet.l0Bit[dominantL0Rows[i]];
            bitBytes[Math.floor(bit / 8)] |= 1 << (bit % 8);
        }
        for (let i = 0; i < bitBytes.length; ++i) {
            out.push(bitBytes[i]);
        }
        return;
    }

    // Coarse chunk level: (gap, run) varints over atom places.
    let prev = -1;
    let i = 0;
    while (i < count) {
        const atomPlace = ladderSet.l0AtomPlace[dominantL0Rows[i]];
        let j = i;
        while (j < count && ladderSet.l0AtomPlace[dominantL0Rows[j]] === atomPlace) {
            j++;
        }
        writeVarint(out, atomPlace - prev - 1);
        writeVarint(out, j - i);
        prev = atomPlace;
        i = j;
    }
};

type UnitInputs = { rows: Float32Array<ArrayBuffer>; labels: Uint32Array<ArrayBuffer>; identity: Uint8Array<ArrayBuffer> };

// Node worker threads for unit encoding: `workers`, else `WILDFLOW_WEBP_WORKERS`, else every core but one (at
// most 6, bounding the WASM heaps). Outside Node there are no worker threads, so encoding stays inline.
const resolveUnitWorkers = async (workers?: number): Promise<number> => {
    if (typeof process === 'undefined' || !process.versions?.node) return 1;
    const env = process.env.WILDFLOW_WEBP_WORKERS;
    const requested = workers ?? (env === undefined ? undefined : Number(env));
    if (requested !== undefined) {
        if (!Number.isInteger(requested) || requested < 1) {
            throw new Error(`Chunk store workers must be a positive integer, got ${workers ?? env}`);
        }
        return requested;
    }
    const os = await import('node:os');
    return Math.max(1, Math.min(6, (os.availableParallelism?.() ?? os.cpus().length) - 1));
};

// Encodes units on `workers` threads with one unit in flight per worker, so only that many units' packed
// inputs exist at once; each reply lands at its own unit index, independent of completion order.
const encodeUnitsInWorkers = async (
    count: number,
    workers: number,
    packUnit: (u: number) => UnitInputs,
    scalesCb: Float32Array,
    sh0Cb: Float32Array,
    out: EncodedUnit[]
) => {
    const { Worker } = await import('node:worker_threads');
    const url = new URL('./chunk-store-unit-worker.mjs', import.meta.url);
    const workerData = { scalesCb, sh0Cb, webpWasmUrl: WebPCodec.wasmUrl };
    // The worker bundle needs no Node flags, and inheriting the parent's can break it (`--input-type` with `-e`).
    const pool = Array.from({ length: workers }, () => new Worker(url, { workerData, execArgv: [] }));
    let next = 0;
    try {
        await Promise.all(pool.map(worker => new Promise<void>((resolveDone, reject) => {
            const feed = () => {
                if (next === count) {
                    resolveDone();
                    return;
                }
                try {
                    const u = next++;
                    const { rows, labels, identity } = packUnit(u);
                    worker.postMessage({ u, rows, labels, identity }, [rows.buffer, labels.buffer, identity.buffer]);
                } catch (err) {
                    reject(err);
                }
            };
            worker.on('message', ({ u, mins, maxs, pieces }: EncodedUnit & { u: number }) => {
                out[u] = { mins, maxs, pieces };
                feed();
            });
            worker.on('error', reject);
            worker.on('exit', code => reject(new Error(`Chunk store unit worker exited with code ${code}`)));
            feed();
        })));
    } finally {
        await Promise.all(pool.map(worker => worker.terminate()));
    }
};

const fitSharedCodebooks = (ladderSet: ChunkStoreLadderSet): { scales: Float32Array; sh0: Float32Array } => {
    let total = 0;
    for (let l = 0; l < ladderSet.levels; ++l) {
        total += ladderSet.levelData[l].rows.length / ROW_STRIDE;
    }

    const s0 = new Float32Array(total);
    const s1 = new Float32Array(total);
    const s2 = new Float32Array(total);
    const c0 = new Float32Array(total);
    const c1 = new Float32Array(total);
    const c2 = new Float32Array(total);

    let at = 0;
    for (let l = 0; l < ladderSet.levels; ++l) {
        const rows = ladderSet.levelData[l].rows;
        const count = rows.length / ROW_STRIDE;
        for (let i = 0; i < count; ++i, ++at) {
            const base = i * ROW_STRIDE;
            s0[at] = rows[base + 3];
            s1[at] = rows[base + 4];
            s2[at] = rows[base + 5];
            c0[at] = rows[base + 11];
            c1[at] = rows[base + 12];
            c2[at] = rows[base + 13];
        }
    }

    const scalesQ = quantize1d(new DataTable([new Column('scale_0', s0), new Column('scale_1', s1), new Column('scale_2', s2)]));
    const sh0Q = quantize1d(new DataTable([new Column('f_dc_0', c0), new Column('f_dc_1', c1), new Column('f_dc_2', c2)]));
    return {
        scales: Float32Array.from(scalesQ.centroids.getColumn(0).data),
        sh0: Float32Array.from(sh0Q.centroids.getColumn(0).data)
    };
};

const shTableFromRows59 = (rows: Float32Array): DataTable => {
    const n = rows.length / ROW_STRIDE;
    const cols = shRestNames.map((name, j) => {
        const arr = new Float32Array(n);
        for (let i = 0; i < n; ++i) {
            arr[i] = rows[i * ROW_STRIDE + BASE_COLS.length + j];
        }
        return new Column(name, arr);
    });
    return new DataTable(cols, Transform.PLY);
};

// Stage 4: encodes a pre-built `ChunkStoreLadderSet` + shared palette & labels into a canonical
// `WFCN` v2 Ruling `6(a)` store (`store.json`, `index.bin`, `tables.bin`, `palette/0.webp`, `pack.bin`).
const writeChunkStoreFromLadders = async (
    ladderSet: ChunkStoreLadderSet,
    options: {
        outputDir: string;
        name?: string;
        unitRows?: number;
        paletteSize?: number;
        iterations?: number;
        seed?: number;
        sharedPalette?: SharedHarmonicsPalette;
        paletteCentroids?: Float32Array;
        levelLabels?: Uint16Array[];
        createDevice?: DeviceCreator;
        codec?: WebPCodec;
        writeUnitFiles?: boolean;
        workers?: number;
    },
    fs: FileSystem
): Promise<ChunkStoreSummary> => {
    const name = options.name ?? 'chunk-store';
    const unitRows = options.unitRows ?? DEFAULT_CHUNK_STORE_UNIT_ROWS;
    const codec = options.codec ?? await WebPCodec.create();

    // 1. Resolve one shared harmonics palette + per-level labels.
    let palette: SharedHarmonicsPalette;
    if (options.sharedPalette) {
        palette = options.sharedPalette;
    } else if (options.paletteCentroids) {
        const entries = options.paletteCentroids.length / 45;
        if (!Number.isInteger(entries) || entries < 1) {
            throw new Error(`Invalid paletteCentroids length: ${options.paletteCentroids.length}`);
        }
        palette = await encodeHarmonicsPaletteFromFloat32(options.paletteCentroids, entries, 3, codec);
    } else if (ladderSet.shBands > 0) {
        const l0Sh = shTableFromRows59(ladderSet.levelData[0].rows);
        const fitted = await fitSharedHarmonicsPalette(l0Sh, {
            paletteSize: options.paletteSize ?? DEFAULT_SHARED_PALETTE_SIZE,
            iterations: options.iterations ?? 10,
            seed: options.seed ?? 0,
            createDevice: options.createDevice,
            codec
        });
        palette = fitted!;
    } else {
        // Synthesize a single zero centroid so the store always carries one valid shared palette (Gate 5).
        const zeroCols = shRestNames.map(colName => new Column(colName, new Float32Array(1)));
        palette = await encodeHarmonicsPalette(new DataTable(zeroCols), 3, codec);
    }

    let levelLabels: Uint16Array[];
    if (options.levelLabels) {
        if (options.levelLabels.length !== ladderSet.levels) {
            throw new Error(`levelLabels length (${options.levelLabels.length}) != levels (${ladderSet.levels})`);
        }
        levelLabels = options.levelLabels;
    } else if (ladderSet.shBands === 0) {
        levelLabels = ladderSet.levelData.map(ld => new Uint16Array(ld.rows.length / ROW_STRIDE));
    } else {
        levelLabels = [];
        for (let l = 0; l < ladderSet.levels; ++l) {
            const shTbl = shTableFromRows59(ladderSet.levelData[l].rows);
            const assigned = await assignSharedHarmonicsPalette(shTbl, palette, undefined, options.createDevice);
            const u16 = new Uint16Array(assigned.length);
            for (let i = 0; i < assigned.length; ++i) u16[i] = assigned[i];
            levelLabels.push(u16);
        }
    }

    // 2. Shared 1D codebooks for scales and sh0 over all levels' rows.
    const { scales: scalesCb, sh0: sh0Cb } = fitSharedCodebooks(ladderSet);

    // 3. Plan units (coarsest level first, store order inside level, whole groups only).
    const { units, place } = planUnits(ladderSet, unitRows);

    // 4. Encode every unit (6 WebP components + deflate-raw FORMAT §10 identity).
    const packUnit = (u: number): UnitInputs => {
        const { level: l, rows: n, members } = units[u];
        const ld = ladderSet.levelData[l];
        const lbl = levelLabels[l];
        const rows = new Float32Array(n * ROW_STRIDE);
        const labels = new Uint32Array(n);
        const idRaw: number[] = [];

        for (let mi = 0; mi < members.length; ++mi) {
            const [g, off, cnt] = members[mi];
            const start = ld.starts[g];
            const order = identityOrderForGroupLevel(ladderSet, g, l, start, cnt);
            const domL0 = new Uint32Array(cnt);

            for (let i = 0; i < cnt; ++i) {
                const srcRow = start + order[i];
                const srcBase = srcRow * ROW_STRIDE;
                rows.set(ld.rows.subarray(srcBase, srcBase + ROW_STRIDE), (off + i) * ROW_STRIDE);
                labels[off + i] = lbl[srcRow];
                domL0[i] = ld.dominantL0 ? ld.dominantL0[srcRow] : srcRow;
            }

            appendIdentityPart(ladderSet, g, l, domL0, idRaw);
        }
        return { rows, labels, identity: Uint8Array.from(idRaw) };
    };

    const encoded: EncodedUnit[] = new Array(units.length);
    const workers = units.length < 4 ? 1 : Math.min(units.length, await resolveUnitWorkers(options.workers));
    if (workers > 1) {
        await encodeUnitsInWorkers(units.length, workers, packUnit, scalesCb, sh0Cb, encoded);
    } else {
        for (let u = 0; u < units.length; ++u) {
            const { rows, labels, identity } = packUnit(u);
            encoded[u] = await encodeUnit(codec, rows, labels, identity, scalesCb, sh0Cb);
        }
    }

    // 5. Build index.bin (WFCN version=2, components=7).
    const numComponents = CHUNK_STORE_COMPONENTS.length;
    const numGroups = ladderSet.storeOrder.length;
    const indexBytes = 24 + numGroups * (32 + 12 * ladderSet.levels) + units.length * (36 + 4 * numComponents);
    const indexBuf = new Uint8Array(indexBytes);
    const iv = new DataView(indexBuf.buffer);
    indexBuf[0] = 0x57; // 'W'
    indexBuf[1] = 0x46; // 'F'
    indexBuf[2] = 0x43; // 'C'
    indexBuf[3] = 0x4e; // 'N'
    iv.setUint32(4, CHUNK_STORE_VERSION, true);
    iv.setUint32(8, ladderSet.levels, true);
    iv.setUint32(12, numGroups, true);
    iv.setUint32(16, units.length, true);
    iv.setUint32(20, numComponents, true);

    let o = 24;
    for (let s = 0; s < numGroups; ++s) {
        const g = ladderSet.storeOrder[s];
        const G = ladderSet.groups[g];
        iv.setUint32(o, G.id, true);
        iv.setInt32(o + 4, G.chunk, true);
        o += 8;
        for (let k = 0; k < 3; ++k, o += 4) iv.setFloat32(o, G.min[k], true);
        for (let k = 0; k < 3; ++k, o += 4) iv.setFloat32(o, G.max[k], true);
        for (let l = 0; l < ladderSet.levels; ++l) {
            const [unitIdx, rowOff, rowCnt] = place[g][l];
            iv.setUint32(o, unitIdx, true);
            iv.setUint32(o + 4, rowOff, true);
            iv.setUint32(o + 8, rowCnt, true);
            o += 12;
        }
    }

    for (let u = 0; u < units.length; ++u) {
        const rec = encoded[u];
        iv.setUint32(o, units[u].level, true);
        iv.setUint32(o + 4, 0, true);
        iv.setUint32(o + 8, units[u].rows, true);
        o += 12;
        for (let k = 0; k < 3; ++k, o += 4) iv.setFloat32(o, rec.mins[k], true);
        for (let k = 0; k < 3; ++k, o += 4) iv.setFloat32(o, rec.maxs[k], true);
        for (let c = 0; c < numComponents; ++c, o += 4) {
            iv.setUint32(o, rec.pieces[c].byteLength, true);
        }
    }
    if (o !== indexBytes) {
        throw new Error(`Internal index.bin size mismatch: wrote ${o} of ${indexBytes} bytes`);
    }

    // 6. Build tables.bin (1 shared table set: 3 x 256 Float32 + entries + paletteBytes = 3084 B).
    const tablesBytes = 4 + (256 * 3 * 4 + 8);
    const tablesBuf = new Uint8Array(tablesBytes);
    const tv = new DataView(tablesBuf.buffer);
    tv.setUint32(0, 1, true);
    let to = 4;
    for (const cb of [scalesCb, sh0Cb, palette.codebook]) {
        for (let i = 0; i < 256; ++i, to += 4) {
            tv.setFloat32(to, cb[i], true);
        }
    }
    tv.setUint32(to, palette.centroids.numRows, true);
    tv.setUint32(to + 4, palette.webp.byteLength, true);

    // 7. Write output files & stream Ruling 6(a) pack.bin (palettes first, levels coarsest->finest, unit-major, 7 components contiguous).
    const outDir = options.outputDir;
    await fs.mkdir(outDir);
    await fs.mkdir(resolve(outDir, 'palette'));

    await writeFile(fs, resolve(outDir, 'palette/0.webp'), palette.webp);
    await writeFile(fs, resolve(outDir, 'index.bin'), indexBuf);
    await writeFile(fs, resolve(outDir, 'tables.bin'), tablesBuf);

    let packTotal = 0;
    const packWriter = await fs.createWriter(resolve(outDir, 'pack.bin'));
    try {
        await packWriter.write(palette.webp);
        packTotal += palette.webp.byteLength;

        for (let l = ladderSet.levels - 1; l >= 0; --l) {
            for (let u = 0; u < units.length; ++u) {
                if (units[u].level !== l) continue;
                for (let c = 0; c < numComponents; ++c) {
                    const bytes = encoded[u].pieces[c];
                    await packWriter.write(bytes);
                    packTotal += bytes.byteLength;
                }
            }
        }
        await packWriter.close();
    } catch (err) {
        try {
            await packWriter.close();
        } catch {
            // swallow secondary close error
        }
        throw err;
    }

    if (options.writeUnitFiles) {
        await fs.mkdir(resolve(outDir, 'u'));
        for (let u = 0; u < units.length; ++u) {
            const uDir = resolve(outDir, `u/${u}`);
            await fs.mkdir(uDir);
            for (let c = 0; c < numComponents; ++c) {
                const cname = CHUNK_STORE_COMPONENTS[c];
                const ext = cname === 'identity' ? 'bin' : 'webp';
                await writeFile(fs, resolve(uDir, `${cname}.${ext}`), encoded[u].pieces[c]);
            }
        }
    }

    // 8. Write store.json manifest.
    const manifest = {
        format: 'wf-chunk-native',
        version: CHUNK_STORE_VERSION,
        name,
        order: 'hilbert',
        packLayout: 'unit-blob',
        unitRows,
        levels: ladderSet.levels,
        levelStep: ladderSet.levelStep,
        s0: ladderSet.s0,
        groups: numGroups,
        units: units.length,
        tableSets: 1,
        components: [...CHUNK_STORE_COMPONENTS],
        forms: {
            points: CHUNK_STORE_COMPONENTS.slice(0, 2),
            'points+colour': CHUNK_STORE_COMPONENTS.slice(0, 3),
            'no-harmonics': CHUNK_STORE_COMPONENTS.slice(0, 5),
            full: [...CHUNK_STORE_COMPONENTS.slice(0, 6), 'palette']
        },
        restCell: ladderSet.restCell,
        restBase: ladderSet.restBase,
        sh: { bands: palette.bands, coefficients: [0, 9, 24, 45][palette.bands] },
        sog: 2,
        packTotal,
        pack: {
            layout: 'unit-blob',
            bytes: packTotal
        }
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
    await writeFile(fs, resolve(outDir, 'store.json'), manifestBytes);

    return {
        name,
        version: CHUNK_STORE_VERSION,
        levels: ladderSet.levels,
        groups: numGroups,
        units: units.length,
        rowsBefore: ladderSet.rowsBefore,
        rowsL0: ladderSet.rowsL0,
        floorGroups: ladderSet.floorGroups,
        packTotal,
        indexBytes,
        tablesBytes,
        paletteBytes: palette.webp.byteLength
    };
};

/**
 * All-in-one chunk-native `WFCN` v2 Ruling `6(a)` writer (E1 opacity-0 drop, per-group ladders,
 * shared seeded harmonics palette, FORMAT §10 identity component, single-blob-per-unit `pack.bin`).
 *
 * @param options - Chunk-store writer options.
 * @param fs - File system receiving store outputs.
 * @returns Summary of written store counts and byte sizes.
 */
const writeChunkStore = async (options: WriteChunkStoreOptions, fs: FileSystem): Promise<ChunkStoreSummary> => {
    const ladderSet = await buildChunkStoreLadders({
        dataTable: options.dataTable,
        sourceSplatIds: options.sourceSplatIds,
        memberTables: options.memberTables,
        levels: options.levels,
        levelStep: options.levelStep,
        restCell: options.restCell,
        restBase: options.restBase,
        dropOpacityZero: options.dropOpacityZero,
        createDevice: options.createDevice
    });

    return writeChunkStoreFromLadders(ladderSet, {
        outputDir: options.outputDir,
        name: options.name,
        unitRows: options.unitRows,
        paletteSize: options.paletteSize,
        iterations: options.iterations,
        seed: options.seed,
        sharedPalette: options.sharedPalette,
        paletteCentroids: options.paletteCentroids,
        levelLabels: options.levelLabels,
        createDevice: options.createDevice,
        codec: options.codec,
        writeUnitFiles: options.writeUnitFiles,
        workers: options.workers
    }, fs);
};

// ── Binary readers & FORMAT §10 identity decoder (for round-trip proofs and tooling)

const readChunkStoreIndex = (buffer: ArrayBuffer | Uint8Array): ParsedChunkStoreIndex => {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (bytes.byteLength < 24) {
        throw new Error(`Truncated index.bin: ${bytes.byteLength} bytes`);
    }
    const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = String.fromCharCode(v.getUint8(0), v.getUint8(1), v.getUint8(2), v.getUint8(3));
    if (magic !== CHUNK_STORE_MAGIC) {
        throw new Error(`Invalid index.bin magic: '${magic}'`);
    }
    const version = v.getUint32(4, true);
    const levels = v.getUint32(8, true);
    const groups = v.getUint32(12, true);
    const units = v.getUint32(16, true);
    const components = v.getUint32(20, true);
    if (version !== CHUNK_STORE_VERSION) {
        throw new Error(`Unsupported WFCN version: ${version}`);
    }

    const id = new Uint32Array(groups);
    const chunk = new Int32Array(groups);
    const bounds = new Float32Array(groups * 6);
    const place = new Uint32Array(groups * levels * 3);
    let o = 24;
    for (let g = 0; g < groups; ++g) {
        id[g] = v.getUint32(o, true);
        chunk[g] = v.getInt32(o + 4, true);
        o += 8;
        for (let k = 0; k < 6; ++k, o += 4) bounds[g * 6 + k] = v.getFloat32(o, true);
        for (let k = 0; k < levels * 3; ++k, o += 4) place[g * levels * 3 + k] = v.getUint32(o, true);
    }

    const level = new Uint32Array(units);
    const set = new Uint32Array(units);
    const rows = new Uint32Array(units);
    const means = new Float32Array(units * 6);
    const lengths = new Uint32Array(units * components);
    for (let u = 0; u < units; ++u) {
        level[u] = v.getUint32(o, true);
        set[u] = v.getUint32(o + 4, true);
        rows[u] = v.getUint32(o + 8, true);
        o += 12;
        for (let k = 0; k < 6; ++k, o += 4) means[u * 6 + k] = v.getFloat32(o, true);
        for (let k = 0; k < components; ++k, o += 4) lengths[u * components + k] = v.getUint32(o, true);
    }

    if (o !== bytes.byteLength) {
        throw new Error(`index.bin byte length mismatch: read ${o} of ${bytes.byteLength} bytes`);
    }

    return {
        version,
        levels,
        groups,
        units,
        components,
        group: { id, chunk, bounds, place },
        unit: { level, set, rows, means, lengths },
        place: (groupRow: number, l: number): [number, number, number] => {
            const k = (groupRow * levels + l) * 3;
            return [place[k], place[k + 1], place[k + 2]];
        }
    };
};

const readCodebook256 = (v: DataView, startOffset: number): Float32Array => {
    const a = new Float32Array(256);
    for (let i = 0; i < 256; ++i) {
        a[i] = v.getFloat32(startOffset + i * 4, true);
    }
    return a;
};

const readChunkStoreTables = (buffer: ArrayBuffer | Uint8Array): ParsedChunkStoreTableSet[] => {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (bytes.byteLength < 4) {
        throw new Error(`Truncated tables.bin: ${bytes.byteLength} bytes`);
    }
    const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const count = v.getUint32(0, true);
    const sets: ParsedChunkStoreTableSet[] = [];
    let o = 4;
    for (let t = 0; t < count; ++t) {
        const scales = readCodebook256(v, o); o += 1024;
        const sh0 = readCodebook256(v, o); o += 1024;
        const shN = readCodebook256(v, o); o += 1024;
        const entries = v.getUint32(o, true);
        const paletteBytes = v.getUint32(o + 4, true);
        o += 8;
        sets.push({ scales, sh0, shN, entries, paletteBytes });
    }
    if (o !== bytes.byteLength) {
        throw new Error(`tables.bin byte length mismatch: read ${o} of ${bytes.byteLength} bytes`);
    }
    return sets;
};

// Computes exact byte `[offset, length]` ranges in `pack.bin` for every palette and `(unit, component)`
// (Ruling `6(a)` single blob per unit, levels coarsest first).
const packChunkStoreRanges = (idx: ParsedChunkStoreIndex, sets: readonly ParsedChunkStoreTableSet[]) => {
    let at = 0;
    const palette: [number, number][] = sets.map((s) => {
        const r: [number, number] = [at, s.paletteBytes];
        at += s.paletteBytes;
        return r;
    });

    const start = new Float64Array(idx.units * idx.components);
    for (let l = idx.levels - 1; l >= 0; --l) {
        for (let u = 0; u < idx.units; ++u) {
            if (idx.unit.level[u] !== l) continue;
            for (let c = 0; c < idx.components; ++c) {
                start[u * idx.components + c] = at;
                at += idx.unit.lengths[u * idx.components + c];
            }
        }
    }

    return {
        palette,
        bytes: at,
        piece: (u: number, c: number): [number, number] => [start[u * idx.components + c], idx.unit.lengths[u * idx.components + c]],
        unitBlob: (u: number): [number, number] => {
            const first = start[u * idx.components];
            let len = 0;
            for (let c = 0; c < idx.components; ++c) len += idx.unit.lengths[u * idx.components + c];
            return [first, len];
        }
    };
};

// Decodes one unit's deflate-raw FORMAT §10 identity component back into per-row `(chunk, atom, source)`.
const decodeUnitIdentity = async (
    idx: ParsedChunkStoreIndex,
    unit: number,
    deflatedBytes: Uint8Array,
    memberTables?: ChunkMemberTables
): Promise<DecodedUnitIdentity> => {
    const buf = await inflateRaw(deflatedBytes);
    let p = 0;
    const nextVarint = (): number => {
        let val = 0;
        let mult = 1;
        for (;;) {
            if (p >= buf.length) throw new Error(`unit ${unit}: truncated varint`);
            const b = buf[p++];
            val += (b & 127) * mult;
            if ((b & 128) === 0) return val;
            mult *= 128;
        }
    };

    const members: [number, number, number][] = [];
    const level = idx.unit.level[unit];
    for (let g = 0; g < idx.groups; ++g) {
        const [u, off, cnt] = idx.place(g, level);
        if (u === unit) members.push([g, off, cnt]);
    }
    members.sort((a, b) => a[1] - b[1]);

    const rows = idx.unit.rows[unit];
    const chunk = new Int32Array(rows);
    const atom = new Uint32Array(rows).fill(NONE_ID);
    const source = new Float64Array(rows).fill(-1);

    for (const [g, off, cnt] of members) {
        const c = idx.group.chunk[g];
        for (let i = 0; i < cnt; ++i) chunk[off + i] = c;

        if (c >= 0 && level === 0) {
            if (!memberTables) throw new Error(`unit ${unit}: memberTables required to decode chunk ${c} level 0`);
            const { atomsOffsets, atomsMembers, chunksOffsets, chunksMembers } = memberTables;
            let bit = 0;
            let i = 0;
            for (let m = chunksOffsets[c]; m < chunksOffsets[c + 1]; ++m) {
                const a = chunksMembers[m];
                const mCount = atomsOffsets[a + 1] - atomsOffsets[a];
                for (let q = 0; q < mCount; ++q, ++bit) {
                    const byteIdx = p + Math.floor(bit / 8);
                    if (byteIdx >= buf.length) throw new Error(`unit ${unit}: truncated bitset for chunk ${c}`);
                    if (buf[byteIdx] & (1 << (bit % 8))) {
                        if (i >= cnt) throw new Error(`unit ${unit}: bits past row count ${cnt}`);
                        atom[off + i] = a;
                        source[off + i] = atomsMembers[atomsOffsets[a] + q];
                        i++;
                    }
                }
            }
            p += Math.ceil(bit / 8);
            if (i !== cnt) throw new Error(`unit ${unit}: bits cover ${i} of ${cnt} rows`);
        } else if (c >= 0) {
            if (!memberTables) throw new Error(`unit ${unit}: memberTables required to decode chunk ${c} level ${level}`);
            const { chunksOffsets, chunksMembers } = memberTables;
            let atomPlace = -1;
            let i = 0;
            while (i < cnt) {
                atomPlace += nextVarint() + 1;
                const run = nextVarint();
                if (chunksOffsets[c] + atomPlace >= chunksOffsets[c + 1]) {
                    throw new Error(`unit ${unit}: atom place ${atomPlace} past chunk ${c}`);
                }
                const a = chunksMembers[chunksOffsets[c] + atomPlace];
                for (let j = 0; j < run; ++j) atom[off + i + j] = a;
                i += run;
            }
            if (i !== cnt) throw new Error(`unit ${unit}: runs cover ${i} of ${cnt} rows`);
        } else {
            let prev = 0;
            for (let i = 0; i < cnt; ++i) {
                prev = i === 0 ? nextVarint() : prev + nextVarint();
                source[off + i] = prev;
            }
        }
    }

    if (p !== buf.length) {
        throw new Error(`unit ${unit}: ${buf.length - p} trailing identity bytes`);
    }

    return { rows, level, chunk, atom, source };
};

export {
    CHUNK_STORE_COMPONENTS,
    CHUNK_STORE_MAGIC,
    CHUNK_STORE_VERSION,
    DEFAULT_CHUNK_STORE_LEVELS,
    DEFAULT_CHUNK_STORE_LEVEL_STEP,
    DEFAULT_CHUNK_STORE_UNIT_ROWS,
    DEFAULT_REST_BASE,
    DEFAULT_REST_CELL_M,
    NONE_ID,
    buildChunkStoreLadders,
    computeHilbertOrder,
    computeStoreS0,
    decodeUnitIdentity,
    hilbert2d,
    opacityByte,
    packChunkStoreRanges,
    readChunkStoreIndex,
    readChunkStoreTables,
    writeChunkStore,
    writeChunkStoreFromLadders
};
export type {
    ChunkMemberTables,
    ChunkStoreGroupPlan,
    ChunkStoreLadderSet,
    ChunkStoreLevelData,
    ChunkStoreSummary,
    DecodedUnitIdentity,
    ParsedChunkStoreIndex,
    ParsedChunkStoreTableSet,
    WriteChunkStoreOptions
};
