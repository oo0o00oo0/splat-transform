/**
 * Purity proofs for Wave 23 Slices 1 & 4 in splat-transform:
 * - Slice 1 (Ruling 1(b)): seeded shared harmonics palette determinism in writeSog and writeLod
 * - Slice 4: group-keyed simplifyGaussians (no cross-group merges, floor 1, skip no-edges, uint32 provenance > 2^24)
 * - Slice 4: WFCN v2 Ruling 6(a) chunk-store writer (byte-identical determinism, single-blob pack tiling,
 *   E1 opacity-0 drop with floor-1, FORMAT §10 identity prove-id round-trip across chunks/coarse/rest/unchunked)
 */

import assert from 'node:assert';
import { spawnSync } from 'node:child_process';
import { describe, it } from 'node:test';

import {
    CHUNK_STORE_COMPONENTS,
    CHUNK_STORE_VERSION,
    Column,
    DataTable,
    MemoryFileSystem,
    NONE_ID,
    Transform,
    WebPCodec,
    assignSharedHarmonicsPalette,
    buildChunkStoreLadders,
    computeStoreS0,
    decodeUnitIdentity,
    encodeHarmonicsPaletteFromFloat32,
    fitSharedHarmonicsPalette,
    opacityByte,
    packChunkStoreRanges,
    readChunkStoreIndex,
    readChunkStoreTables,
    simplifyGaussians,
    writeChunkStore,
    writeChunkStoreFromLadders,
    writeLod,
    writeSog
} from '../dist/index.mjs';

function makeMulberry32(seed) {
    let state = seed >>> 0;
    return () => {
        let t = (state += 0x6d2b79f5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function makeSyntheticSplats(count, seed = 42, extraCols = []) {
    const rng = makeMulberry32(seed);
    const x = new Float32Array(count);
    const y = new Float32Array(count);
    const z = new Float32Array(count);
    const s0 = new Float32Array(count);
    const s1 = new Float32Array(count);
    const s2 = new Float32Array(count);
    const r0 = new Float32Array(count);
    const r1 = new Float32Array(count);
    const r2 = new Float32Array(count);
    const r3 = new Float32Array(count);
    const op = new Float32Array(count);
    const dc0 = new Float32Array(count);
    const dc1 = new Float32Array(count);
    const dc2 = new Float32Array(count);

    for (let i = 0; i < count; ++i) {
        x[i] = (rng() - 0.5) * 4.0;
        y[i] = (rng() - 0.5) * 4.0;
        z[i] = (rng() - 0.5) * 2.0;
        s0[i] = -4.0 + rng() * 1.5;
        s1[i] = -4.0 + rng() * 1.5;
        s2[i] = -4.0 + rng() * 1.5;
        const qw = rng() - 0.5;
        const qx = rng() - 0.5;
        const qy = rng() - 0.5;
        const qz = rng() - 0.5;
        const qlen = Math.hypot(qw, qx, qy, qz) || 1;
        r0[i] = qw / qlen;
        r1[i] = qx / qlen;
        r2[i] = qy / qlen;
        r3[i] = qz / qlen;
        op[i] = -1.0 + rng() * 5.0; // sigmoid in ~[0.27, 0.98] => opacityByte > 0
        dc0[i] = (rng() - 0.5) * 2.0;
        dc1[i] = (rng() - 0.5) * 2.0;
        dc2[i] = (rng() - 0.5) * 2.0;
    }

    const cols = [
        new Column('x', x),
        new Column('y', y),
        new Column('z', z),
        new Column('scale_0', s0),
        new Column('scale_1', s1),
        new Column('scale_2', s2),
        new Column('rot_0', r0),
        new Column('rot_1', r1),
        new Column('rot_2', r2),
        new Column('rot_3', r3),
        new Column('opacity', op),
        new Column('f_dc_0', dc0),
        new Column('f_dc_1', dc1),
        new Column('f_dc_2', dc2)
    ];

    for (let k = 0; k < 45; ++k) {
        const arr = new Float32Array(count);
        for (let i = 0; i < count; ++i) {
            arr[i] = (rng() - 0.5) * 0.4;
        }
        cols.push(new Column(`f_rest_${k}`, arr));
    }

    for (const col of extraCols) {
        cols.push(col);
    }

    return new DataTable(cols, Transform.PLY);
}

function getFileBySuffix(fs, suffix) {
    for (const [k, v] of fs.results) {
        if (k.endsWith(suffix)) return v;
    }
    return undefined;
}

function assertFsByteIdentical(fsA, fsB) {
    const keysA = [...fsA.results.keys()].sort();
    const keysB = [...fsB.results.keys()].sort();
    assert.deepStrictEqual(keysA, keysB, 'Output file sets must match');
    for (const key of keysA) {
        const a = fsA.results.get(key);
        const b = fsB.results.get(key);
        assert.strictEqual(Buffer.compare(Buffer.from(a), Buffer.from(b)), 0, `Bytes differ for ${key}`);
    }
}

describe('Slice 1: Shared seeded harmonics palette (writeSog & writeLod)', () => {
    it('produces byte-identical seeded writeSog outputs referencing one shared palette', async () => {
        const table = makeSyntheticSplats(80, 101);
        const palA = await fitSharedHarmonicsPalette(table, {
            paletteSize: 16,
            iterations: 5,
            seed: 0,
            filePath: '../palette/0.webp'
        });
        const palB = await fitSharedHarmonicsPalette(table, {
            paletteSize: 16,
            iterations: 5,
            seed: 0,
            filePath: '../palette/0.webp'
        });
        assert(palA && palB);
        assert.strictEqual(Buffer.compare(Buffer.from(palA.webp), Buffer.from(palB.webp)), 0, 'palette WebPs byte-identical');
        assert.deepStrictEqual(Array.from(palA.codebook), Array.from(palB.codebook), 'palette codebooks identical');

        const fs1 = new MemoryFileSystem();
        const fs2 = new MemoryFileSystem();
        await writeSog({
            filename: '/out/u0/meta.json',
            dataTable: table,
            bundle: false,
            iterations: 5,
            sharedPalette: palA,
            logging: 'silent'
        }, fs1);
        await writeSog({
            filename: '/out/u0/meta.json',
            dataTable: table,
            bundle: false,
            iterations: 5,
            sharedPalette: palB,
            logging: 'silent'
        }, fs2);

        assertFsByteIdentical(fs1, fs2);
        assert.strictEqual(getFileBySuffix(fs1, 'shN_centroids.webp'), undefined, 'must not duplicate shN_centroids.webp when filePath is set');
        const meta = JSON.parse(new TextDecoder().decode(getFileBySuffix(fs1, 'meta.json')));
        assert.strictEqual(meta.shN.files[0], '../palette/0.webp');
        assert.strictEqual(meta.shN.count, 16);
    });

    it('produces byte-identical seeded writeLod outputs with one shared palette/0.webp across all units', async () => {
        const l0 = makeSyntheticSplats(48, 202);
        const l1 = makeSyntheticSplats(24, 203);
        const n0 = l0.numRows;
        const n1 = l1.numRows;
        const total = n0 + n1;

        const combinedCols = l0.columns.map((c, ci) => {
            const out = new Float32Array(total);
            out.set(c.data, 0);
            out.set(l1.columns[ci].data, n0);
            return new Column(c.name, out);
        });
        const lodArr = new Uint32Array(total);
        lodArr.fill(0, 0, n0);
        lodArr.fill(1, n0, total);
        combinedCols.push(new Column('lod', lodArr));

        const makeInput = () => new DataTable(combinedCols.map(c => c.clone()), Transform.PLY);

        const fs1 = new MemoryFileSystem();
        const fs2 = new MemoryFileSystem();
        await writeLod({
            filename: '/lod/lod-meta.json',
            dataTable: makeInput(),
            envDataTable: null,
            iterations: 4,
            chunkCount: 1,
            chunkExtent: 2,
            sharedPalette: true,
            seed: 0,
            paletteSize: 16
        }, fs1);
        await writeLod({
            filename: '/lod/lod-meta.json',
            dataTable: makeInput(),
            envDataTable: null,
            iterations: 4,
            chunkCount: 1,
            chunkExtent: 2,
            sharedPalette: true,
            seed: 0,
            paletteSize: 16
        }, fs2);

        assertFsByteIdentical(fs1, fs2);
        assert(getFileBySuffix(fs1, '/palette/0.webp'), 'shared palette/0.webp written once');

        let unitMetaCount = 0;
        for (const [path, bytes] of fs1.results) {
            assert(!path.endsWith('shN_centroids.webp'), `unexpected per-file palette: ${path}`);
            if (path.endsWith('/meta.json')) {
                unitMetaCount++;
                const meta = JSON.parse(new TextDecoder().decode(bytes));
                assert.strictEqual(meta.shN.files[0], '../palette/0.webp', `${path} must reference shared palette`);
            }
        }
        assert(unitMetaCount >= 2, 'should have emitted multiple LOD units');
    });

    it('encodeHarmonicsPaletteFromFloat32 matches fitSharedHarmonicsPalette bytes', async () => {
        const table = makeSyntheticSplats(32, 303);
        const pal = await fitSharedHarmonicsPalette(table, { paletteSize: 8, iterations: 3, seed: 7 });
        assert(pal);
        const flat = new Float32Array(pal.centroids.numRows * 45);
        for (let i = 0; i < pal.centroids.numRows; ++i) {
            for (let j = 0; j < 45; ++j) {
                flat[i * 45 + j] = pal.centroids.getColumn(j).data[i];
            }
        }
        const palFromFlat = await encodeHarmonicsPaletteFromFloat32(flat, pal.centroids.numRows, 3);
        assert.strictEqual(Buffer.compare(Buffer.from(pal.webp), Buffer.from(palFromFlat.webp)), 0);
        assert.deepStrictEqual(Array.from(pal.codebook), Array.from(palFromFlat.codebook));
    });
});

describe('Slice 4: Group-keyed simplifyGaussians', () => {
    it('merges strictly within groups, respects floor 1, skips no-edge groups, and preserves uint32 provenance > 2^24', async () => {
        // 3 groups:
        //   group 10: 12 splats around x = -10
        //   group 20: 1 splat around x = 0 (no edges!)
        //   group 30: 8 splats around x = +10
        const count = 21;
        const table = makeSyntheticSplats(count, 404);
        const x = table.getColumnByName('x').data;
        const groupIds = new Int32Array(count);
        const bigProv = new Uint32Array(count);
        const BIG_OFFSET = 18_044_300; // > 2^24 (16,777,216)

        for (let i = 0; i < 12; ++i) {
            x[i] = -10 + i * 0.05;
            groupIds[i] = 10;
            bigProv[i] = BIG_OFFSET + i;
        }
        x[12] = 0;
        groupIds[12] = 20;
        bigProv[12] = BIG_OFFSET + 12;
        for (let i = 13; i < 21; ++i) {
            x[i] = 10 + (i - 13) * 0.05;
            groupIds[i] = 30;
            bigProv[i] = BIG_OFFSET + i;
        }
        table.addColumn(new Column('group_id', groupIds));
        table.addColumn(new Column('src_id', bigProv));

        const out = await simplifyGaussians(table, 10, undefined, {
            groupColumn: 'group_id',
            targetForGroup: n => Math.max(1, Math.ceil(n / 2))
        });

        // Expected: group 10 -> 6, group 20 -> 1 (floor 1, skipped cleanly), group 30 -> 4 => total 11
        assert.strictEqual(out.numRows, 11);
        const outG = out.getColumnByName('group_id').data;
        const outX = out.getColumnByName('x').data;
        const outSrc = out.getColumnByName('src_id').data;
        assert(outSrc instanceof Uint32Array, 'provenance column preserves Uint32Array');

        const counts = new Map();
        for (let i = 0; i < out.numRows; ++i) {
            const g = outG[i];
            counts.set(g, (counts.get(g) ?? 0) + 1);
            if (g === 10) {
                assert(outX[i] <= -9 && outX[i] >= -11, `group 10 stayed within its box: ${outX[i]}`);
                assert(outSrc[i] >= BIG_OFFSET && outSrc[i] < BIG_OFFSET + 12);
            } else if (g === 20) {
                assert.strictEqual(outX[i], 0);
                assert.strictEqual(outSrc[i], BIG_OFFSET + 12);
            } else if (g === 30) {
                assert(outX[i] >= 9 && outX[i] <= 11, `group 30 stayed within its box: ${outX[i]}`);
                assert(outSrc[i] >= BIG_OFFSET + 13 && outSrc[i] < BIG_OFFSET + 21);
            } else {
                assert.fail(`unexpected group ${g}`);
            }
        }
        assert.deepStrictEqual(Object.fromEntries(counts), { 10: 6, 20: 1, 30: 4 });
    });

    it('cleanly stops a degenerate non-finite group when grouped instead of throwing', async () => {
        const table = makeSyntheticSplats(6, 405);
        const dc0 = table.getColumnByName('f_dc_0').data;
        // Group 0 (rows 0..2): non-finite appearance -> zero finite-cost merge pairs
        dc0[0] = Infinity; dc0[1] = Infinity; dc0[2] = Infinity;
        const groupIds = new Int32Array([0, 0, 0, 1, 1, 1]);

        const out = await simplifyGaussians(table, 3, undefined, {
            groupIds,
            targetForGroup: n => Math.max(1, Math.ceil(n / 2))
        });

        // Group 0 cleanly kept as 3 rows (no throw); group 1 simplified 3 -> 2 => total 5
        assert.strictEqual(out.numRows, 5);
    });
});

describe('Slice 4: WFCN v2 Ruling 6(a) chunk-store writer + E1 + FORMAT §10 prove-id', () => {
    function buildRichChunkFixture() {
        // 60 splats with non-zero global source_splat_ids starting at 1000:
        // - Chunk 0: 3 atoms
        //     atom 0: splats 1000..1009 (10 splats, mix of visible and opacity-byte-0)
        //     atom 1: splats 1010..1014 (5 splats, ALL opacity-byte-0 -> atom completely dropped!)
        //     atom 2: splats 1015..1024 (10 splats, visible)
        // - Chunk 1: 1 atom
        //     atom 3: splats 1025..1030 (6 splats, ALL opacity-byte-0 -> E1 floor-1 keeps most opaque!)
        // - Chunk 2: 2 atoms (deliberately unsorted atom ids [5, 4] in chunks-members!)
        //     atom 4: splats 1031..1038 (8 splats)
        //     atom 5: splats 1039..1046 (8 splats)
        // - Rest cells (no chunk):
        //     splats 1047..1053 (7 splats in cell A around (0.1, 0.1), mix of visible & byte-0)
        //     splats 1054..1059 (6 splats in cell B around (1.1, 1.1), ALL byte-0 -> floor-1 keeps most opaque!)
        const N = 60;
        const BASE = 1000;
        const table = makeSyntheticSplats(N, 505);
        const x = table.getColumnByName('x').data;
        const y = table.getColumnByName('y').data;
        const z = table.getColumnByName('z').data;
        const op = table.getColumnByName('opacity').data;

        const sourceSplatIds = new Uint32Array(N);
        for (let i = 0; i < N; ++i) sourceSplatIds[i] = BASE + i;

        // Place each group in its own spatial region
        for (let i = 0; i < 25; ++i) { x[i] = -2.0 + i * 0.01; y[i] = -2.0 + (i % 5) * 0.01; z[i] = 0.1 * (i % 3); }
        for (let i = 25; i < 31; ++i) { x[i] = 0.0 + (i - 25) * 0.01; y[i] = -2.0; z[i] = 0.0; }
        for (let i = 31; i < 47; ++i) { x[i] = 2.0 + (i - 31) * 0.01; y[i] = 2.0; z[i] = 0.2; }
        for (let i = 47; i < 54; ++i) { x[i] = 0.1 + (i - 47) * 0.01; y[i] = 0.1 + (i - 47) * 0.01; z[i] = -0.3; }
        for (let i = 54; i < 60; ++i) { x[i] = 1.1 + (i - 54) * 0.01; y[i] = 1.1 + (i - 54) * 0.01; z[i] = -0.4; }

        // Force opacity-byte-0 (-10 -> sigmoid*255 = 0.011 -> trunc = 0)
        op[2] = -10.0;
        op[7] = -10.0;
        for (let i = 10; i < 15; ++i) op[i] = -10.0; // atom 1 completely dropped
        // Chunk 1 all byte-0, with row 28 strictly highest opacity (-6.5) -> floor-1 winner
        for (let i = 25; i < 31; ++i) op[i] = -12.0 + (i === 28 ? 5.5 : 0);
        // Rest cell A: drop row 49 and 51
        op[49] = -10.0;
        op[51] = -10.0;
        // Rest cell B: all byte-0, with row 57 strictly highest opacity (-6.2) -> floor-1 winner
        for (let i = 54; i < 60; ++i) op[i] = -11.0 + (i === 57 ? 4.8 : 0);

        // Verify test preconditions on opacityByte
        assert.strictEqual(opacityByte(op[28]), 0);
        assert.strictEqual(opacityByte(op[57]), 0);

        const atomsOffsets = Uint32Array.from([0, 10, 15, 25, 31, 39, 47]);
        const atomsMembers = new Uint32Array(47);
        for (let i = 0; i < 47; ++i) atomsMembers[i] = BASE + i;

        // Chunk 2 intentionally lists [5, 4] unsorted to prove splat-list order follows chunks-members!
        const chunksOffsets = Uint32Array.from([0, 3, 4, 6]);
        const chunksMembers = Uint32Array.from([0, 1, 2, 3, 5, 4]);

        // Expected truth per source splat
        const truth = new Map();
        const atomRanges = [
            [0, 0, 0, 10],
            [0, 1, 10, 15],
            [0, 2, 15, 25],
            [1, 3, 25, 31],
            [2, 4, 31, 39],
            [2, 5, 39, 47]
        ];
        for (const [c, a, lo, hi] of atomRanges) {
            for (let i = lo; i < hi; ++i) {
                truth.set(BASE + i, { row: i, chunk: c, atom: a });
            }
        }
        for (let i = 47; i < N; ++i) {
            truth.set(BASE + i, { row: i, chunk: -1, atom: NONE_ID });
        }

        return {
            table,
            sourceSplatIds,
            memberTables: { atomsOffsets, atomsMembers, chunksOffsets, chunksMembers },
            truth,
            floorSources: new Set([BASE + 28, BASE + 57])
        };
    }

    it('writes byte-identical WFCN v2 Ruling 6(a) stores and passes full prove-id round-trip', async () => {
        const fix = buildRichChunkFixture();
        const fs1 = new MemoryFileSystem();
        const fs2 = new MemoryFileSystem();

        const commonOpts = {
            outputDir: '/store',
            name: 'test-chunk-store',
            dataTable: fix.table,
            sourceSplatIds: fix.sourceSplatIds,
            memberTables: fix.memberTables,
            levels: 5,
            unitRows: 16,
            paletteSize: 16,
            iterations: 4,
            seed: 0
        };

        const sum1 = await writeChunkStore(commonOpts, fs1);
        const sum2 = await writeChunkStore(commonOpts, fs2);

        // 1. Byte-identical determinism across all 5 store files
        assertFsByteIdentical(fs1, fs2);
        assert.deepStrictEqual(sum1, sum2);

        const storeJson = JSON.parse(new TextDecoder().decode(getFileBySuffix(fs1, '/store.json')));
        const indexBytes = getFileBySuffix(fs1, '/index.bin');
        const tablesBytes = getFileBySuffix(fs1, '/tables.bin');
        const paletteBytes = getFileBySuffix(fs1, '/palette/0.webp');
        const packBytes = getFileBySuffix(fs1, '/pack.bin');

        assert.strictEqual(storeJson.version, CHUNK_STORE_VERSION);
        assert.strictEqual(storeJson.order, 'hilbert');
        assert.strictEqual(storeJson.packLayout, 'unit-blob');
        assert.strictEqual(storeJson.unitRows, 16);
        assert.strictEqual(storeJson.levels, 5);
        assert.strictEqual(storeJson.packTotal, packBytes.byteLength);
        assert.deepStrictEqual(storeJson.components, [...CHUNK_STORE_COMPONENTS]);

        // 2. Parse WFCN v2 index & tables + verify exact Ruling 6(a) pack tiling
        const idx = readChunkStoreIndex(indexBytes);
        const tables = readChunkStoreTables(tablesBytes);
        assert.strictEqual(idx.version, 2);
        assert.strictEqual(idx.components, 7);
        assert.strictEqual(tables.length, 1);
        assert.strictEqual(tables[0].paletteBytes, paletteBytes.byteLength);
        assert.strictEqual(tablesBytes.byteLength, 3084);
        assert.strictEqual(sum1.floorGroups, 2, 'chunk 1 and rest cell B should be E1 floor-1 groups');

        const ranges = packChunkStoreRanges(idx, tables);
        assert.strictEqual(ranges.bytes, packBytes.byteLength, 'pack ranges tile pack.bin exactly');
        const [palOff, palLen] = ranges.palette[0];
        assert.strictEqual(palOff, 0);
        assert.strictEqual(Buffer.compare(Buffer.from(packBytes.subarray(palOff, palOff + palLen)), Buffer.from(paletteBytes)), 0);

        // Verify unit-major contiguity (each unit's 7 components sit back-to-back in prefix order)
        for (let u = 0; u < idx.units; ++u) {
            const [uOff, uLen] = ranges.unitBlob(u);
            let cursor = uOff;
            for (let c = 0; c < idx.components; ++c) {
                const [cOff, cLen] = ranges.piece(u, c);
                assert.strictEqual(cOff, cursor, `unit ${u} component ${c} must be contiguous`);
                cursor += cLen;
            }
            assert.strictEqual(cursor - uOff, uLen);
        }

        // 3. prove-id round-trip: decode every L0 and coarse unit from pack.bin
        const codec = await WebPCodec.create();
        const xCol = fix.table.getColumnByName('x').data;
        const yCol = fix.table.getColumnByName('y').data;
        const zCol = fix.table.getColumnByName('z').data;
        const opCol = fix.table.getColumnByName('opacity').data;
        const seenSources = new Set();
        const keptByte0Sources = new Set();

        for (let u = 0; u < idx.units; ++u) {
            const [idOff, idLen] = ranges.piece(u, 6);
            const idDecoded = await decodeUnitIdentity(idx, u, packBytes.subarray(idOff, idOff + idLen), fix.memberTables);
            const level = idx.unit.level[u];

            if (level === 0) {
                // Also decode means_l / means_u directly from pack.bin and verify positions match resolved source splat!
                const [mlOff, mlLen] = ranges.piece(u, 0);
                const [muOff, muLen] = ranges.piece(u, 1);
                const ml = codec.decodeRGBA(packBytes.subarray(mlOff, mlOff + mlLen)).rgba;
                const mu = codec.decodeRGBA(packBytes.subarray(muOff, muOff + muLen)).rgba;
                const m = idx.unit.means.subarray(u * 6, u * 6 + 6);

                for (let i = 0; i < idDecoded.rows; ++i) {
                    const src = idDecoded.source[i];
                    assert(!seenSources.has(src), `source splat ${src} resolved twice`);
                    seenSources.add(src);
                    const expected = fix.truth.get(src);
                    assert(expected, `unknown source splat ${src}`);
                    assert.strictEqual(idDecoded.chunk[i], expected.chunk, `chunk mismatch for source ${src}`);
                    assert.strictEqual(idDecoded.atom[i], expected.atom, `atom mismatch for source ${src}`);

                    if (opacityByte(opCol[expected.row]) === 0) {
                        keptByte0Sources.add(src);
                    }

                    // Verify position error < 1e-3 m
                    const xyz = [0, 0, 0];
                    for (let k = 0; k < 3; ++k) {
                        const q16 = ml[i * 4 + k] | (mu[i * 4 + k] << 8);
                        const v = m[k] + (m[k + 3] - m[k]) * q16 / 65535;
                        xyz[k] = Math.sign(v) * (Math.exp(Math.abs(v)) - 1);
                    }
                    const err = Math.hypot(
                        xyz[0] - xCol[expected.row],
                        xyz[1] - yCol[expected.row],
                        xyz[2] - zCol[expected.row]
                    );
                    assert(err < 1e-3, `position round-trip error ${err} too high for source ${src}`);
                }
            } else {
                // Coarse levels: verify every chunk row resolves to an atom owned by that chunk,
                // and every rest-cell row resolves to a kept rest-cell source splat!
                const { chunksOffsets, chunksMembers } = fix.memberTables;
                for (let i = 0; i < idDecoded.rows; ++i) {
                    const c = idDecoded.chunk[i];
                    if (c >= 0) {
                        const a = idDecoded.atom[i];
                        const chunkAtoms = new Set(chunksMembers.subarray(chunksOffsets[c], chunksOffsets[c + 1]));
                        assert(chunkAtoms.has(a), `coarse atom ${a} not in chunk ${c}`);
                        assert.notStrictEqual(a, 1, 'fully dropped atom 1 must never appear at coarse levels');
                    } else {
                        const src = idDecoded.source[i];
                        const expected = fix.truth.get(src);
                        assert(expected && expected.chunk === -1, `coarse rest source ${src} must be a rest splat`);
                    }
                }
            }
        }

        // Exact E1 drop law: every splat not resolved has opacityByte === 0;
        // every kept splat with opacityByte === 0 is an exact floor-1 row!
        for (const [src, info] of fix.truth) {
            if (!seenSources.has(src)) {
                assert.strictEqual(opacityByte(opCol[info.row]), 0, `visible splat ${src} was dropped`);
            }
        }
        assert.deepStrictEqual(keptByte0Sources, fix.floorSources, 'only floor-1 rows may have opacity byte 0');
    });

    it('two-stage buildChunkStoreLadders + writeChunkStoreFromLadders matches one-stage writeChunkStore byte-for-byte', async () => {
        const fix = buildRichChunkFixture();
        const fsOne = new MemoryFileSystem();
        const fsTwo = new MemoryFileSystem();

        await writeChunkStore({
            outputDir: '/store',
            name: 'match-test',
            dataTable: fix.table,
            sourceSplatIds: fix.sourceSplatIds,
            memberTables: fix.memberTables,
            levels: 4,
            unitRows: 16,
            paletteSize: 8,
            iterations: 3,
            seed: 0
        }, fsOne);

        const ladders = await buildChunkStoreLadders({
            dataTable: fix.table,
            sourceSplatIds: fix.sourceSplatIds,
            memberTables: fix.memberTables,
            levels: 4
        });
        await writeChunkStoreFromLadders(ladders, {
            outputDir: '/store',
            name: 'match-test',
            unitRows: 16,
            paletteSize: 8,
            iterations: 3,
            seed: 0
        }, fsTwo);

        assertFsByteIdentical(fsOne, fsTwo);
    });

    it('supports unchunked stores (all rest cells, chunk = -1) with exact source-id round-trip', async () => {
        const table = makeSyntheticSplats(30, 606);
        const fs = new MemoryFileSystem();
        const summary = await writeChunkStore({
            outputDir: '/unchunked',
            name: 'unchunked-test',
            dataTable: table,
            levels: 4,
            unitRows: 16,
            paletteSize: 8,
            iterations: 3,
            seed: 0
        }, fs);

        const idx = readChunkStoreIndex(getFileBySuffix(fs, '/index.bin'));
        const tables = readChunkStoreTables(getFileBySuffix(fs, '/tables.bin'));
        const pack = getFileBySuffix(fs, '/pack.bin');
        const ranges = packChunkStoreRanges(idx, tables);

        assert.strictEqual(summary.rowsL0, 30);
        for (let g = 0; g < idx.groups; ++g) {
            assert.strictEqual(idx.group.chunk[g], -1, 'every group in an unchunked store must be a rest cell');
            assert(idx.group.id[g] >= 100000);
        }

        const seen = new Set();
        for (let u = 0; u < idx.units; ++u) {
            if (idx.unit.level[u] !== 0) continue;
            const [off, len] = ranges.piece(u, 6);
            const dec = await decodeUnitIdentity(idx, u, pack.subarray(off, off + len));
            for (let i = 0; i < dec.rows; ++i) {
                assert.strictEqual(dec.chunk[i], -1);
                seen.add(dec.source[i]);
            }
        }
        assert.strictEqual(seen.size, 30);
    });

    it('defaults to a 5-level 4x ladder (ceil(n / 4^l), floor 1) and keeps an explicit 2x ladder', async () => {
        const fix = buildRichChunkFixture();
        const base = { dataTable: fix.table, sourceSplatIds: fix.sourceSplatIds, memberTables: fix.memberTables };
        for (const [ladders, levels, step] of [
            [await buildChunkStoreLadders(base), 5, 4],
            [await buildChunkStoreLadders({ ...base, levels: 4, levelStep: 2 }), 4, 2]
        ]) {
            assert.strictEqual(ladders.levels, levels);
            assert.strictEqual(ladders.levelStep, step);
            for (let g = 0; g < ladders.groups.length; ++g) {
                for (let l = 0; l < levels; ++l) {
                    const want = Math.max(1, Math.ceil(ladders.groups[g].count / step ** l));
                    assert.strictEqual(ladders.levelData[l].counts[g], want, `group ${g} level ${l} step ${step}`);
                }
            }
        }
        await assert.rejects(buildChunkStoreLadders({ ...base, levelStep: 3 }), /power-of-two levelStep/);
    });

    it('writes levelStep and s0 (occupied rest-cell footprint x 1.3 relief per level-0 row) into store.json', async () => {
        // 40 splats over exactly 3 occupied 0.25 m cells, all visible.
        const table = makeSyntheticSplats(40, 707);
        const x = table.getColumnByName('x').data;
        const y = table.getColumnByName('y').data;
        const cells = [[0.05, 0.05], [0.3, 0.05], [1.05, 2.05]];
        for (let i = 0; i < 40; ++i) {
            const [cx, cy] = cells[i % 3];
            x[i] = cx + (i % 7) * 0.02;
            y[i] = cy + (i % 5) * 0.02;
        }
        const fs = new MemoryFileSystem();
        await writeChunkStore({ outputDir: '/s0', dataTable: table, unitRows: 16, paletteSize: 8, iterations: 2 }, fs);
        const manifest = JSON.parse(new TextDecoder().decode(getFileBySuffix(fs, '/store.json')));

        const s0 = Math.sqrt((3 * 0.25 * 0.25 * 1.3) / 40);
        assert.strictEqual(manifest.levels, 5);
        assert.strictEqual(manifest.levelStep, 4);
        assert(Number.isFinite(manifest.s0) && manifest.s0 > 0);
        assert(Math.abs(manifest.s0 - s0) < 1e-12, `s0 ${manifest.s0} != ${s0}`);

        // Same footprint far from the origin (any frame) gives the same spacing.
        const rows = new Float32Array(3 * 59);
        cells.forEach(([cx, cy], i) => { rows[i * 59] = 1e6 + cx; rows[i * 59 + 1] = 1e6 + cy; });
        assert.strictEqual(computeStoreS0(rows, 3, 0.25), Math.sqrt((3 * 0.0625 * 1.3) / 3));
    });

    it('writes byte-identical stores with workers: 1 and workers: 4', async () => {
        const fix = buildRichChunkFixture();
        const opts = {
            outputDir: '/store',
            dataTable: fix.table,
            sourceSplatIds: fix.sourceSplatIds,
            memberTables: fix.memberTables,
            unitRows: 16,
            paletteSize: 16,
            iterations: 3
        };
        const inline = new MemoryFileSystem();
        const pooled = new MemoryFileSystem();
        await writeChunkStore({ ...opts, workers: 1 }, inline);
        await writeChunkStore({ ...opts, workers: 4 }, pooled);

        assert(readChunkStoreIndex(getFileBySuffix(inline, '/index.bin')).units >= 4, 'enough units to run the worker pool');
        for (const file of ['/store.json', '/index.bin', '/tables.bin', '/palette/0.webp', '/pack.bin']) {
            assert(getFileBySuffix(inline, file), `missing ${file}`);
        }
        assertFsByteIdentical(inline, pooled);
        await assert.rejects(writeChunkStore({ ...opts, workers: 0 }, new MemoryFileSystem()), /positive integer/);
    });

    it('runs the worker pool under a parent started with `node --input-type=module -e`', () => {
        const script = `
            const st = await import(${JSON.stringify(new URL('../dist/index.mjs', import.meta.url).href)});
            const n = 200;
            const cols = ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2']
                .map((name, c) => new st.Column(name, Float32Array.from({ length: n }, (_, i) => (c === 6 ? 1 : c < 3 ? (i * 0.37) % 4 : 0.5))));
            const s = await st.writeChunkStore({ outputDir: '/o', dataTable: new st.DataTable(cols), unitRows: 16, workers: 2 }, new st.MemoryFileSystem());
            if (s.units < 4) throw new Error('too few units for the pool');
        `;
        const run = spawnSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' });
        assert.strictEqual(run.status, 0, run.stderr);
    });

    it('refuses a WFCN v1 index', async () => {
        const fs = new MemoryFileSystem();
        await writeChunkStore({ outputDir: '/v1', dataTable: makeSyntheticSplats(20, 808), paletteSize: 4, iterations: 1 }, fs);
        const index = Uint8Array.from(getFileBySuffix(fs, '/index.bin'));
        new DataView(index.buffer).setUint32(4, 1, true);
        assert.throws(() => readChunkStoreIndex(index), /Unsupported WFCN version: 1/);
    });
});
