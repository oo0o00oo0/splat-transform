import { Column, DataTable, convertToSpace, getSHBands, shRestNames } from '../data-table';
import { assignNearest, kmeans, quantize1d } from '../spatial';
import type { DeviceCreator } from '../types';
import { Transform, WebPCodec } from '../utils';

const DEFAULT_SHARED_PALETTE_SIZE = 65536;

type SharedHarmonicsPalette = {
    /** Number of SH bands (1, 2, or 3). */
    bands: number;
    /** Centroids table with `shCoeffs * 3` columns (`f_rest_0..`), numRows = entry count. */
    centroids: DataTable;
    /** 256-entry 1D codebook fitted over centroid coefficients. */
    codebook: Float32Array;
    /** Lossless WebP bytes (`64 * shCoeffs` x `ceil(entries / 64)` RGBA). */
    webp: Uint8Array;
    /** Optional relative path referenced by SOG `meta.json` `shN.files[0]` (e.g. `'../palette/0.webp'`). */
    filePath?: string;
};

type FitSharedHarmonicsPaletteOptions = {
    /** Maximum number of palette entries (default: 65536). */
    paletteSize?: number;
    /** Number of k-means iterations (default: 10). */
    iterations?: number;
    /** Deterministic PRNG seed (default: 0). */
    seed?: number;
    /** Optional GPU device creator for k-means acceleration. */
    createDevice?: DeviceCreator;
    /** Optional relative path for SOG `meta.json` references. */
    filePath?: string;
    /** Optional pre-created WebPCodec instance. */
    codec?: WebPCodec;
};

const shCoeffsForBands = (bands: number): number => {
    const coeffs = [0, 3, 8, 15][bands];
    if (!coeffs) {
        throw new Error(`Unsupported SH band count: ${bands}`);
    }
    return coeffs;
};

let sharedPaletteCodec: WebPCodec | null = null;

const getCodec = async (codec?: WebPCodec): Promise<WebPCodec> => {
    if (codec) return codec;
    if (!sharedPaletteCodec) {
        sharedPaletteCodec = await WebPCodec.create();
    }
    return sharedPaletteCodec;
};

/**
 * Quantizes a centroids `DataTable` (`f_rest_0..`) into a 256-entry 1D codebook and lossless WebP image
 * matching the SOG v2 `shN_centroids.webp` layout (`64 * shCoeffs` x `ceil(entries / 64)`).
 *
 * @param centroids - Centroid table with `shCoeffs * 3` columns.
 * @param bands - Number of SH bands (1, 2, or 3).
 * @param codec - Optional pre-created WebPCodec instance.
 * @param filePath - Optional relative path referenced by SOG `meta.json`.
 * @returns Encoded shared harmonics palette.
 */
const encodeHarmonicsPalette = async (
    centroids: DataTable,
    bands: number,
    codec?: WebPCodec,
    filePath?: string
): Promise<SharedHarmonicsPalette> => {
    const shCoeffs = shCoeffsForBands(bands);
    const shColumnNames = shRestNames.slice(0, shCoeffs * 3);
    const entries = centroids.numRows;
    if (entries <= 0) {
        throw new Error('Harmonics palette requires at least one centroid entry');
    }

    const codebook = quantize1d(centroids);
    const width = 64 * shCoeffs;
    const height = Math.ceil(entries / 64);
    const centroidsBuf = new Uint8Array(width * height * 4);
    const labelCols = shColumnNames.map(name => codebook.labels.getColumnByName(name)!.data);

    for (let i = 0; i < entries; ++i) {
        const rowBase = i * shCoeffs * 4;
        for (let j = 0; j < shCoeffs; ++j) {
            const offset = rowBase + j * 4;
            centroidsBuf[offset + 0] = labelCols[shCoeffs * 0 + j][i];
            centroidsBuf[offset + 1] = labelCols[shCoeffs * 1 + j][i];
            centroidsBuf[offset + 2] = labelCols[shCoeffs * 2 + j][i];
            centroidsBuf[offset + 3] = 0xff;
        }
    }

    const webpCodec = await getCodec(codec);
    const webp = webpCodec.encodeLosslessRGBA(centroidsBuf, width, height);
    const codebookFloats = Float32Array.from(codebook.centroids.getColumn(0).data);

    return {
        bands,
        centroids,
        codebook: codebookFloats,
        webp,
        ...(filePath !== undefined ? { filePath } : {})
    };
};

/**
 * Builds a `SharedHarmonicsPalette` from a flat row-major `Float32Array` of shape `[entries, shCoeffs * 3]`
 * (the layout emitted by `palette_gpu.py`'s `palette.f32`).
 *
 * @param data - Row-major Float32 centroids array.
 * @param entries - Number of centroid rows.
 * @param bands - Number of SH bands (default 3).
 * @param codec - Optional pre-created WebPCodec instance.
 * @param filePath - Optional relative path referenced by SOG `meta.json`.
 * @returns Encoded shared harmonics palette.
 */
const encodeHarmonicsPaletteFromFloat32 = (
    data: Float32Array,
    entries: number,
    bands = 3,
    codec?: WebPCodec,
    filePath?: string
): Promise<SharedHarmonicsPalette> => {
    const shCoeffs = shCoeffsForBands(bands);
    const width = shCoeffs * 3;
    if (entries <= 0 || data.length !== entries * width) {
        throw new Error(`Invalid palette centroids buffer: got ${data.length} floats for ${entries} x ${width}`);
    }

    const shColumnNames = shRestNames.slice(0, width);
    const columns = shColumnNames.map((name, col) => {
        const arr = new Float32Array(entries);
        for (let i = 0; i < entries; ++i) {
            arr[i] = data[i * width + col];
        }
        return new Column(name, arr);
    });

    return encodeHarmonicsPalette(new DataTable(columns), bands, codec, filePath);
};

/**
 * Fits one deterministic seeded harmonics palette (default 65,536 entries) over `dataTable`.
 * Returns `null` when `dataTable` carries no higher-order SH columns.
 *
 * @param dataTable - Source Gaussian splat table.
 * @param options - Palette fitting options.
 * @returns Fitted shared harmonics palette, or `null` if no SH bands are present.
 */
const fitSharedHarmonicsPalette = async (
    dataTable: DataTable,
    options: FitSharedHarmonicsPaletteOptions = {}
): Promise<SharedHarmonicsPalette | null> => {
    const plyTable = convertToSpace(dataTable, Transform.PLY);
    const bands = getSHBands(plyTable);
    if (bands === 0) {
        return null;
    }

    const shCoeffs = shCoeffsForBands(bands);
    const shColumnNames = shRestNames.slice(0, shCoeffs * 3);
    const shDataTable = new DataTable(shColumnNames.map(name => plyTable.getColumnByName(name)!));

    const paletteSize = Math.max(1, options.paletteSize ?? DEFAULT_SHARED_PALETTE_SIZE);
    const iterations = options.iterations ?? 10;
    const seed = options.seed ?? 0;
    const gpuDevice = options.createDevice ? await options.createDevice() : undefined;

    const { centroids } = await kmeans(shDataTable, paletteSize, iterations, gpuDevice, seed);
    return encodeHarmonicsPalette(centroids, bands, options.codec, options.filePath);
};

/**
 * Deterministically assigns each row of `dataTable` (or each row named by `indices`) its exact nearest
 * entry in `palette.centroids`.
 *
 * @param dataTable - Source Gaussian splat table.
 * @param palette - Shared harmonics palette to assign against.
 * @param indices - Optional subset/reordering row indices.
 * @param createDevice - Optional GPU device factory.
 * @returns Nearest palette entry index per row.
 */
const assignSharedHarmonicsPalette = async (
    dataTable: DataTable,
    palette: SharedHarmonicsPalette,
    indices?: Uint32Array,
    createDevice?: DeviceCreator
): Promise<Uint32Array> => {
    const plyTable = convertToSpace(dataTable, Transform.PLY);
    const shCoeffs = shCoeffsForBands(palette.bands);
    const shColumnNames = shRestNames.slice(0, shCoeffs * 3);

    let shTable: DataTable;
    if (indices) {
        const cols = shColumnNames.map((name) => {
            const src = plyTable.getColumnByName(name)!.data;
            const arr = new Float32Array(indices.length);
            for (let i = 0; i < indices.length; ++i) {
                arr[i] = src[indices[i]];
            }
            return new Column(name, arr);
        });
        shTable = new DataTable(cols);
    } else {
        shTable = new DataTable(shColumnNames.map(name => plyTable.getColumnByName(name)!));
    }

    const gpuDevice = createDevice ? await createDevice() : undefined;
    return assignNearest(shTable, palette.centroids, gpuDevice);
};

export {
    DEFAULT_SHARED_PALETTE_SIZE,
    assignSharedHarmonicsPalette,
    encodeHarmonicsPalette,
    encodeHarmonicsPaletteFromFloat32,
    fitSharedHarmonicsPalette
};
export type { FitSharedHarmonicsPaletteOptions, SharedHarmonicsPalette };
