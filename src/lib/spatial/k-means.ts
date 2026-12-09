import { GraphicsDevice } from 'playcanvas';

import { KdTree } from './kd-tree';
import { Column, DataTable } from '../data-table';
import { GpuClustering } from '../gpu';
import { logger } from '../utils';

// Deterministic mulberry32 PRNG matching decimate.ts.
const mulberry32 = (seed: number) => {
    let state = seed >>> 0;
    return () => {
        let t = (state += 0x6d2b79f5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
};

// use floyd's algorithm to pick m unique random indices from 0..n-1
const pickRandomIndices = (n: number, m: number, rng: () => number) => {
    const chosen = new Set<number>();
    for (let j = n - m; j < n; j++) {
        const t = Math.floor(rng() * (j + 1));
        chosen.add(chosen.has(t) ? j : t);
    }
    return [...chosen];
};

const initializeCentroids = (dataTable: DataTable, centroids: DataTable, row: any, rng: () => number) => {
    const indices = pickRandomIndices(dataTable.numRows, centroids.numRows, rng);
    for (let i = 0; i < centroids.numRows; ++i) {
        dataTable.getRow(indices[i], row);
        centroids.setRow(i, row);
    }
};

// in the 1d case we use quantile-based initialization for better handling of skewed data
const initializeCentroids1D = (dataTable: DataTable, centroids: DataTable) => {
    const data = dataTable.getColumn(0).data;
    const n = dataTable.numRows;
    const k = centroids.numRows;

    // Sort data to compute quantiles
    const sorted = Float32Array.from(data).sort((a, b) => a - b);

    const centroidsData = centroids.getColumn(0).data;
    for (let i = 0; i < k; ++i) {
        // Place centroid at the center of its expected cluster region
        const quantile = (2 * i + 1) / (2 * k);
        const index = Math.min(Math.floor(quantile * n), n - 1);
        centroidsData[i] = sorted[index];
    }
};

const calcAverage = (dataTable: DataTable, cluster: number[], row: any) => {
    const keys = dataTable.columnNames;

    for (let i = 0; i < keys.length; ++i) {
        row[keys[i]] = 0;
    }

    const dataRow: any = {};
    for (let i = 0; i < cluster.length; ++i) {
        dataTable.getRow(cluster[i], dataRow);

        for (let j = 0; j < keys.length; ++j) {
            const key = keys[j];
            row[key] += dataRow[key];
        }
    }

    if (cluster.length > 0) {
        for (let i = 0; i < keys.length; ++i) {
            row[keys[i]] /= cluster.length;
        }
    }
};

const clusterKdTreeCpu = (points: DataTable, centroids: DataTable, labels: Uint32Array) => {
    const kdTree = new KdTree(centroids);

    // construct a kdtree over the centroids so we can find the nearest quickly
    const point = new Float32Array(points.numColumns);
    const row: any = {};

    // assign each point to the nearest centroid
    for (let i = 0; i < points.numRows; ++i) {
        points.getRow(i, row);
        points.columns.forEach((c, i) => {
            point[i] = row[c.name];
        });

        const a = kdTree.findNearest(point);

        labels[i] = a.index;
    }
};

const groupLabels = (labels: Uint32Array, k: number) => {
    const clusters: number[][] = [];

    for (let i = 0; i < k; ++i) {
        clusters[i] = [];
    }

    for (let i = 0; i < labels.length; ++i) {
        clusters[labels[i]].push(i);
    }

    return clusters;
};

// Exact squared-Euclidean nearest centroid search on CPU with deterministic lowest-index tie breaking.
const assignNearestExactCpu = (points: DataTable, centroids: DataTable, labels: Uint32Array) => {
    const numPoints = points.numRows;
    const numCentroids = centroids.numRows;
    const dims = points.numColumns;
    if (numPoints === 0 || numCentroids === 0) return;

    const pCols = points.columns.map(c => c.data);
    const cCols = centroids.columns.map(c => c.data);

    // Pack centroids row-major so inner distance loop stays cache-friendly.
    const cFlat = new Float32Array(numCentroids * dims);
    for (let c = 0; c < numCentroids; ++c) {
        const base = c * dims;
        for (let d = 0; d < dims; ++d) {
            cFlat[base + d] = cCols[d][c];
        }
    }

    const pt = new Float32Array(dims);
    for (let i = 0; i < numPoints; ++i) {
        for (let d = 0; d < dims; ++d) {
            pt[d] = pCols[d][i];
        }

        let bestIdx = 0;
        let bestDist = Infinity;
        for (let c = 0; c < numCentroids; ++c) {
            const base = c * dims;
            let dist = 0;
            for (let d = 0; d < dims; ++d) {
                const diff = pt[d] - cFlat[base + d];
                dist += diff * diff;
            }
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = c;
            }
        }
        labels[i] = bestIdx;
    }
};

/**
 * Assigns each row in `points` to its exact nearest entry in `centroids` (squared Euclidean distance).
 * Deterministic across runs (lowest centroid index breaks exact ties).
 *
 * @param points - Input rows to assign.
 * @param centroids - Palette centroids table.
 * @param device - Optional PlayCanvas GraphicsDevice for GPU assignment.
 * @returns Nearest centroid index per row.
 */
const assignNearest = async (
    points: DataTable,
    centroids: DataTable,
    device?: GraphicsDevice
): Promise<Uint32Array> => {
    const labels = new Uint32Array(points.numRows);
    if (points.numRows === 0 || centroids.numRows === 0) {
        return labels;
    }

    if (device) {
        const gpuClustering = new GpuClustering(device, points.numColumns, centroids.numRows);
        try {
            await gpuClustering.execute(points, centroids, labels);
        } finally {
            gpuClustering.destroy();
        }
    } else {
        assignNearestExactCpu(points, centroids, labels);
    }

    return labels;
};

const kmeans = async (
    points: DataTable,
    k: number,
    iterations: number,
    device?: GraphicsDevice,
    seed?: number
) => {
    // too few data points
    if (points.numRows < k) {
        return {
            centroids: points.clone(),
            // use a typed array here so downstream code can rely on
            // labels supporting subarray(), even in this early-return
            // path used for very small datasets.
            labels: new Uint32Array(points.numRows).map((_, i) => i)
        };
    }

    const rng = seed === undefined ? Math.random : mulberry32(seed);
    const row: any = {};

    // construct centroids data table and assign initial values
    const centroids = new DataTable(points.columns.map(c => new Column(c.name, new Float32Array(k))));
    if (points.numColumns === 1) {
        initializeCentroids1D(points, centroids);
    } else {
        initializeCentroids(points, centroids, row, rng);
    }

    const gpuClustering = device && new GpuClustering(device, points.numColumns, k);
    const labels = new Uint32Array(points.numRows);

    let converged = false;
    let steps = 0;

    logger.debug(`running k-means clustering: dims=${points.numColumns} points=${points.numRows} clusters=${k} iterations=${iterations}`);

    const bar = logger.bar('k-means', iterations);
    try {
        while (!converged) {
            if (gpuClustering) {
                await gpuClustering.execute(points, centroids, labels);
            } else if (seed !== undefined && points.numColumns > 8) {
                assignNearestExactCpu(points, centroids, labels);
            } else {
                clusterKdTreeCpu(points, centroids, labels);
            }

            // calculate the new centroid positions
            const groups = groupLabels(labels, k);
            for (let i = 0; i < centroids.numRows; ++i) {
                if (groups[i].length === 0) {
                    // re-seed this centroid to a random point to avoid zero vector
                    const idx = Math.floor(rng() * points.numRows);
                    points.getRow(idx, row);
                    centroids.setRow(i, row);
                } else {
                    calcAverage(points, groups[i], row);
                    centroids.setRow(i, row);
                }
            }

            steps++;

            if (steps >= iterations) {
                converged = true;
            }

            bar.tick();
        }

        // Re-assign labels against final centroids when seeded so every row takes its exact nearest entry.
        if (seed !== undefined) {
            if (gpuClustering) {
                await gpuClustering.execute(points, centroids, labels);
            } else {
                assignNearestExactCpu(points, centroids, labels);
            }
        }
    } catch (e) {
        gpuClustering?.destroy();
        throw e;
    }

    bar.end();
    gpuClustering?.destroy();

    return { centroids, labels };
};

export { assignNearest, kmeans };
