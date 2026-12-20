#include <algorithm>
#include "cusimp_free.h"
#include "thrust/device_ptr.h"
#include "thrust/sort.h"
#include "thrust/fill.h"
#include <math.h>
#include <iostream>
#include "bvh/self_intersect.cuh"
#include <fstream>
#include <thrust/shuffle.h>
#include <thrust/random.h>

namespace cusimp_free
{
    constexpr const int BLOCK_SIZE = 512;
    constexpr const float COST_RANGE = 10.0;
    // Triangle quality floor for collapses (quality = 4*sqrt(3)*area / sum of
    // squared edge lengths; a triangle whose smallest angle is 10 degrees
    // scores about 0.2-0.3). A collapse is rejected when its worst new
    // triangle is below min(effective_quality_floor(threshold), worst triangle
    // it replaces). The floor relaxes to zero as the cost threshold rises so
    // that high-threshold passes can still reach the face target.
#ifndef PAMO_QUALITY_FLOOR
#define PAMO_QUALITY_FLOOR 0.2f
#endif
    constexpr const float QUALITY_FLOOR = PAMO_QUALITY_FLOOR;
    constexpr const float QUALITY_FLOOR_FULL_BELOW = 0.25f; // threshold <= 0.25: full 0.2
    constexpr const float QUALITY_FLOOR_ZERO_AT = 4.0f;     // threshold >= 4.0: no floor
    // R=256 remeshes have ~109k vertices, R=512 ~598k. The quality floor
    // protects coarse R=256 runs; on the high-resolution R=512 remesh it
    // makes simplification drift from the source (missing thin features), so
    // the high-resolution path disables it.
    constexpr const unsigned HIGH_RES_REMESH_MIN_PTS = 250000u;

    bool check_cuda_result(cudaError_t code, const char *file, int line)
    {
        if (code == cudaSuccess)
            return true;

        fprintf(stderr, "CUDA error %u: %s (%s:%d)\n", unsigned(code), cudaGetErrorString(code), file,
                line);
        return false;
    }

#define CHECK_CUDA(code) check_cuda_result(code, __FILE__, __LINE__);

    template <typename T>
    inline __device__ __host__ T min(T a, T b) { return a < b ? a : b; }
    template <typename T>
    inline __device__ __host__ T max(T a, T b) { return a > b ? a : b; }
    template <typename T>
    inline __device__ __host__ T clamp(T x, T a, T b) { return min(max(a, x), b); }

    __device__ inline float effective_quality_floor(float threshold, unsigned initial_n_pts)
    {
        if (initial_n_pts >= HIGH_RES_REMESH_MIN_PTS)
            return 0.0f;
        float t = clamp((threshold - QUALITY_FLOOR_FULL_BELOW) /
                        (QUALITY_FLOOR_ZERO_AT - QUALITY_FLOOR_FULL_BELOW), 0.0f, 1.0f);
        return QUALITY_FLOOR * (1.0f - t);
    }

    void CUSimp_Free::ensure_temp_storage_size(size_t size)
    {
        if (size > allocated_temp_storage_size)
        {
            allocated_temp_storage_size = size_t(size + size / 5);
            // fprintf(stderr, "allocated_temp_storage_size %ld\n", allocated_temp_storage_size);
            CHECK_CUDA(cudaFree(temp_storage));
            CHECK_CUDA(cudaMalloc((void **)&temp_storage, allocated_temp_storage_size));
        }
    }

    void CUSimp_Free::ensure_pts_storage_size(size_t point_count)
    {
        if (point_count > allocated_pts)
        {
            allocated_pts = size_t(point_count + point_count / 5);
            // fprintf(stderr, "allocated_pts %ld\n", allocated_pts);
            CHECK_CUDA(cudaFree(points));
            CHECK_CUDA(
                cudaMalloc((void **)&points, (allocated_pts + 1) * sizeof(Vertex<float>)));

            CHECK_CUDA(cudaFree(pts_occ));
            CHECK_CUDA(
                cudaMalloc((void **)&pts_occ, (allocated_pts + 1) * sizeof(int)));

            CHECK_CUDA(cudaFree(pts_map));
            CHECK_CUDA(
                cudaMalloc((void **)&pts_map, (allocated_pts + 1) * sizeof(int)));
            // restore buffer
            CHECK_CUDA(cudaFree(original_points));
            CHECK_CUDA(
                cudaMalloc((void **)&original_points, (allocated_pts + 1) * sizeof(Vertex<float>)));

            CHECK_CUDA(cudaFree(vertices_undo_list));
            CHECK_CUDA(
                cudaMalloc((void **)&vertices_undo_list, (allocated_pts + 1) * sizeof(int)));
            
            CHECK_CUDA(cudaFree(tmp_vertices_undo_list));
            CHECK_CUDA(
                cudaMalloc((void **)&tmp_vertices_undo_list, (allocated_pts + 1) * sizeof(int)));

            CHECK_CUDA(cudaFree(vertices_invalid_list));
            CHECK_CUDA(
                cudaMalloc((void **)&vertices_invalid_list, (allocated_pts + 1) * sizeof(int)));

            CHECK_CUDA(cudaFree(vertices_invalid_table));
            CHECK_CUDA(
                cudaMalloc((void **)&vertices_invalid_table, (allocated_pts + 1) * sizeof(bool)));
        }
    }

    void CUSimp_Free::ensure_tris_storage_size(size_t tris_count)
    {
        if (tris_count > allocated_tris)
        {
            allocated_tris = size_t(tris_count + tris_count / 5);
            // fprintf(stderr, "allocated_tris %ld\n", allocated_tris);
            CHECK_CUDA(cudaFree(triangles));
            CHECK_CUDA(
                cudaMalloc((void **)&triangles, (allocated_tris + 1) * sizeof(Triangle<int>)));
            // buffer
            CHECK_CUDA(cudaFree(original_tris));
            CHECK_CUDA(
                cudaMalloc((void **)&original_tris, (allocated_tris + 1) * sizeof(Triangle<int>)));

            CHECK_CUDA(cudaMalloc((void **)&intersected_triangle_idx, 2 * (allocated_tris + 1) * sizeof(unsigned int)));
            
            // memory for bvh construction and self intersection check
            selfx::ensure_bvh_storage_size(this);
        }
    }

    void CUSimp_Free::ensure_near_count_storage_size(size_t point_count)
    {
        if (point_count > allocated_near_count)
        {
            allocated_near_count = size_t(point_count + point_count / 5);
            // fprintf(stderr, "allocated_near_count %ld\n", allocated_near_count);
            CHECK_CUDA(cudaFree(first_near_tris));
            CHECK_CUDA(
                cudaMalloc((void **)&first_near_tris, (allocated_near_count + 1) * sizeof(int)));
        }
    }

    void CUSimp_Free::ensure_near_tris_storage_size(size_t near_tri_count)
    {
        if (near_tri_count > allocated_near_tris)
        {
            allocated_near_tris = size_t(near_tri_count + near_tri_count / 5);
            // fprintf(stderr, "allocated_near_tris %ld\n", allocated_near_tris);
            CHECK_CUDA(cudaFree(near_tris));
            CHECK_CUDA(
                cudaMalloc((void **)&near_tris, (allocated_near_tris + 1) * sizeof(int)));
        }
    }

    void CUSimp_Free::ensure_near_offset_storage_size(size_t point_count)
    {
        if (point_count > allocated_near_offset)
        {
            allocated_near_offset = size_t(point_count + point_count / 5);
            // fprintf(stderr, "allocated_near_offset %ld\n", allocated_near_offset);
            CHECK_CUDA(cudaFree(near_offset));
            CHECK_CUDA(
                cudaMalloc((void **)&near_offset, (allocated_near_offset + 1) * sizeof(int)));
        }
    }

    void CUSimp_Free::ensure_edge_count_storage_size(size_t tris_count)
    {
        if (tris_count > allocated_edge_count)
        {
            allocated_edge_count = size_t(tris_count + tris_count / 5);
            // fprintf(stderr, "allocated_edge_count %ld\n", allocated_edge_count);
            CHECK_CUDA(cudaFree(first_edge));
            CHECK_CUDA(
                cudaMalloc((void **)&first_edge, (allocated_edge_count + 1) * sizeof(int)));
        }
    }

    void CUSimp_Free::ensure_edge_storage_size(size_t edge_count)
    {
        if (edge_count > allocated_edge)
        {
            allocated_edge = size_t(edge_count + edge_count / 5);
            // fprintf(stderr, "allocated_edge %ld\n", allocated_edge);
            CHECK_CUDA(cudaFree(edges));
            CHECK_CUDA(
                cudaMalloc((void **)&edges, (allocated_edge + 1) * sizeof(Edge<int>)));
        }
    }

    void CUSimp_Free::ensure_vert_Q_storage_size(size_t point_count)
    {
        if (point_count > allocated_vert_Q)
        {
            allocated_vert_Q = size_t(point_count + point_count / 5);
            // fprintf(stderr, "allocated_vert_Q %ld\n", allocated_vert_Q);
            CHECK_CUDA(cudaFree(vert_Q));
            CHECK_CUDA(cudaFree(original_vert_Q));
            CHECK_CUDA(
                cudaMalloc((void **)&vert_Q, (allocated_vert_Q + 1) * sizeof(Mat4x4<float>)));
            CHECK_CUDA(
                cudaMalloc((void **)&original_vert_Q, (allocated_vert_Q + 1) * sizeof(Mat4x4<float>)));
        }
    }

    void CUSimp_Free::ensure_edge_cost_storage_size(size_t edge_count)
    {
        if (edge_count > allocated_edge_cost)
        {
            allocated_edge_cost = size_t(edge_count + edge_count / 5);
            // fprintf(stderr, "allocated_edge_cost %ld\n", allocated_edge_cost);
            CHECK_CUDA(cudaFree(edge_cost));
            CHECK_CUDA(
                cudaMalloc((void **)&edge_cost, (allocated_edge_cost + 1) * sizeof(uint32_t)));

            CHECK_CUDA(cudaFree(original_edge_cost));
            CHECK_CUDA(
                cudaMalloc((void **)&original_edge_cost, (allocated_edge_cost + 1) * sizeof(uint32_t)));
        }
    }

    void CUSimp_Free::ensure_tri_min_cost_storage_size(size_t tri_count)
    {
        if (tri_count > allocated_tri_min_cost)
        {
            allocated_tri_min_cost = size_t(tri_count + tri_count / 5);
            // fprintf(stderr, "allocated_tri_min_cost %ld\n", allocated_tri_min_cost);
            CHECK_CUDA(cudaFree(tri_min_cost));
            CHECK_CUDA(
                cudaMalloc((void **)&tri_min_cost, (allocated_tri_min_cost + 1) * sizeof(uint64_cu)));
        }
    }

    __device__
    inline bool is_same_coord(Vertex<float> p, Vertex<float>q){
        return p.x==q.x && p.y==q.y && p.z==q.z;
    }

    __device__
    inline bool detect_line_idx_cu(int i, int j, int k){
        return i==j || j==k || k==i;
    }

    __global__ void remove_invalid_faces(CUSimp_Free sp)
    {
        int tri_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (tri_index >= sp.n_tris)
            return;
        Triangle<int> tri = sp.triangles[tri_index];
        if (tri.i == -1 && tri.j == -1 && tri.k == -1)
            return;

        if(detect_line_idx_cu(sp.triangles[tri_index].i, sp.triangles[tri_index].j, sp.triangles[tri_index].k)){
            sp.triangles[tri_index].i = sp.triangles[tri_index].j = sp.triangles[tri_index].k = -1;
            return;
        }
        return;
    }

    __global__ void remove_line_edge_collapse(CUSimp_Free sp){
        int edge_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (edge_index >= sp.n_edges)
            return;
        // if(index >= *sp.n_collapsed) return;
        Edge<int> edge = sp.edges[edge_index];
        Vertex<float> p = sp.points[edge.u];
        Vertex<float> q = sp.points[edge.v];
        if(!is_same_coord(p,q)) return;

        // collapsing start
        int pos = atomicAdd(sp.n_collapsed, 1);
        sp.collapsed_edge_idx[pos] = edge_index;
        sp.points[edge.v] = {0, 0, 0};
        sp.pts_occ[edge.v] = 0;
        int first = sp.first_near_tris[edge.u];
        int last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i == edge.v || sp.triangles[sp.near_tris[i]].j == edge.v || sp.triangles[sp.near_tris[i]].k == edge.v)
            {
                sp.triangles[sp.near_tris[i]].i = sp.triangles[sp.near_tris[i]].j = sp.triangles[sp.near_tris[i]].k = -1;
            }
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i == edge.u || sp.triangles[sp.near_tris[i]].j == edge.u || sp.triangles[sp.near_tris[i]].k == edge.u)
            {
                sp.triangles[sp.near_tris[i]].i = sp.triangles[sp.near_tris[i]].j = sp.triangles[sp.near_tris[i]].k = -1;
            }
            else if (sp.triangles[sp.near_tris[i]].i == edge.v)
                sp.triangles[sp.near_tris[i]].i = edge.u;
            else if (sp.triangles[sp.near_tris[i]].j == edge.v)
                sp.triangles[sp.near_tris[i]].j = edge.u;
            else if (sp.triangles[sp.near_tris[i]].k == edge.v)
                sp.triangles[sp.near_tris[i]].k = edge.u;
        }
    }

    __global__ void count_near_tris_kernel(CUSimp_Free sp)
    {
        int tri_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (tri_index >= sp.n_tris)
            return;

        Triangle<int> tri = sp.triangles[tri_index];
        if (tri.i == -1 && tri.j == -1 && tri.k == -1)
            return;

        atomicAdd(&sp.first_near_tris[tri.i], 1);
        atomicAdd(&sp.first_near_tris[tri.j], 1);
        atomicAdd(&sp.first_near_tris[tri.k], 1);
    }

    __global__ void create_near_tris_kernel(CUSimp_Free sp)
    {
        int tri_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (tri_index >= sp.n_tris)
            return;

        Triangle<int> tri = sp.triangles[tri_index];
        if (tri.i == -1 && tri.j == -1 && tri.k == -1)
            return;

        sp.near_tris[sp.first_near_tris[tri.i] + atomicAdd(&sp.near_offset[tri.i], 1)] = tri_index;
        sp.near_tris[sp.first_near_tris[tri.j] + atomicAdd(&sp.near_offset[tri.j], 1)] = tri_index;
        sp.near_tris[sp.first_near_tris[tri.k] + atomicAdd(&sp.near_offset[tri.k], 1)] = tri_index;
    }

    // Sort each vertex's incident triangle list by triangle index. The atomic
    // append order varies between runs; sorting makes quadric and cost sums
    // reproducible (and thus the whole simplification deterministic).
    __global__ void sort_near_tris_kernel(CUSimp_Free sp)
    {
        int pt_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (pt_index >= sp.n_pts)
            return;
        int first = sp.first_near_tris[pt_index];
        int last = sp.first_near_tris[pt_index + 1];
        for (int i = first + 1; i < last; ++i)
        {
            int x = sp.near_tris[i];
            int j = i - 1;
            while (j >= first && sp.near_tris[j] > x)
            {
                sp.near_tris[j + 1] = sp.near_tris[j];
                --j;
            }
            sp.near_tris[j + 1] = x;
        }
    }

    __global__ void count_edge_kernel(CUSimp_Free sp)
    {
        int tri_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (tri_index >= sp.n_tris)
            return;

        Triangle<int> tri = sp.triangles[tri_index];
        if (tri.i == -1 && tri.j == -1 && tri.k == -1)
            return;
        sp.first_edge[tri_index] += (tri.i > tri.j) + (tri.j > tri.k) + (tri.k > tri.i);
    }

    __global__ void create_edge_kernel(CUSimp_Free sp)
    {
        int tri_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (tri_index >= sp.n_tris)
            return;

        Triangle<int> tri = sp.triangles[tri_index];
        if (tri.i == -1 && tri.j == -1 && tri.k == -1)
            return;

        int first = sp.first_edge[tri_index];
        if (tri.i > tri.j)
            sp.edges[first++] = {int(tri.j), int(tri.i)};
        if (tri.j > tri.k)
            sp.edges[first++] = {int(tri.k), int(tri.j)};
        if (tri.k > tri.i)
            sp.edges[first++] = {int(tri.i), int(tri.k)};
    }

    __device__ Vec4<float> tri2plane(Vertex<float> const *points, Triangle<int> tri)
    {
        Vertex<float> v0 = points[tri.i];
        Vertex<float> v1 = points[tri.j];
        Vertex<float> v2 = points[tri.k];
        Vertex<float> normal = (v1 - v0).cross(v2 - v0);
        normal /= normal.norm();
        float offset = -normal.dot(v0);
        return {normal.x, normal.y, normal.z, offset};
    }

    __global__ void compute_vert_Q_kernel(CUSimp_Free sp)
    {
        int pt_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (pt_index >= sp.n_pts)
            return;
        // printf("pt_index %d sp.n_pts %d\n", pt_index, sp.n_pts);

        int first = sp.first_near_tris[pt_index];
        int last = sp.first_near_tris[pt_index + 1];
        Mat4x4<float> Kp{0};
        for (int i = first; i < last; ++i)
        {
            Vec4<float> p = tri2plane(sp.points, sp.triangles[sp.near_tris[i]]);
            Mat4x4<float> temp = p.dot_T(p);
            Kp += p.dot_T(p);
            // printf("p %f %f %f %f\ntemp %f %f %f %f\n %f %f %f %f\n %f %f %f %f\n %f %f %f %f\n\n", p.x, p.y, p.z, p.w, temp.m00, temp.m01, temp.m02, temp.m03, temp.m10, temp.m11, temp.m12, temp.m13, temp.m20, temp.m21, temp.m22, temp.m23, temp.m30, temp.m31, temp.m32, temp.m33);
        }
        sp.vert_Q[pt_index] = Kp;
    }

    // Quadric error v^T Q v of point p, in double.
    __device__ double quadric_error(Mat4x4<float> const &Q, double px, double py, double pz)
    {
        double a = Q.m00 * px + Q.m10 * py + Q.m20 * pz + Q.m30;
        double b = Q.m01 * px + Q.m11 * py + Q.m21 * pz + Q.m31;
        double c = Q.m02 * px + Q.m12 * py + Q.m22 * pz + Q.m32;
        double d = Q.m03 * px + Q.m13 * py + Q.m23 * pz + Q.m33;
        return a * px + b * py + c * pz + d;
    }

    // Position of the merged vertex when collapsing (v0, v1) with summed
    // quadric Q (Garland-Heckbert). Solve (A + ridge I) x = -(b - ridge mid)
    // with a small isotropic ridge relative to trace(A); this also handles
    // the rank-deficient quadrics of flat panels and creases by projecting
    // onto the fitted plane instead of falling back to the midpoint. Accept
    // the solution when it stays within QEM_MAX_OFFSET edge lengths of the
    // midpoint. Otherwise take the cheapest of the two endpoints and the
    // midpoint, which keeps vertices on planes and creases instead of cutting
    // corners. The cost and collapse kernels call this with the same inputs,
    // so they agree on the point.
    __device__ Vertex<float> collapse_placement(Mat4x4<float> const &Q, Vertex<float> v0, Vertex<float> v1)
    {
        const double QEM_RIDGE = 1e-2;   // relative to trace(A)
        const double QEM_MAX_OFFSET = 0.5; // edge lengths from midpoint
        Vertex<float> mid = (v0 + v1) / 2;
        double a00 = Q.m00, a01 = Q.m01, a02 = Q.m02;
        double a11 = Q.m11, a12 = Q.m12, a22 = Q.m22;
        double b0 = Q.m03, b1 = Q.m13, b2 = Q.m23;
        double trace = a00 + a11 + a22;
        bool solve = false;
        double x = 0, y = 0, z = 0;
        if (trace > 0)
        {
            double ridge = QEM_RIDGE * trace;
            double m00 = a00 + ridge, m11 = a11 + ridge, m22 = a22 + ridge;
            double r0 = -(b0 - ridge * mid.x);
            double r1 = -(b1 - ridge * mid.y);
            double r2 = -(b2 - ridge * mid.z);
            double rc00 = m11 * m22 - a12 * a12;
            double rc01 = a02 * a12 - a01 * m22;
            double rc02 = a01 * a12 - a02 * m11;
            double rdet = m00 * rc00 + a01 * rc01 + a02 * rc02;
            if (rdet != 0.0)
            {
                double c11 = m00 * m22 - a02 * a02;
                double c12 = a01 * a02 - m00 * a12;
                double c22 = m00 * m11 - a01 * a01;
                double inv = 1.0 / rdet;
                x = inv * (rc00 * r0 + rc01 * r1 + rc02 * r2);
                y = inv * (rc01 * r0 + c11 * r1 + c12 * r2);
                z = inv * (rc02 * r0 + c12 * r1 + c22 * r2);
                solve = true;
            }
        }
        if (solve)
        {
            double dx = x - mid.x, dy = y - mid.y, dz = z - mid.z;
            double len = (v0 - v1).norm();
            double lim = QEM_MAX_OFFSET * len;
            if (isfinite(x) && isfinite(y) && isfinite(z) && dx * dx + dy * dy + dz * dz <= lim * lim)
                return {float(x), float(y), float(z)};
        }
        double e_mid = quadric_error(Q, mid.x, mid.y, mid.z);
        double e0 = quadric_error(Q, v0.x, v0.y, v0.z);
        double e1 = quadric_error(Q, v1.x, v1.y, v1.z);
        if (e0 < e_mid && e0 <= e1)
            return v0;
        if (e1 < e_mid)
            return v1;
        return mid;
    }

    // Triangle shape quality 4*sqrt(3)*area / (sum of squared edge lengths):
    // 1 for an equilateral triangle, 0 for a degenerate one.
    __device__ float triangle_quality(Vertex<float> p0, Vertex<float> p1, Vertex<float> p2)
    {
        Vertex<float> e1 = p1 - p0;
        Vertex<float> e2 = p2 - p0;
        Vertex<float> e3 = p2 - p1;
        float l2 = e1.dot(e1) + e2.dot(e2) + e3.dot(e3);
        float twice_area = e1.cross(e2).norm();
        return clamp(2.0f * sqrt(3.0f) * twice_area / (l2 + 1e-12f), 0.0f, 1.0f);
    }

    __global__ void compute_edge_cost_kernel(CUSimp_Free sp, bool is_stuck)
    {
        int edge_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (edge_index >= sp.n_edges)
            return;
        // printf("edge_index %d sp.n_edges %d\n", edge_index, sp.n_edges);

        Edge<int> edge = sp.edges[edge_index];
        Vertex<float> v0 = sp.points[edge.u];
        Vertex<float> v1 = sp.points[edge.v];
        int idx_v0 = edge.u;
        int idx_v1 = edge.v;

        if (sp.vertices_invalid_table[idx_v0] && sp.vertices_invalid_table[idx_v1])
        {
            sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
            //printf("max cost %d %d\n", idx_v0, idx_v1);
            return;
        }

        // Costs are always recomputed: the edge list is rebuilt (and the
        // triangles shuffled) every call, so the cost buffer holds other
        // edges' values from the previous call. Being stuck only changes
        // which vertices are invalid (the undo list accumulates; see
        // forward), and that is applied above.
        (void)is_stuck;

        // check if the collapse is valid
        int dup_num = 0;
        for (int i = sp.first_near_tris[edge.u]; i < sp.first_near_tris[edge.u + 1]; ++i)
        {
            int idx_u;
            // edge i-j; j-k; k-i
            if (sp.triangles[sp.near_tris[i]].i == edge.u)
                idx_u = sp.triangles[sp.near_tris[i]].j;
            else if (sp.triangles[sp.near_tris[i]].j == edge.u)
                idx_u = sp.triangles[sp.near_tris[i]].k;
            else if (sp.triangles[sp.near_tris[i]].k == edge.u)
                idx_u = sp.triangles[sp.near_tris[i]].i;
            else
                printf("error1\n");
            for (int j = sp.first_near_tris[edge.v]; j < sp.first_near_tris[edge.v + 1]; ++j)
            {
                int idx_v;
                // edge i-j; j-k; k-i
                if (sp.triangles[sp.near_tris[j]].i == edge.v)
                    idx_v = sp.triangles[sp.near_tris[j]].j;
                else if (sp.triangles[sp.near_tris[j]].j == edge.v)
                    idx_v = sp.triangles[sp.near_tris[j]].k;
                else if (sp.triangles[sp.near_tris[j]].k == edge.v)
                    idx_v = sp.triangles[sp.near_tris[j]].i;
                else
                    printf("error2\n");
                if (idx_u == idx_v)
                    dup_num++;
                if (dup_num > 2)
                {
                    sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
                    return;
                }
            }
        }
        if (dup_num != 2)
        {
            // Link condition fails (or a boundary edge): never collapse. The
            // cost buffer is reused across calls with a rebuilt edge list, so
            // leaving it unwritten would keep another edge's stale cost.
            sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
            return;
        }

        // compute near edge length
        float edge_len = 0;
        int num_edge = 0;
        for (int i = sp.first_near_tris[edge.u]; i < sp.first_near_tris[edge.u + 1]; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i > sp.triangles[sp.near_tris[i]].j)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].i] - sp.points[sp.triangles[sp.near_tris[i]].j]).norm();
                num_edge++;
            }
            if (sp.triangles[sp.near_tris[i]].j > sp.triangles[sp.near_tris[i]].k)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].j] - sp.points[sp.triangles[sp.near_tris[i]].k]).norm();
                num_edge++;
            }
            if (sp.triangles[sp.near_tris[i]].k > sp.triangles[sp.near_tris[i]].i)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].k] - sp.points[sp.triangles[sp.near_tris[i]].i]).norm();
                num_edge++;
            }
        }
        for (int i = sp.first_near_tris[edge.v]; i < sp.first_near_tris[edge.v + 1]; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i > sp.triangles[sp.near_tris[i]].j)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].i] - sp.points[sp.triangles[sp.near_tris[i]].j]).norm();
                num_edge++;
            }
            if (sp.triangles[sp.near_tris[i]].j > sp.triangles[sp.near_tris[i]].k)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].j] - sp.points[sp.triangles[sp.near_tris[i]].k]).norm();
                num_edge++;
            }
            if (sp.triangles[sp.near_tris[i]].k > sp.triangles[sp.near_tris[i]].i)
            {
                edge_len += (sp.points[sp.triangles[sp.near_tris[i]].k] - sp.points[sp.triangles[sp.near_tris[i]].i]).norm();
                num_edge++;
            }
        }
        edge_len = edge_len / num_edge / sp.edge_s * sp.tres;
        // printf("edge_len %f\n", edge_len);

        // compute edge length
        edge_len = edge_len + (v0 - v1).norm() / sp.edge_s * sp.tres;

        Mat4x4<float> Q = sp.vert_Q[edge.u] + sp.vert_Q[edge.v];
        Vertex<float> v = collapse_placement(Q, v0, v1);

        // compute skinny triangle cost Q_a
        // test if the triangle normal is flipped
        float Q_a = 0;
        int num_tri = 0;
        float q_new_min = 1.0f, q_old_min = 1.0f;
        for (int i = sp.first_near_tris[edge.u]; i < sp.first_near_tris[edge.u + 1]; ++i)
        {
            Triangle<int> old_tri = sp.triangles[sp.near_tris[i]];
            // if the triangle is shared by edge.u and edge.v, skip
            if (old_tri.i == edge.v || old_tri.j == edge.v || old_tri.k == edge.v)
                continue;

            Vertex<float> old_v0 = sp.points[old_tri.i];
            Vertex<float> old_v1 = sp.points[old_tri.j];
            Vertex<float> old_v2 = sp.points[old_tri.k];

            Vertex<float> new_v0 = sp.points[old_tri.i];
            Vertex<float> new_v1 = sp.points[old_tri.j];
            Vertex<float> new_v2 = sp.points[old_tri.k];

            // replace edge.u with v
            if (old_tri.i == edge.u)
                new_v0 = v;
            if (old_tri.j == edge.u)
                new_v1 = v;
            if (old_tri.k == edge.u)
                new_v2 = v;

            Vertex<float> old_normal = (old_v1 - old_v0).cross(old_v2 - old_v0);
            Vertex<float> new_normal = (new_v1 - new_v0).cross(new_v2 - new_v0);
            float old_len = old_normal.norm();
            float new_len = new_normal.norm();
            if (!(old_len > 0.0f) || !(new_len > 0.0f))
            {
                sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
                return;
            }
            old_normal /= old_len;
            new_normal /= new_len;

            // if the normal is flipped, invalid collapse
            if (old_normal.dot(new_normal) < 0)
            {
                sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
                return;
            }

            // compute the area of the new triangle
            float q_new = triangle_quality(new_v0, new_v1, new_v2);
            q_new_min = min(q_new_min, q_new);
            q_old_min = min(q_old_min, triangle_quality(old_v0, old_v1, old_v2));
            Q_a += 1.0f - q_new;
            num_tri++;
        }

        for (int i = sp.first_near_tris[edge.v]; i < sp.first_near_tris[edge.v + 1]; ++i)
        {
            Triangle<int> old_tri = sp.triangles[sp.near_tris[i]];
            // if the triangle is shared by edge.u and edge.v, skip
            if (old_tri.i == edge.u || old_tri.j == edge.u || old_tri.k == edge.u)
                continue;

            Vertex<float> old_v0 = sp.points[old_tri.i];
            Vertex<float> old_v1 = sp.points[old_tri.j];
            Vertex<float> old_v2 = sp.points[old_tri.k];

            Vertex<float> new_v0 = sp.points[old_tri.i];
            Vertex<float> new_v1 = sp.points[old_tri.j];
            Vertex<float> new_v2 = sp.points[old_tri.k];

            // replace edge.v with v
            if (old_tri.i == edge.v)
                new_v0 = v;
            if (old_tri.j == edge.v)
                new_v1 = v;
            if (old_tri.k == edge.v)
                new_v2 = v;

            Vertex<float> old_normal = (old_v1 - old_v0).cross(old_v2 - old_v0);
            Vertex<float> new_normal = (new_v1 - new_v0).cross(new_v2 - new_v0);
            float old_len = old_normal.norm();
            float new_len = new_normal.norm();
            if (!(old_len > 0.0f) || !(new_len > 0.0f))
            {
                sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
                return;
            }
            old_normal /= old_len;
            new_normal /= new_len;

            // if the normal is flipped, invalid collapse
            if (old_normal.dot(new_normal) < 0)
            {
                sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
                return;
            }

            // compute the area of the new triangle
            float q_new = triangle_quality(new_v0, new_v1, new_v2);
            q_new_min = min(q_new_min, q_new);
            q_old_min = min(q_old_min, triangle_quality(old_v0, old_v1, old_v2));
            Q_a += 1.0f - q_new;
            num_tri++;
        }
        
        // Quality floor: the collapse must not make the worst triangle around
        // it worse than both the floor and what was already there.
        float quality_floor = effective_quality_floor(sp.tres, sp.initial_n_pts);
        if (q_new_min < min(quality_floor, q_old_min))
        {
            sp.edge_cost[edge_index] = std::numeric_limits<uint32_t>::max();
            return;
        }

        // weight
        const float SKINNY_TRIANGLE_PENALTY = 5.0f;
        Q_a = SKINNY_TRIANGLE_PENALTY * Q_a;

        Vec4<float> v4 = {v.x, v.y, v.z, 1};
        float cost = Q.vTMv(v4) / (sp.edge_s * sp.edge_s);
        // The quadric and edge-length terms decide whether an edge may
        // collapse (total <= threshold). The skinny-triangle term only ranks
        // edges that pass, so it must not block a collapse on its own (with
        // its weight of 5 it would demand an average post-collapse triangle
        // quality above 0.8). For a passing edge it is scaled into the
        // headroom between the geometric cost and the threshold, which keeps
        // costs distinct: capping them all at the threshold made them tie,
        // and the edge-index tie-break then let almost no edge be a local
        // minimum of its neighbourhood.
        float geometric = cost + edge_len;
        float skinny = Q_a / (SKINNY_TRIANGLE_PENALTY * num_tri); // mean (1 - quality), in [0, 1]
        float total = geometric + Q_a / num_tri * sp.tres;
        if (geometric <= sp.tres)
            total = geometric + 0.999f * (sp.tres - geometric) * skinny;
        sp.edge_cost[edge_index] = uint32_t(clamp(total, 0.0f, COST_RANGE) / COST_RANGE * std::numeric_limits<uint32_t>::max());
    }

    __global__ void propagate_edge_cost_kernel(CUSimp_Free sp)
    {
        uint32_t edge_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (edge_index >= sp.n_edges)
            return;

        Edge<int> edge = sp.edges[edge_index];
        uint64_cu cost = (((uint64_cu)sp.edge_cost[edge_index]) << 32) | edge_index;
        // printf("cost %llu edge_index %d, ((uint64_cu)edge_index) << 32 %llu, sp.edge_cost[edge_index] %u \n", cost, edge_index, ((uint64_cu)edge_index) << 32, sp.edge_cost[edge_index]);

        int first = sp.first_near_tris[edge.u];
        int last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            atomicMin(&sp.tri_min_cost[sp.near_tris[i]], cost);
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            atomicMin(&sp.tri_min_cost[sp.near_tris[i]], cost);
        }
    }

    __device__
    inline float3 negate_float3(float3 v) {
        return make_float3(-v.x, -v.y, -v.z);
    }

    __device__
    bool is_skinny_triangle(Vertex<float>p1, Vertex<float>q1, Vertex<float>r1){
        float3 pq = make_float3(q1.x - p1.x, q1.y - p1.y, q1.z - p1.z);
        float3 pr = make_float3(r1.x - p1.x, r1.y - p1.y, r1.z - p1.z);
        float3 qr = make_float3(r1.x - q1.x, r1.y - q1.y, r1.z - q1.z);

        float len_pq = sqrtf(dot(pq, pq));
        float len_pr = sqrtf(dot(pr, pr));
        float len_qr = sqrtf(dot(qr, qr));

        float max_length = fmaxf(len_pq, fmaxf(len_pr, len_qr));
        float3 cross_pq_pr = make_float3(
            pq.y * pr.z - pq.z * pr.y,
            pq.z * pr.x - pq.x * pr.z,
            pq.x * pr.y - pq.y * pr.x
        );
        float threshold_area = 1e-6 * max_length * max_length;
        float area = 0.5f * sqrtf(cross_pq_pr.x * cross_pq_pr.x + cross_pq_pr.y * cross_pq_pr.y + cross_pq_pr.z * cross_pq_pr.z);

        return (area < threshold_area);
    }

    __global__ void collapse_edge_kernel(CUSimp_Free sp)
    {
        int edge_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (edge_index >= sp.n_edges)
            return;
        // printf("edge_index %d\n", edge_index);
        // atomicAdd(&sp.debug[0], 1);

        Edge<int> edge = sp.edges[edge_index];
        uint64_cu cost = (((uint64_cu)sp.edge_cost[edge_index]) << 32) | edge_index;
        // printf("sp.edge_cost[edge_index] %u, sp.collapse_t %u\n", sp.edge_cost[edge_index], sp.collapse_t);
        if (sp.edge_cost[edge_index] > sp.collapse_t)
        {
            // printf("enter\n");
            return;
        }

        Vertex<float> v0 = sp.points[edge.u];
        Vertex<float> v1 = sp.points[edge.v];

        int first = sp.first_near_tris[edge.u];
        int last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            // printf("sp.near_tri[i] %d, sp.tri_min_cost[sp.near_tri[i]] %llu, cost %llu\n", sp.near_tris[i], sp.tri_min_cost[sp.near_tris[i]], cost);
            if (sp.tri_min_cost[sp.near_tris[i]] != cost)
            {
                // printf("%d edge %d - %d, sp.tri_min_cost[sp.near_tris[i]] %llu, cost %llu\n", edge_index, edge.u, edge.v, sp.tri_min_cost[sp.near_tris[i]], cost);
                return;
            }
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            // printf("sp.tri_min_cost[i] %llu, cost %llu\n", sp.tri_min_cost[i], cost);
            if (sp.tri_min_cost[sp.near_tris[i]] != cost)
            {
                // printf("%d edge %d - %d, sp.tri_min_cost[sp.near_tris[i]] %llu, cost %llu\n", edge_index, edge.u, edge.v, sp.tri_min_cost[sp.near_tris[i]], cost);
                return;
            }
        }

        // collapsing start
        int pos = atomicAdd(sp.n_collapsed, 1);
        sp.collapsed_edge_idx[pos] = edge_index;

        Mat4x4<float> Q = sp.vert_Q[edge.u] + sp.vert_Q[edge.v];
        Vertex<float> v = collapse_placement(Q, v0, v1);
        sp.points[edge.u] = v;
        sp.vert_Q[edge.u] = Q;
        sp.points[edge.v] = {0, 0, 0};
        sp.pts_occ[edge.v] = 0;
        first = sp.first_near_tris[edge.u];
        last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i == edge.v || sp.triangles[sp.near_tris[i]].j == edge.v || sp.triangles[sp.near_tris[i]].k == edge.v)
            {
                sp.triangles[sp.near_tris[i]].i = sp.triangles[sp.near_tris[i]].j = sp.triangles[sp.near_tris[i]].k = -1;
            }
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            if (sp.triangles[sp.near_tris[i]].i == edge.u || sp.triangles[sp.near_tris[i]].j == edge.u || sp.triangles[sp.near_tris[i]].k == edge.u)
            {
                sp.triangles[sp.near_tris[i]].i = sp.triangles[sp.near_tris[i]].j = sp.triangles[sp.near_tris[i]].k = -1;
            }
            else if (sp.triangles[sp.near_tris[i]].i == edge.v)
                sp.triangles[sp.near_tris[i]].i = edge.u;
            else if (sp.triangles[sp.near_tris[i]].j == edge.v)
                sp.triangles[sp.near_tris[i]].j = edge.u;
            else if (sp.triangles[sp.near_tris[i]].k == edge.v)
                sp.triangles[sp.near_tris[i]].k = edge.u;
        }



        // detect skinny and undo
        bool is_skinny = false;
        first = sp.first_near_tris[edge.u];
        last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            if(sp.triangles[sp.near_tris[i]].i == -1) continue;
            if(is_skinny_triangle(sp.points[sp.triangles[sp.near_tris[i]].i], sp.points[sp.triangles[sp.near_tris[i]].j], sp.points[sp.triangles[sp.near_tris[i]].k]))
            {
                is_skinny = true;
                break;
            }
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        if(!is_skinny){
            for (int i = first; i < last; ++i)
            {
                if(sp.triangles[sp.near_tris[i]].i == -1) continue;
                    if(is_skinny_triangle(sp.points[sp.triangles[sp.near_tris[i]].i], sp.points[sp.triangles[sp.near_tris[i]].j], sp.points[sp.triangles[sp.near_tris[i]].k]))
                    {
                        is_skinny = true;
                        break;
                    }
            }
        }
        if(is_skinny){
            // Record the endpoints so they are treated like rolled-back
            // vertices next call; otherwise the same cheapest edge wins,
            // is reverted and wins again, blocking its neighbourhood.
            {
                int spos = atomicAdd(sp.n_skinny_undo, 1);
                sp.skinny_undo_vertices[2 * spos] = edge.u;
                sp.skinny_undo_vertices[2 * spos + 1] = edge.v;
            }
            sp.pts_occ[edge.v] = 1;
            sp.points[edge.u].x = sp.original_points[edge.u].x;
            sp.points[edge.u].y = sp.original_points[edge.u].y;
            sp.points[edge.u].z = sp.original_points[edge.u].z;
            sp.points[edge.v].x = sp.original_points[edge.v].x;
            sp.points[edge.v].y = sp.original_points[edge.v].y;
            sp.points[edge.v].z = sp.original_points[edge.v].z;
            sp.vert_Q[edge.u] = sp.original_vert_Q[edge.u];
            sp.vert_Q[edge.v] = sp.original_vert_Q[edge.v];


            int first = sp.first_near_tris[edge.u];
            int last = sp.first_near_tris[edge.u + 1];
            for (int i = first; i < last; ++i)
            {
                sp.triangles[sp.near_tris[i]].i = sp.original_tris[sp.near_tris[i]].i;
                sp.triangles[sp.near_tris[i]].j = sp.original_tris[sp.near_tris[i]].j;
                sp.triangles[sp.near_tris[i]].k = sp.original_tris[sp.near_tris[i]].k;
            }

            first = sp.first_near_tris[edge.v];
            last = sp.first_near_tris[edge.v + 1];
            for (int i = first; i < last; ++i)
            {
                sp.triangles[sp.near_tris[i]].i = sp.original_tris[sp.near_tris[i]].i;
                sp.triangles[sp.near_tris[i]].j = sp.original_tris[sp.near_tris[i]].j;
                sp.triangles[sp.near_tris[i]].k = sp.original_tris[sp.near_tris[i]].k;
            }
        }
    }

    __global__ void get_undo_candidate_kernel(CUSimp_Free sp)
    {
        int collapsed_edge_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (collapsed_edge_index >= *sp.n_collapsed)
            return;

        int collapsed_edge_idx = sp.collapsed_edge_idx[collapsed_edge_index];
        Edge<int> edge = sp.edges[collapsed_edge_idx];
        int num_intersect = *sp.n_intersect;
        int first = sp.first_near_tris[edge.u];
        int last = sp.first_near_tris[edge.u + 1];
        bool flag = false;
        for (int i = first; i < last; ++i)
        {
            int current_near_tris = sp.near_tris[i];
            for (int j = 0; j < num_intersect; ++j)
            {
                if (current_near_tris == sp.intersected_triangle_idx[j])
                {
                    int pos = atomicAdd(sp.n_edges_undo, 1);
                    sp.edges_undo[pos] = collapsed_edge_idx;
                    sp.tmp_vertices_undo_list[2 * pos] = edge.u;
                    sp.tmp_vertices_undo_list[2 * pos + 1] = edge.v;
                    flag = true;
                    break;
                }
            }
            if (flag)
                break;
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            if (flag)
                break;
            int current_near_tris = sp.near_tris[i];
            for (int j = 0; j < num_intersect; ++j)
            {
                if (current_near_tris == sp.intersected_triangle_idx[j])
                {
                    int pos = atomicAdd(sp.n_edges_undo, 1);
                    sp.edges_undo[pos] = collapsed_edge_idx;
                    sp.tmp_vertices_undo_list[2 * pos] = edge.u;
                    sp.tmp_vertices_undo_list[2 * pos + 1] = edge.v;
                    flag = true;
                    break;
                }
            }
        }
    }

    __global__ void undo_collapse_kernel(CUSimp_Free sp)
    {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= *sp.n_edges_undo)
            return;
        // if(index >= *sp.n_collapsed) return;

        int collapsed_edge_idx = sp.edges_undo[index];
        // int collapsed_edge_idx = sp.collapsed_edge_idx[index];
        Edge<int> edge = sp.edges[collapsed_edge_idx];
        // printf("undo %d %d\n", edge.u, edge.v);

        sp.pts_occ[edge.v] = 1;

        sp.points[edge.u].x = sp.original_points[edge.u].x;
        sp.points[edge.u].y = sp.original_points[edge.u].y;
        sp.points[edge.u].z = sp.original_points[edge.u].z;
        sp.points[edge.v].x = sp.original_points[edge.v].x;
        sp.points[edge.v].y = sp.original_points[edge.v].y;
        sp.points[edge.v].z = sp.original_points[edge.v].z;

        sp.vert_Q[edge.u] = sp.original_vert_Q[edge.u];
        sp.vert_Q[edge.v] = sp.original_vert_Q[edge.v];

        int first = sp.first_near_tris[edge.u];
        int last = sp.first_near_tris[edge.u + 1];
        for (int i = first; i < last; ++i)
        {
            sp.triangles[sp.near_tris[i]].i = sp.original_tris[sp.near_tris[i]].i;
            sp.triangles[sp.near_tris[i]].j = sp.original_tris[sp.near_tris[i]].j;
            sp.triangles[sp.near_tris[i]].k = sp.original_tris[sp.near_tris[i]].k;
        }

        first = sp.first_near_tris[edge.v];
        last = sp.first_near_tris[edge.v + 1];
        for (int i = first; i < last; ++i)
        {
            sp.triangles[sp.near_tris[i]].i = sp.original_tris[sp.near_tris[i]].i;
            sp.triangles[sp.near_tris[i]].j = sp.original_tris[sp.near_tris[i]].j;
            sp.triangles[sp.near_tris[i]].k = sp.original_tris[sp.near_tris[i]].k;
        }
    }

    __global__ void rearrange_index_of_undo_vertices(CUSimp_Free sp, int first)
    {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= (sp.n_vertices_undo - first)) return;
        //if (index >= 2 * sp.n_edges_undo) return;
        // todo : fix this
        int idx_undo_vertices = sp.tmp_vertices_undo_list[index];
        idx_undo_vertices = sp.pts_map[idx_undo_vertices];
        sp.vertices_undo_list[first + index] = idx_undo_vertices;
    }

    __global__ void compute_invalid_vertices_table(CUSimp_Free sp)
    {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= sp.n_invalid_vertices)
            return;

        int idx_invalid = sp.vertices_invalid_list[index];
        //printf("idx_invalid %d\n",idx_invalid);
        sp.vertices_invalid_table[idx_invalid] = true;
    }

    __host__ void CUSimp_Free::forward(Vertex<float> *pts, Triangle<int> *tris, int *verts_undo, int n_verts_undo, int nPts, int nTris, float scale, float threshold, bool is_stuck, bool init, const Mat4x4<float> *q_in)
    {
        float epsilon = 1e-3;
        // processing input vertex map
        n_vertices_undo = 0;
        n_invalid_vertices = 0;
        int first_n_vertices_undo = 0;
        // if is stuck, accumulate the invalid list
        if(is_stuck){
            cudaMemcpy(tmp_vertices_undo_list, verts_undo, n_verts_undo * sizeof(int), cudaMemcpyDeviceToDevice);
            n_vertices_undo += n_verts_undo;
            rearrange_index_of_undo_vertices<<<(n_vertices_undo + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this, first_n_vertices_undo);
            first_n_vertices_undo += n_verts_undo;
        }
        else{
            if(n_verts_undo != 0)
                CHECK_CUDA(cudaMemset(vertices_invalid_table, 0, (allocated_pts + 1) * sizeof(bool)));
        }

        if (n_verts_undo != 0)
        {
            // not stuck, set vertics_invalid_table as all 0
            cudaMemcpy(vertices_invalid_list, verts_undo, n_verts_undo * sizeof(int), cudaMemcpyDeviceToDevice);
            n_invalid_vertices = n_verts_undo;
            compute_invalid_vertices_table<<<(n_invalid_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        }

        int first_n_edges_undo_init_val = first_n_vertices_undo;

        // start simplifying
        if (init)
            initial_n_pts = unsigned(nPts);
        tres = threshold;
        edge_s = scale;
        collapse_t = uint32_t(clamp(threshold, float(0.0), COST_RANGE) / COST_RANGE * std::numeric_limits<uint32_t>::max());
        // printf("collapse_t %u\n", collapse_t);

        resize(nPts, nTris);

        ensure_pts_storage_size(n_pts);
        CHECK_CUDA(cudaMemcpy(points, pts, n_pts * sizeof(Vertex<float>),
                              cudaMemcpyHostToDevice));
        std::vector<int> tmp(n_pts, 1);
        CHECK_CUDA(cudaMemcpy(pts_occ, tmp.data(), n_pts * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(pts_occ + n_pts, 0, sizeof(int)));
        ensure_tris_storage_size(n_tris);
        CHECK_CUDA(cudaMemcpy(triangles, tris, n_tris * sizeof(Triangle<int>),
                              cudaMemcpyHostToDevice));
        if (init){
            thrust::device_ptr<Triangle<int>> thrust_triangles(triangles);
            thrust::default_random_engine rng;
            thrust::shuffle(thrust_triangles, thrust_triangles + n_tris, rng);
        }
        
        // original data to do undo operation
        CHECK_CUDA(cudaMemcpy(original_points, points, n_pts * sizeof(Vertex<float>), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(original_tris, triangles, n_tris * sizeof(Triangle<int>),
                              cudaMemcpyDeviceToDevice));

        size_t temp_storage_bytes = 0;

        // get number of near_tris
        ensure_near_count_storage_size(n_pts);
        CHECK_CUDA(cudaMemset(first_near_tris, 0, (n_pts + 1) * sizeof(int)));
        count_near_tris_kernel<<<(n_tris + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, first_near_tris, first_near_tris, n_pts + 1);
        ensure_temp_storage_size(temp_storage_bytes);
        cub::DeviceScan::ExclusiveSum(temp_storage, allocated_temp_storage_size, first_near_tris, first_near_tris, n_pts + 1);

        // get near_tris
        CHECK_CUDA(cudaMemcpy(&n_near_tris, first_near_tris + n_pts, sizeof(int),
                              cudaMemcpyDeviceToHost));
        ensure_near_tris_storage_size(n_near_tris);
        ensure_near_offset_storage_size(n_pts);
        CHECK_CUDA(cudaMemset(near_offset, 0, (n_pts + 1) * sizeof(int)));
        create_near_tris_kernel<<<(n_tris + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        sort_near_tris_kernel<<<(n_pts + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);

        // get number of edge
        ensure_edge_count_storage_size(n_tris);
        CHECK_CUDA(cudaMemset(first_edge, 0, (n_tris + 1) * sizeof(int)));
        count_edge_kernel<<<(n_tris + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, first_edge, first_edge, n_tris + 1);
        ensure_temp_storage_size(temp_storage_bytes);
        cub::DeviceScan::ExclusiveSum(temp_storage, allocated_temp_storage_size, first_edge, first_edge, n_tris + 1);

        // get edge
        CHECK_CUDA(cudaMemcpy(&n_edges, first_edge + n_tris, sizeof(int),
                              cudaMemcpyDeviceToHost));
        ensure_edge_storage_size(n_edges);
        create_edge_kernel<<<(n_tris + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);

        // compute cost for each edges
        // Quadrics persist across iterations (summed on collapse) so they keep
        // measuring distance to the remeshed surface rather than to the
        // current, already simplified one-ring.
        ensure_vert_Q_storage_size(n_pts);
        if (q_in)
        {
            CHECK_CUDA(cudaMemcpy(vert_Q, q_in, n_pts * sizeof(Mat4x4<float>), cudaMemcpyDeviceToDevice));
        }
        else
        {
            compute_vert_Q_kernel<<<(n_pts + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        }
        CHECK_CUDA(cudaMemcpy(original_vert_Q, vert_Q, n_pts * sizeof(Mat4x4<float>), cudaMemcpyDeviceToDevice));

        ensure_edge_cost_storage_size(n_edges);
        compute_edge_cost_kernel<<<(n_edges + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this, is_stuck);
        CHECK_CUDA(cudaMemcpy(original_edge_cost, edge_cost, n_edges * sizeof(uint32_t), cudaMemcpyDeviceToDevice));

        // cost propagate
        ensure_tri_min_cost_storage_size(n_tris);
        std::vector<uint64_cu> temp(n_tris, std::numeric_limits<uint64_cu>::max());
        CHECK_CUDA(cudaMemcpy(tri_min_cost, temp.data(), n_tris * sizeof(uint64_cu), cudaMemcpyHostToDevice));
        propagate_edge_cost_kernel<<<(n_edges + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);

        // collapsed edge
        // These buffers are reallocated every call; free the previous ones.
        CHECK_CUDA(cudaFree(n_collapsed));
        CHECK_CUDA(cudaFree(collapsed_edge_idx));
        CHECK_CUDA(cudaFree(n_edges_undo));
        CHECK_CUDA(cudaFree(edges_undo));
        CHECK_CUDA(cudaFree(n_skinny_undo));
        CHECK_CUDA(cudaFree(skinny_undo_vertices));
        n_collapsed = nullptr; collapsed_edge_idx = nullptr; n_edges_undo = nullptr; edges_undo = nullptr;
        CHECK_CUDA(cudaMalloc((void **)&n_skinny_undo, sizeof(int)));
        CHECK_CUDA(cudaMemset(n_skinny_undo, 0, sizeof(int)));
        CHECK_CUDA(cudaMalloc((void **)&skinny_undo_vertices, 2 * (n_edges + 1) * sizeof(int)));
        CHECK_CUDA(cudaMalloc((void **)&n_collapsed, sizeof(int)));
        CHECK_CUDA(cudaMemset(n_collapsed, 0, sizeof(int)));
        CHECK_CUDA(cudaMalloc((void **)&collapsed_edge_idx, n_edges * sizeof(int)));
        CHECK_CUDA(cudaMemset(collapsed_edge_idx, 0, n_edges * sizeof(int)));
        collapse_edge_kernel<<<(n_edges + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);

        // check num_collapsed-----------
        cudaMalloc((void **)&n_intersect, sizeof(unsigned int));

        int h_n_collapsed = 0;
        CHECK_CUDA(cudaMalloc(&n_edges_undo, sizeof(int)));
        CHECK_CUDA(cudaMemset(n_edges_undo, 0, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(&h_n_collapsed, n_collapsed, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMalloc(&edges_undo, 2 * h_n_collapsed * sizeof(int)));
        CHECK_CUDA(cudaMemset(edges_undo, 0, 2 * h_n_collapsed * sizeof(int)));

        remove_invalid_faces<<<(n_tris + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        remove_line_edge_collapse<<<(n_edges + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        // self intersection check after collapse
        bool isIntersect = selfx::self_intersect(this, n_pts, n_tris, epsilon);
        CHECK_CUDA(cudaMemset(n_edges_undo, 0, sizeof(int)));
        get_undo_candidate_kernel<<<(h_n_collapsed + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
        cudaDeviceSynchronize();

        // get number of edges undo
        int h_n_edges_undo = 0;
        cudaMemcpy(&h_n_edges_undo, n_edges_undo, sizeof(int), cudaMemcpyDeviceToHost);
        n_vertices_undo += 2 * h_n_edges_undo;
        int i = 0;
        while(h_n_edges_undo != 0){
            i++;
            undo_collapse_kernel<<<(h_n_collapsed + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
            rearrange_index_of_undo_vertices<<<(n_vertices_undo + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this, first_n_vertices_undo);
            cudaDeviceSynchronize();
            first_n_vertices_undo += 2 * h_n_edges_undo;

            bool afterUndo = selfx::self_intersect(this, n_pts, n_tris, epsilon);
            cudaDeviceSynchronize();
            CHECK_CUDA(cudaMemset(n_edges_undo, 0, sizeof(int)));
            get_undo_candidate_kernel<<<(h_n_collapsed + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this);
            cudaDeviceSynchronize();
            cudaMemcpy(&h_n_edges_undo, n_edges_undo, sizeof(int), cudaMemcpyDeviceToHost);
            n_vertices_undo += 2 * h_n_edges_undo;

            if(i == 32) break;
        }

        CHECK_CUDA(cudaMemcpy(pts_map, pts_occ, (n_pts + 1) * sizeof(int), cudaMemcpyDeviceToDevice));
        cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, pts_map, pts_map, n_pts + 1);
        ensure_temp_storage_size(temp_storage_bytes);
        cub::DeviceScan::ExclusiveSum(temp_storage, allocated_temp_storage_size, pts_map, pts_map, n_pts + 1);

        // Append the endpoints of skinny-reverted collapses to the undo list
        // (renumbered with the final pts_map), capped to the list's capacity.
        int h_n_skinny = 0;
        CHECK_CUDA(cudaMemcpy(&h_n_skinny, n_skinny_undo, sizeof(int), cudaMemcpyDeviceToHost));
        int room = int(allocated_pts) - n_vertices_undo;
        int n_append = std::min(2 * h_n_skinny, room > 0 ? room : 0);
        if (n_append > 0)
        {
            CHECK_CUDA(cudaMemcpy(tmp_vertices_undo_list, skinny_undo_vertices, n_append * sizeof(int), cudaMemcpyDeviceToDevice));
            int first_skinny = n_vertices_undo;
            n_vertices_undo += n_append;
            rearrange_index_of_undo_vertices<<<(n_append + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(*this, first_skinny);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        CHECK_CUDA(cudaFree(n_intersect));
    }
}