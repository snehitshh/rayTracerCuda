// raytracer.cu
#include <iostream>
#include <fstream>
#include <cmath>
#include <cuda_runtime.h>

// A constant for Pi
constexpr float PI = 3.14159265f;

// ---------------- Vec3 ----------------
struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float a, float b, float c) : x(a), y(b), z(c) {}

    // Addition
    __host__ __device__ Vec3 operator+(const Vec3& v) const {
        return Vec3(x + v.x, y + v.y, z + v.z);
    }

    // Subtraction
    __host__ __device__ Vec3 operator-(const Vec3& v) const {
        return Vec3(x - v.x, y - v.y, z - v.z);
    }

    // Negation (Unary Minus)
    __host__ __device__ Vec3 operator-() const {
        return Vec3(-x, -y, -z);
    }

    // Scalar multiplication
    __host__ __device__ Vec3 operator*(float s) const {
        return Vec3(x * s, y * s, z * s);
    }

    // Scalar division
    __host__ __device__ Vec3 operator/(float s) const {
        return Vec3(x / s, y / s, z / s);
    }

    // Element-wise multiplication (Hadamard product)
    __host__ __device__ Vec3 operator*(const Vec3& v) const {
        return Vec3(x * v.x, y * v.y, z * v.z);
    }

    // Dot product
    __host__ __device__ float dot(const Vec3& v) const {
        return x * v.x + y * v.y + z * v.z;
    }

    // Cross product
    __host__ __device__ Vec3 cross(const Vec3& v) const {
        return Vec3(
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x
        );
    }

    // Length (magnitude)
    __host__ __device__ float length() const {
        return sqrtf(x * x + y * y + z * z);
    }

    // Normalize
    __host__ __device__ Vec3 normalize() const {
        float len = length();
        return (len > 0) ? *this / len : Vec3(0, 0, 0);
    }
};

// Allow for `scalar * vector` multiplication (commutative)
__host__ __device__ Vec3 operator*(float s, const Vec3& v) {
    return v * s;
}

__host__ __device__ Vec3 reflect(const Vec3& v, const Vec3& n) {
    return v - 2.0f * v.dot(n) * n;
}

__host__ __device__ Vec3 clamp01(const Vec3& v) {
    return Vec3( fminf(1.0f, fmaxf(0.0f, v.x)),
                 fminf(1.0f, fmaxf(0.0f, v.y)),
                 fminf(1.0f, fmaxf(0.0f, v.z)) );
}

// ---------------- Sphere & intersection ----------------
struct Sphere {
    Vec3 center;
    float radius;
    Vec3 color;      // albedo / base color
    float reflect;   // [0..1]
};

__device__ bool hit_sphere(const Sphere& s, const Vec3& rayO, const Vec3& rayD, float t_min, float t_max, float &t, Vec3 &normal) {
    Vec3 oc = rayO - s.center;
    // float a = rayD.dot(rayD); // a = 1.0 since rayD is normalized
    float b = 2.0f * oc.dot(rayD);
    float c = oc.dot(oc) - s.radius * s.radius;
    float disc = b*b - 4*c;
    if (disc < 0.0f) return false;

    float sq = sqrtf(disc);
    float root = (-b - sq) / 2.0f;
    if (root < t_min || root > t_max) {
        root = (-b + sq) / 2.0f;
        if (root < t_min || root > t_max) return false;
    }

    t = root;
    Vec3 p = rayO + rayD * t;
    normal = (p - s.center) / s.radius;
    return true;
}

// ---------------- Kernel ----------------
__global__ void render_kernel(Vec3* fb, int width, int height,
                              Sphere* spheres, int numSpheres,
                              Vec3 camPos, Vec3 lower_left, Vec3 horizontal, Vec3 vertical,
                              Vec3 lightPos, Vec3 lightColor, int maxBounces)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = y * width + x;

    const float EPSILON = 1e-4f;
    const float SHININESS = 32.0f;

    // NDC coordinates (center-of-pixel)
    float u = (x + 0.5f) / float(width);
    float v = (y + 0.5f) / float(height);

    Vec3 rayOrig = camPos;
    Vec3 rayDir = (lower_left + u * horizontal + v * vertical - camPos).normalize();

    Vec3 finalColor(0,0,0);
    Vec3 throughput(1,1,1);

    for (int bounce = 0; bounce <= maxBounces; ++bounce) {
        float tClosest = 1e20f;
        int hitIdx = -1;
        Vec3 hitNormal;

        // Find nearest sphere
        for (int i = 0; i < numSpheres; ++i) {
            float t;
            Vec3 n;
            if (hit_sphere(spheres[i], rayOrig, rayDir, EPSILON, tClosest, t, n)) {
                if (t < tClosest) {
                    tClosest = t;
                    hitIdx = i;
                    hitNormal = n;
                }
            }
        }

        if (hitIdx == -1) {
            // background - simple gradient
            float t = 0.5f * (rayDir.y + 1.0f);
            Vec3 bg = (1.0f - t) * Vec3(1.0f, 1.0f, 1.0f) + t * Vec3(0.5f, 0.7f, 1.0f);
            finalColor = finalColor + throughput * bg;
            break;
        }

        // Compute hit point & shading
        Vec3 hitP = rayOrig + rayDir * tClosest;
        Vec3 N = hitNormal;
        Vec3 V = -rayDir;

        // Shadow check (single shadow ray toward light)
        Vec3 Ldir = (lightPos - hitP).normalize();
        float distToLight = (lightPos - hitP).length();
        bool inShadow = false;
        Vec3 shadowOrig = hitP + N * EPSILON;
        for (int i = 0; i < numSpheres; ++i) {
            float tShadow;
            Vec3 nShadow;
            if (hit_sphere(spheres[i], shadowOrig, Ldir, EPSILON, distToLight - EPSILON, tShadow, nShadow)) {
                inShadow = true;
                break;
            }
        }

        // Local shading (Phong-like)
        Vec3 ambient = spheres[hitIdx].color * 0.12f;
        Vec3 diffuse(0,0,0), spec(0,0,0);
        if (!inShadow) {
            float lambert = fmaxf(0.0f, N.dot(Ldir));
            diffuse = spheres[hitIdx].color * lambert;

            Vec3 R = reflect(-Ldir, N);
            float specAngle = fmaxf(0.0f, V.dot(R));
            spec = lightColor * (powf(specAngle, SHININESS) * 0.5f);
        }

        Vec3 local = ambient + diffuse + spec;
        float refl = spheres[hitIdx].reflect;
        finalColor = finalColor + throughput * local * (1.0f - refl);

        // Prepare next bounce if reflective
        if (refl <= 0.0f || bounce == maxBounces) {
            break;
        }

        throughput = throughput * spheres[hitIdx].color * refl; // Reflective surfaces use their own color to tint reflections
        rayOrig = hitP + N * EPSILON;
        rayDir = reflect(rayDir, N);
    }

    fb[idx] = clamp01(finalColor);
}

// ---------------- Host / Main ----------------
int main() {
    // Image
    const int width = 800;
    const int height = 600;
    const int numPixels = width * height;

    // Framebuffer (managed memory)
    Vec3* fb;
    cudaMallocManaged(&fb, numPixels * sizeof(Vec3));

    // Scene: spheres
    const int numSpheres = 4;
    Sphere* spheres;
    cudaMallocManaged(&spheres, numSpheres * sizeof(Sphere));

    spheres[0].center = Vec3(0.0f, -0.5f, 3.0f); spheres[0].radius = 0.7f; spheres[0].color = Vec3(1.0f,0.3f,0.3f); spheres[0].reflect = 0.2f;
    spheres[1].center = Vec3(1.2f, 0.0f, 4.0f); spheres[1].radius = 0.8f; spheres[1].color = Vec3(0.2f,1.0f,0.3f); spheres[1].reflect = 0.6f;
    spheres[2].center = Vec3(-1.1f, 0.2f, 4.3f); spheres[2].radius = 0.9f; spheres[2].color = Vec3(0.3f,0.4f,1.0f); spheres[2].reflect = 0.4f;
    spheres[3].center = Vec3(0.0f, -1001.0f, 0.0f); spheres[3].radius = 1000.0f; spheres[3].color = Vec3(0.8f,0.8f,0.0f); spheres[3].reflect = 0.1f; // ground

    // Camera
    Vec3 camPos(0.0f, 0.0f, -1.0f);
    float fov = 60.0f;
    float aspect = float(width) / float(height);
    float viewportHeight = 2.0f * tanf((fov * 0.5f) * (PI/180.0f));
    float viewportWidth = aspect * viewportHeight;
    float focalLen = 1.0f;

    Vec3 w = Vec3(0,0,1); // Camera pointing in +z
    Vec3 u(1,0,0);
    Vec3 v(0,1,0);

    Vec3 horizontal = u * viewportWidth;
    Vec3 vertical   = v * viewportHeight;
    Vec3 lower_left = camPos + w * focalLen - horizontal/2.0f - vertical/2.0f;

    // Light
    Vec3 lightPos(5.0f, 5.0f, -2.0f);
    Vec3 lightColor(1.0f, 1.0f, 1.0f);

    // Kernel launch
    dim3 threads(16, 16);
    dim3 blocks( (width + threads.x - 1) / threads.x,
                 (height + threads.y - 1) / threads.y );

    int maxBounces = 4;

    // Timing with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    render_kernel<<<blocks, threads>>>(fb, width, height,
                                       spheres, numSpheres,
                                       camPos, lower_left, horizontal, vertical,
                                       lightPos, lightColor, maxBounces);
    cudaDeviceSynchronize();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "GPU render time: " << ms << " ms\n";

    // Write ppm
    std::ofstream out("output.ppm");
    out << "P3\n" << width << " " << height << "\n255\n";
    for (int j = height-1; j >= 0; --j) {
        for (int i = 0; i < width; ++i) {
            int idx = j * width + i;
            int ir = int(255.99f * fb[idx].x);
            int ig = int(255.99f * fb[idx].y);
            int ib = int(255.99f * fb[idx].z);
            out << ir << " " << ig << " " << ib << "\n";
        }
    }
    out.close();

    // Cleanup
    cudaFree(fb);
    cudaFree(spheres);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << "Wrote output.ppm\n";
    return 0;
}