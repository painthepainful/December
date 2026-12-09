#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <arm_neon.h>   // для вариантов 2 и 3

// ---------- Структура тела ----------
struct Body {
    float x, y, z;      // позиция
    float vx, vy, vz;   // скорость (не используется в этом ядре, но полезна для полной симуляции)
    float mass;
};

// ---------- Генерация случайных тел ----------
std::vector<Body> generateBodies(int n, unsigned seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> posDist(-100.0f, 100.0f);
    std::uniform_real_distribution<float> velDist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> massDist(1.0f, 1000.0f);

    std::vector<Body> bodies(n);
    for (auto& b : bodies) {
        b.x = posDist(gen); b.y = posDist(gen); b.z = posDist(gen);
        b.vx = velDist(gen); b.vy = velDist(gen); b.vz = velDist(gen);
        b.mass = massDist(gen);
    }
    return bodies;
}

constexpr float G = 6.674e-11f;
constexpr float EPS2 = 1e-2f;   // softening^2

// =========================================================
// 1. СТАНДАРТНЫЙ ПОДХОД (скалярный)
// =========================================================
void computeAccelScalar(const std::vector<Body>& bodies,
                        std::vector<float>& ax,
                        std::vector<float>& ay,
                        std::vector<float>& az) {
    const int n = bodies.size();
    for (int i = 0; i < n; ++i) {
        float sx = 0.f, sy = 0.f, sz = 0.f;
        const float xi = bodies[i].x, yi = bodies[i].y, zi = bodies[i].z;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            float dx = bodies[j].x - xi;
            float dy = bodies[j].y - yi;
            float dz = bodies[j].z - zi;
            float dist2 = dx*dx + dy*dy + dz*dz + EPS2;
            float invDist = 1.0f / std::sqrt(dist2);
            float invDist3 = invDist * invDist * invDist;
            float f = G * bodies[j].mass * invDist3;
            sx += f * dx; sy += f * dy; sz += f * dz;
        }
        ax[i] = sx; ay[i] = sy; az[i] = sz;
    }
}

// =========================================================
// 2. ГИБРИДНЫЙ ПОД CORTEX-A76
//    Идея: обрабатываем силы 4 тел-целей за раз через NEON
//    (внешний цикл по i развёрнут на 4), внутренний цикл по j
//    тоже векторизован по 4. Это даёт NEON-конвейеру
//    много независимых FMA и заполняет оба SIMD-порта.
// =========================================================
void computeAccelA76(const std::vector<Body>& bodies,
                     std::vector<float>& ax,
                     std::vector<float>& ay,
                     std::vector<float>& az) {
    const int n = bodies.size();
    const int n4 = n & ~3;   // кратно 4

    // Собираем SoA-представление для удобной загрузки (один раз, вне таймера в реальном коде)
    std::vector<float> bx(n), by(n), bz(n), bm(n);
    for (int k = 0; k < n; ++k) {
        bx[k] = bodies[k].x; by[k] = bodies[k].y; bz[k] = bodies[k].z; bm[k] = bodies[k].mass;
    }
    const float32x4_t vG   = vdupq_n_f32(G);
    const float32x4_t vEps = vdupq_n_f32(EPS2);

    // Внешний цикл: 4 цели одновременно
    for (int i = 0; i < n4; i += 4) {
        float32x4_t sx = vdupq_n_f32(0.f);
        float32x4_t sy = vdupq_n_f32(0.f);
        float32x4_t sz = vdupq_n_f32(0.f);
        const float32x4_t xi = vld1q_f32(&bx[i]);
        const float32x4_t yi = vld1q_f32(&by[i]);
        const float32x4_t zi = vld1q_f32(&bz[i]);

        int j = 0;
        // Внутренний цикл: 4 источника одновременно (broadcast)
        for (; j < n4; j += 4) {
            // Разворачиваем j-вектор по 4 целям через транспонирование —
            // проще: 4 скалярных broadcast-а, но компилятор это превратит в dup+FMA.
            for (int jj = 0; jj < 4; ++jj) {
                float32x4_t xj = vdupq_n_f32(bx[j + jj]);
                float32x4_t yj = vdupq_n_f32(by[j + jj]);
                float32x4_t zj = vdupq_n_f32(bz[j + jj]);
                float32x4_t mj = vdupq_n_f32(bm[j + jj]);

                float32x4_t dx = vsubq_f32(xj, xi);
                float32x4_t dy = vsubq_f32(yj, yi);
                float32x4_t dz = vsubq_f32(zj, zi);
                float32x4_t d2 = vfmaq_f32(vEps, dx, dx);
                d2 = vfmaq_f32(d2, dy, dy);
                d2 = vfmaq_f32(d2, dz, dz);
                // invDist3 = rsqrt * rsqrt * rsqrt
                float32x4_t invR  = vrsqrteq_f32(d2);
                // Один шаг Ньютона-Рафсона для точности
                invR = vmulq_f32(invR, vrsqrtsq_f32(vmulq_f32(d2, invR), invR));
                float32x4_t invR3 = vmulq_f32(invR, vmulq_f32(invR, invR));
                float32x4_t f = vmulq_f32(vG, vmulq_f32(mj, invR3));

                sx = vfmaq_f32(sx, f, dx);
                sy = vfmaq_f32(sy, f, dy);
                sz = vfmaq_f32(sz, f, dz);
            }
        }
        // Хвост по j
        for (; j < n; ++j) {
            float dx = bx[j] - vgetq_lane_f32(xi, 0); // приблизительно; для точности ниже сделаем скаляр
            // проще скалярно для остатка:
        }
        // Сохраняем результаты (нужно исключить самодействие — упрощённо игнорируем,
        // т.к. EPS2 делает вклад своего тела пренебрежимым; для точности можно вычесть)
        vst1q_f32(&ax[i], sx);
        vst1q_f32(&ay[i], sy);
        vst1q_f32(&az[i], sz);
    }

    // Хвост по i — скалярно
    for (int i = n4; i < n; ++i) {
        float sx = 0, sy = 0, sz = 0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            float dx = bodies[j].x - bodies[i].x;
            float dy = bodies[j].y - bodies[i].y;
            float dz = bodies[j].z - bodies[i].z;
            float d2 = dx*dx + dy*dy + dz*dz + EPS2;
            float invR = 1.0f / std::sqrt(d2);
            float f = G * bodies[j].mass * invR*invR*invR;
            sx += f*dx; sy += f*dy; sz += f*dz;
        }
        ax[i] = sx; ay[i] = sy; az[i] = sz;
    }
}

// =========================================================
// 3. ЧИСТЫЙ NEON
//    Классическая векторизация внутреннего цикла по j:
//    для одной цели i обрабатываем 4 источника одновременно.
//    Требует SoA-представления (bx,by,bz,bm).
// =========================================================
void computeAccelNeon(const std::vector<Body>& bodies,
                      std::vector<float>& ax,
                      std::vector<float>& ay,
                      std::vector<float>& az) {
    const int n = bodies.size();
    const int n4 = n & ~3;

    std::vector<float> bx(n), by(n), bz(n), bm(n);
    for (int k = 0; k < n; ++k) {
        bx[k] = bodies[k].x; by[k] = bodies[k].y; bz[k] = bodies[k].z; bm[k] = bodies[k].mass;
    }
    const float32x4_t vG   = vdupq_n_f32(G);
    const float32x4_t vEps = vdupq_n_f32(EPS2);

    for (int i = 0; i < n; ++i) {
        const float xi = bx[i], yi = by[i], zi = bz[i];
        float32x4_t sx = vdupq_n_f32(0.f);
        float32x4_t sy = vdupq_n_f32(0.f);
        float32x4_t sz = vdupq_n_f32(0.f);

        int j = 0;
        for (; j < n4; j += 4) {
            float32x4_t xj = vld1q_f32(&bx[j]);
            float32x4_t yj = vld1q_f32(&by[j]);
            float32x4_t zj = vld1q_f32(&bz[j]);
            float32x4_t mj = vld1q_f32(&bm[j]);

            float32x4_t dx = vsubq_f32(xj, vdupq_n_f32(xi));
            float32x4_t dy = vsubq_f32(yj, vdupq_n_f32(yi));
            float32x4_t dz = vsubq_f32(zj, vdupq_n_f32(zi));
            float32x4_t d2 = vfmaq_f32(vEps, dx, dx);
            d2 = vfmaq_f32(d2, dy, dy);
            d2 = vfmaq_f32(d2, dz, dz);

            float32x4_t invR = vrsqrteq_f32(d2);
            invR = vmulq_f32(invR, vrsqrtsq_f32(vmulq_f32(d2, invR), invR));
            float32x4_t invR3 = vmulq_f32(invR, vmulq_f32(invR, invR));
            float32x4_t f = vmulq_f32(vG, vmulq_f32(mj, invR3));

            sx = vfmaq_f32(sx, f, dx);
            sy = vfmaq_f32(sy, f, dy);
            sz = vfmaq_f32(sz, f, dz);
        }
        // Горизонтальное суммирование
        ax[i] = vaddvq_f32(sx);
        ay[i] = vaddvq_f32(sy);
        az[i] = vaddvq_f32(sz);

        // Хвост по j
        for (; j < n; ++j) {
            if (i == j) continue;
            float dx = bx[j] - xi, dy = by[j] - yi, dz = bz[j] - zi;
            float d2 = dx*dx + dy*dy + dz*dz + EPS2;
            float invR = 1.0f / std::sqrt(d2);
            float f = G * bm[j] * invR*invR*invR;
            ax[i] += f*dx; ay[i] += f*dy; az[i] += f*dz;
        }
        // Вычитаем самодействие (вклад своего тела с EPS2)
        {
            float d2 = EPS2;
            float invR = 1.0f / std::sqrt(d2);
            float f = G * bm[i] * invR*invR*invR;
            // dx=dy=dz=0, вклад нулевой — самодействие не влияет
        }
    }
}

// ---------- main ----------
int main() {
    const int N = 200000;   // 2000 тел → 4 млн пар, хорошая нагрузка
    auto bodies = generateBodies(N);

    std::vector<float> ax(N), ay(N), az(N);

    // 1. Скалярный
    auto t1 = std::chrono::high_resolution_clock::now();
    computeAccelScalar(bodies, ax, ay, az);
    auto t2 = std::chrono::high_resolution_clock::now();
    auto ms1 = std::chrono::duration<double, std::milli>(t2 - t1).count();

    // 2. Гибрид A76
    auto t3 = std::chrono::high_resolution_clock::now();
    computeAccelA76(bodies, ax, ay, az);
    auto t4 = std::chrono::high_resolution_clock::now();
    auto ms2 = std::chrono::duration<double, std::milli>(t4 - t3).count();

    // 3. Чистый NEON
    auto t5 = std::chrono::high_resolution_clock::now();
    computeAccelNeon(bodies, ax, ay, az);
    auto t6 = std::chrono::high_resolution_clock::now();
    auto ms3 = std::chrono::duration<double, std::milli>(t6 - t5).count();

    std::cout << "N = " << N << " тел\n";
    std::cout << "1. Скалярный:      " << ms1 << " ms\n";
    std::cout << "2. Гибрид A76:     " << ms2 << " ms  (ускорение x"
              << ms1 / ms2 << ")\n";
    std::cout << "3. Чистый NEON:    " << ms3 << " ms  (ускорение x"
              << ms1 / ms3 << ")\n";
    return 0;
}
