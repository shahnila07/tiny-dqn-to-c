/* policy_bench.c - runs trained CartPole policies in plain C and measures:
     1. how often C picks the same action as the DQN in Python
     2. how well each version plays CartPole (mean episode length, max 500)
     3. how long one decision takes, and how many agents fit in a frame
   Versions: the DQN teacher and the distilled student, each in float32
   and int8. Only the C standard library is needed. */
#include "cartpole.h"
#include "dqn_weights.h"
#include "student_weights.h"
#include "test_states.h"

#include <stdio.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ns(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return 1e9 * (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
#endif

#define MAX_WIDTH 64

/* A 3 layer network: in -> h1 -> h2 -> out, ReLU on the hidden layers. */
typedef struct {
    int n[4];
    const float *w[3], *b[3];
    const signed char *wq[3];
    const float *ws[3];
} Net;

static const Net DQN = {
    {DQN_N_IN, DQN_N_H1, DQN_N_H2, DQN_N_OUT},
    {DQN_W1, DQN_W2, DQN_W3}, {DQN_B1, DQN_B2, DQN_B3},
    {DQN_W1_Q, DQN_W2_Q, DQN_W3_Q}, {DQN_W1_SCALE, DQN_W2_SCALE, DQN_W3_SCALE}};

static const Net STU = {
    {STU_N_IN, STU_N_H1, STU_N_H2, STU_N_OUT},
    {STU_W1, STU_W2, STU_W3}, {STU_B1, STU_B2, STU_B3},
    {STU_W1_Q, STU_W2_Q, STU_W3_Q}, {STU_W1_SCALE, STU_W2_SCALE, STU_W3_SCALE}};

/* ---------- layers ---------- */

static void dense_f32(const float *x, int n_in, const float *w, const float *b, int n_out,
                      float *y, int relu)
{
    int o, i;
    for (o = 0; o < n_out; o++) {
        const float *row = w + o * n_in;
        float acc = b[o];
        for (i = 0; i < n_in; i++)
            acc += row[i] * x[i];
        y[o] = (relu && acc < 0) ? 0 : acc;
    }
}

/* int8 weights, float inputs. Used for the first layer, because the raw
   state values have very different ranges. */
static void dense_w8(const float *x, int n_in, const signed char *wq, const float *ws,
                     const float *b, int n_out, float *y, int relu)
{
    int o, i;
    for (o = 0; o < n_out; o++) {
        const signed char *row = wq + o * n_in;
        float acc = 0, v;
        for (i = 0; i < n_in; i++)
            acc += row[i] * x[i];
        v = acc * ws[o] + b[o];
        y[o] = (relu && v < 0) ? 0 : v;
    }
}

/* int8 weights and int8 inputs with an int32 sum: the usual scheme on
   small devices. The input gets one scale for the whole vector. */
static void dense_i8(const float *x, int n_in, const signed char *wq, const float *ws,
                     const float *b, int n_out, float *y, int relu)
{
    signed char xq[MAX_WIDTH];
    float m = 0, xs, v;
    int o, i;
    for (i = 0; i < n_in; i++) {
        float a = x[i] < 0 ? -x[i] : x[i];
        if (a > m) m = a;
    }
    xs = m > 0 ? m / 127.0f : 1.0f;
    for (i = 0; i < n_in; i++) {
        v = x[i] / xs;
        xq[i] = (signed char)(v >= 0 ? v + 0.5f : v - 0.5f);
    }
    for (o = 0; o < n_out; o++) {
        const signed char *row = wq + o * n_in;
        int acc = 0;
        for (i = 0; i < n_in; i++)
            acc += row[i] * xq[i];
        v = acc * xs * ws[o] + b[o];
        y[o] = (relu && v < 0) ? 0 : v;
    }
}

static int run_f32(const Net *n, const float *s)
{
    float h1[MAX_WIDTH], h2[MAX_WIDTH], q[2];
    dense_f32(s, n->n[0], n->w[0], n->b[0], n->n[1], h1, 1);
    dense_f32(h1, n->n[1], n->w[1], n->b[1], n->n[2], h2, 1);
    dense_f32(h2, n->n[2], n->w[2], n->b[2], n->n[3], q, 0);
    return q[1] > q[0];
}

static int run_i8(const Net *n, const float *s)
{
    float h1[MAX_WIDTH], h2[MAX_WIDTH], q[2];
    dense_w8(s, n->n[0], n->wq[0], n->ws[0], n->b[0], n->n[1], h1, 1);
    dense_i8(h1, n->n[1], n->wq[1], n->ws[1], n->b[1], n->n[2], h2, 1);
    dense_i8(h2, n->n[2], n->wq[2], n->ws[2], n->b[2], n->n[3], q, 0);
    return q[1] > q[0];
}

static int dqn_f32(const float *s) { return run_f32(&DQN, s); }
static int dqn_i8(const float *s) { return run_i8(&DQN, s); }
static int stu_f32(const float *s) { return run_f32(&STU, s); }
static int stu_i8(const float *s) { return run_i8(&STU, s); }

/* ---------- measurements ---------- */

typedef int (*Policy)(const float *);

static double agreement(Policy p)
{
    int i, same = 0;
    for (i = 0; i < N_TEST; i++)
        same += p(&TEST_STATES[i * 4]) == TEST_ACTIONS[i];
    return 100.0 * same / N_TEST;
}

static double play(Policy p, int episodes, unsigned seed)
{
    CartPole c;
    long total = 0;
    int e;
    cp_rng = seed;
    for (e = 0; e < episodes; e++) {
        cp_reset(&c);
        while (cp_step(&c, p(c.s)))
            ;
        total += c.steps;
    }
    return (double)total / episodes;
}

static volatile int sink; /* stops the compiler from removing the timed loop */

static double time_ns(Policy p, int reps)
{
    double t0;
    int r;
    for (r = 0; r < 1000; r++) /* warm up */
        sink += p(&TEST_STATES[(r % N_TEST) * 4]);
    t0 = now_ns();
    for (r = 0; r < reps; r++)
        sink += p(&TEST_STATES[(r % N_TEST) * 4]);
    return (now_ns() - t0) / reps;
}

static int bytes(const Net *n, int int8)
{
    int k, w = 0, b = 0;
    for (k = 0; k < 3; k++) {
        w += n->n[k] * n->n[k + 1];
        b += n->n[k + 1];
    }
    /* int8: 1 byte per weight, plus float biases and float scales */
    return int8 ? w + 4 * b + 4 * b : 4 * (w + b);
}

int main(void)
{
    const double frame_ns = 1e9 / 60.0;
    struct { const char *name; Policy p; const Net *net; int int8; } v[4] = {
        {"dqn float32", dqn_f32, &DQN, 0},
        {"dqn int8", dqn_i8, &DQN, 1},
        {"student float32", stu_f32, &STU, 0},
        {"student int8", stu_i8, &STU, 1},
    };
    int k;

    printf("DQN %d-%d-%d-%d, student %d-%d-%d-%d\n\n", DQN.n[0], DQN.n[1], DQN.n[2], DQN.n[3],
           STU.n[0], STU.n[1], STU.n[2], STU.n[3]);
    printf("%-16s %7s %12s %12s %12s %16s\n", "version", "bytes", "same as dqn%", "mean length",
           "ns/decision", "agents in 10%");
    for (k = 0; k < 4; k++) {
        double agree = agreement(v[k].p);
        double len = play(v[k].p, 100, 4242u);
        double ns = time_ns(v[k].p, 2000000);
        printf("%-16s %7d %12.2f %12.1f %12.1f %16.0f\n", v[k].name, bytes(v[k].net, v[k].int8),
               agree, len, ns, 0.1 * frame_ns / ns);
    }
    printf("\nmean length: CartPole steps survived, out of %d (100 games).\n", CP_MAX_STEPS);
    printf("agents in 10%%: how many agents can decide in 10%% of a 60 FPS frame (1.67 ms).\n");
    return 0;
}
