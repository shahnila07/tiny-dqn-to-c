/* cartpole.h - the same CartPole physics as python/cartpole.py, in C. */
#ifndef CARTPOLE_H
#define CARTPOLE_H

#include <math.h>

#define CP_MAX_STEPS 500

typedef struct {
    float s[4]; /* x, x_dot, theta, theta_dot */
    int steps;
} CartPole;

static unsigned cp_rng = 12345u;

static float cp_uniform(float lo, float hi)
{
    cp_rng ^= cp_rng << 13;
    cp_rng ^= cp_rng >> 17;
    cp_rng ^= cp_rng << 5;
    return lo + (hi - lo) * ((cp_rng >> 8) * (1.0f / 16777216.0f));
}

static void cp_reset(CartPole *c)
{
    int i;
    for (i = 0; i < 4; i++)
        c->s[i] = cp_uniform(-0.05f, 0.05f);
    c->steps = 0;
}

/* returns 1 while the episode goes on, 0 when it ends */
static int cp_step(CartPole *c, int action)
{
    const double g = 9.8, mc = 1.0, mp = 0.1, total = mc + mp, len = 0.5;
    const double pml = mp * len, force = action == 1 ? 10.0 : -10.0, tau = 0.02;
    double x = c->s[0], xd = c->s[1], th = c->s[2], thd = c->s[3];
    double co = cos(th), si = sin(th);
    double temp = (force + pml * thd * thd * si) / total;
    double th_acc = (g * si - co * temp) / (len * (4.0 / 3.0 - mp * co * co / total));
    double x_acc = temp - pml * th_acc * co / total;

    x += tau * xd;
    xd += tau * x_acc;
    th += tau * thd;
    thd += tau * th_acc;
    c->s[0] = (float)x; c->s[1] = (float)xd; c->s[2] = (float)th; c->s[3] = (float)thd;
    c->steps++;

    if (fabs(x) > 2.4 || fabs(th) > 12.0 * 2.0 * 3.14159265358979 / 360.0)
        return 0;
    return c->steps < CP_MAX_STEPS;
}

#endif
