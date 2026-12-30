#!/bin/bash
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/query.h" <<'SRC'
struct query {
    struct head { unsigned count, index; } head;
    struct key { unsigned long *base; unsigned offset; } key;
};
struct group { struct query entries[2]; };
extern unsigned long callback(unsigned, struct query, unsigned);
extern struct query adjust(unsigned, struct query, unsigned);
extern unsigned long check_group(long,long,long,long,long,long,long,long,struct group,long);

// Ignore the zero-width separator. The two points together use s0..s3.
struct point { float x; int :0; float y; };
struct box { struct point p[2]; };
struct pair { double x, y; };
struct quad { struct pair p[2]; };
extern struct box shift(struct box, int);
extern struct quad receive(struct box, double, struct quad, double, int);
extern struct quad reference(struct box, double, struct quad, double, int);
extern struct quad forward(struct quad, struct box, int);
extern struct quad collect(int, ...);
SRC
cat >"$tmp/api.c" <<'SRC'
#include "query.h"
#include <stdarg.h>
struct query adjust(unsigned left, struct query q, unsigned right) {
    q.head.count += left;
    q.key.offset += callback(left, q, right);
    return q;
}
unsigned long check_group(long a,long b,long c,long d,long e,long f,long g,long h,
                          struct group group,long tail) {
    struct query q = group.entries[1];
    return a+b+c+d+e+f+g+h+tail+q.key.base[q.key.offset]+group.entries[0].head.index;
}

struct box shift(struct box b, int n) {
    b.p[0].y += n;
    b.p[1].x -= n;
    return b;
}

// Only three SIMD registers remain after b and bias. The entire quad
// and the following double go on the stack, while n still uses w0.
struct quad receive(struct box b, double bias, struct quad q, double tail, int n) {
    q.p[0].x += b.p[0].x + bias;
    q.p[0].y += b.p[0].y + n;
    q.p[1].x += b.p[1].x - n;
    q.p[1].y += b.p[1].y - tail;
    return q;
}
struct quad forward(struct quad q, struct box b, int n) {
    return reference(b, q.p[1].x, q, q.p[0].y, n);
}
struct quad collect(int n, ...) {
    va_list ap;
    va_start(ap, n);
    struct box b = va_arg(ap, struct box);
    double bias = va_arg(ap, double);
    struct quad q = va_arg(ap, struct quad);
    double tail = va_arg(ap, double);
    va_end(ap);
    return reference(b, bias, q, tail, n);
}
SRC
cat >"$tmp/check.c" <<'SRC'
#include "query.h"
#include <string.h>
struct quad reference(struct box b, double bias, struct quad q, double tail, int n) {
    return (struct quad){{{q.p[0].x + (b.p[0].x + bias), q.p[0].y + (b.p[0].y + n)},
                          {q.p[1].x + (b.p[1].x - n), q.p[1].y + (b.p[1].y - tail)}}};
}
unsigned long callback(unsigned left, struct query q, unsigned right) {
    return left + q.head.count + q.key.base[q.key.offset] + right;
}
int main(void) {
    unsigned long data[3] = {42, 17, 99};
    struct query q = {{3,12}, {data,1}};
    struct query result = adjust(5,q,9);
    if (result.head.count!=8 || result.head.index!=12 || result.key.base!=data ||
        result.key.offset!=40 || q.head.count!=3 || q.key.offset!=1) return 1;
    struct group group = {{result, q}};
    if (check_group(1,2,3,4,5,6,7,8,group,100)!=165) return 2;

    for (int i = -48; i <= 48; ++i) {
        struct box b = {{{i+1, 2-i}, {i+3, 4-i}}};
        struct box moved = shift(b, i);
        if (moved.p[0].x!=i+1 || moved.p[0].y!=2 ||
            moved.p[1].x!=3 || moved.p[1].y!=4-i) return 3;
        struct quad a = {{{i+0.125, i-0.25}, {7.5-i, 11.75+i}}};
        double bias = a.p[1].x, tail = a.p[0].y;
        struct quad want = reference(b, bias, a, tail, i);
        struct quad got = receive(b, bias, a, tail, i);
        if (memcmp(&got, &want, sizeof got)) return 4;
        got = forward(a, b, i);
        if (memcmp(&got, &want, sizeof got)) return 5;
        got = collect(i, b, bias, a, tail);
        if (memcmp(&got, &want, sizeof got)) return 6;
    }
    return 0;
}
SRC
target=("${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -c)
for opt in -O0 -O3; do
    "${target[@]}" "$opt" -Wpsabi "$tmp/api.c" -o "$tmp/api.o" 2>"$tmp/log"
    grep -F '[-Wpsabi]' "$tmp/log"
    aarch64-linux-gnu-gcc -Wno-psabi -O2 -static "$tmp/check.c" "$tmp/api.o" -o "$tmp/test"
    timeout 15 qemu-aarch64-static "$tmp/test"
done
cat >"$tmp/nested_fp_api.c" <<'SRC'
// Five nested doubles exceed the 4-element HFA limit and pass indirectly.
struct nested_fp { struct pair { double x, y; } pair[2]; double extra; };
double f_nested_fp(struct nested_fp s) { return s.pair[1].x + s.extra; }
SRC
cat >"$tmp/nested_fp_check.c" <<'SRC'
struct nested_fp { struct pair { double x, y; } pair[2]; double extra; };
extern double f_nested_fp(struct nested_fp s);
int main(void) {
    struct nested_fp s = {{{1.5, 2.25}, {3.75, 4.5}}, 5.125};
    return f_nested_fp(s) == 8.875 ? 0 : 1;
}
SRC
"${target[@]}" -O2 "$tmp/nested_fp_api.c" -o "$tmp/nested_fp_api.o"
aarch64-linux-gnu-gcc -O2 -static "$tmp/nested_fp_check.c" "$tmp/nested_fp_api.o" -o "$tmp/nested_fp_test"
timeout 15 qemu-aarch64-static "$tmp/nested_fp_test"

cat >"$tmp/unsupported.c" <<'SRC'
// Over-aligned >16B FP aggregate stays rejected (align > 8).
struct over_aligned_fp { __attribute__((aligned(16))) double v[3]; };
double f(struct over_aligned_fp s) { return s.v[1]; }
SRC
if "${target[@]}" "$tmp/unsupported.c" -o "$tmp/bad.o" 2>"$tmp/log"; then exit 1; fi
grep -F 'unsupported aggregate' "$tmp/log"
test ! -e "$tmp/bad.o"
