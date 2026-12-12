// Shared helpers: 9x9 Gaussian (R=4, sigma=2), clamp-to-edge borders, binary I/O, timer
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#define R 4
#define KW (2*R+1)
#define SIGMA 2.0f
#define REPS 5

static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3 + t.tv_nsec/1e6; }

static void make_kernel(float *k){
    float s = 0.f;
    for (int i=-R;i<=R;i++) for (int j=-R;j<=R;j++){
        float v = expf(-(float)(i*i+j*j)/(2.f*SIGMA*SIGMA)); k[(i+R)*KW+(j+R)] = v; s += v; }
    for (int i=0;i<KW*KW;i++) k[i] /= s;
}
static float *load_bin(const char *f, int *N, int *H, int *W){
    FILE *fp = fopen(f,"rb"); if(!fp){ perror(f); exit(1); }
    int h[3]; if (fread(h,4,3,fp)!=3) exit(1); *N=h[0]; *H=h[1]; *W=h[2];
    size_t n=(size_t)h[0]*h[1]*h[2]; float *a=(float*)malloc(n*4);
    if (fread(a,4,n,fp)!=n) exit(1);
    fclose(fp); return a;
}
static void save_bin(const char *f, const float *a, int N, int H, int W){
    FILE *fp=fopen(f,"wb"); int h[3]={N,H,W}; fwrite(h,4,3,fp); fwrite(a,4,(size_t)N*H*W,fp); fclose(fp);
}
// one line per version, parsed by Python
static void report(const char *name, double kernel, double h2d, double d2h, double total){
    printf("RESULT %s %.4f %.4f %.4f %.4f\n", name, kernel, h2d, d2h, total);
}
