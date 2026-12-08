// BM-T05: the original reference implementation of delta-temporal motif counting (SNAP,
// snap-adv/temporalmotifs, Paranjape, Benson, Leskovec 2017) with the graph load timed apart from the count.
//   tm_timed <edges "src dst t"> <delta> <threads>
// Prints: load_ms, count_ms, then the 6 x 6 table of the paper.
#include "stdafx.h"
#include "temporalmotifs.h"
#include <omp.h>

int main(int argc, char* argv[]) {
    const TStr file(argv[1]);
    const double delta = atof(argv[2]);
    omp_set_num_threads(atoi(argv[3]));
    double t0 = omp_get_wtime();
    TempMotifCounter tmc(file);
    double t1 = omp_get_wtime();
    Counter2D counts;
    tmc.Count3TEdge23Node(delta, counts);
    double t2 = omp_get_wtime();
    printf("load_ms %.3f\ncount_ms %.3f\n", (t1 - t0) * 1000, (t2 - t1) * 1000);
    for (int i = 0; i < counts.m(); i++) {
        for (int j = 0; j < counts.n(); j++) {
            printf("%s ", TUInt64::GetStr(counts(i, j)).CStr());
        }
        printf("\n");
    }
    return 0;
}
