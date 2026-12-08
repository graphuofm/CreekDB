/* pgdrv: small libpq benchmark driver for benchmark/pg (one client for all three systems).
 *
 *   pgdrv seq  <jobs.tsv> <out.csv> <resultdir> <timeout_ms> <warmup> <reps>
 *   pgdrv conc <stmts.txt> <out.csv> <resultfile> <timeout_ms> <threads> <label>
 *
 * Connection: libpq environment (PGHOST, PGPORT, PGUSER, PGDATABASE). Every session runs
 * `LOAD 'age'; SET search_path = ag_catalog, "$user", public; SET statement_timeout = <timeout>`.
 *
 * seq: jobs.tsv lines are  system \t query \t params \t sql  (sql on one line). Per job: <warmup>
 *   unmeasured runs, then <reps> measured runs; a run that hits statement_timeout (SQLSTATE 57014)
 *   counts as a timeout and is kept in the statistics at the timeout value, and ends the job (the
 *   remaining repetitions are not run; `reps` in the CSV says how many ran). Any other error stops
 *   the job (status=error, message kept). The first measured run's rows are written sorted to
 *   <resultdir>/<system>.<query>.<params>.txt and hashed (FNV-1a over the sorted rows) for the
 *   cross-check. CSV: system,query,params,median_ms,p99_ms,min_ms,max_ms,reps,timeouts,rows,digest,status
 *
 * conc: one statement per line; <threads> sessions take statements in order from a shared counter
 *   (each statement runs once). Reports throughput and p50/p99 of statement latency. Results are
 *   written per statement index to <resultfile> (one line each: index \t rows joined by '|').
 */
#include <libpq-fe.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int cmp_d(const void *a, const void *b)
{
	double x = *(const double *) a, y = *(const double *) b;
	return x < y ? -1 : x > y;
}
static int cmp_s(const void *a, const void *b)
{
	return strcmp(*(char *const *) a, *(char *const *) b);
}

/* nearest-rank percentile of a sorted array */
static double pct(const double *v, int n, double p)
{
	int k;
	if (n == 0)
		return 0;
	k = (int) (p / 100.0 * n + 0.999999) - 1;
	if (k < 0)
		k = 0;
	if (k >= n)
		k = n - 1;
	return v[k];
}

static PGconn *connect_session(int timeout_ms)
{
	char set[256];
	PGresult *r;
	PGconn *c = PQconnectdb("");
	if (PQstatus(c) != CONNECTION_OK) {
		fprintf(stderr, "pgdrv: connect: %s", PQerrorMessage(c));
		exit(2);
	}
	snprintf(set, sizeof set,
			 "LOAD 'age'; SET search_path = ag_catalog, \"$user\", public; SET statement_timeout = %d",
			 timeout_ms);
	r = PQexec(c, set);
	if (PQresultStatus(r) != PGRES_COMMAND_OK) {
		fprintf(stderr, "pgdrv: session setup: %s", PQerrorMessage(c));
		exit(2);
	}
	PQclear(r);
	return c;
}

/* Rows of a result as strings "v1|v2|..."; caller frees. */
static char **rows_of(PGresult *r, int *n)
{
	int nr = PQntuples(r), nc = PQnfields(r);
	char **out = malloc(sizeof(char *) * (nr ? nr : 1));
	for (int i = 0; i < nr; i++) {
		size_t len = 1;
		for (int j = 0; j < nc; j++)
			len += strlen(PQgetisnull(r, i, j) ? "NULL" : PQgetvalue(r, i, j)) + 1;
		out[i] = malloc(len);
		out[i][0] = 0;
		for (int j = 0; j < nc; j++) {
			if (j)
				strcat(out[i], "|");
			strcat(out[i], PQgetisnull(r, i, j) ? "NULL" : PQgetvalue(r, i, j));
		}
	}
	*n = nr;
	return out;
}

static uint64_t fnv(uint64_t h, const char *s)
{
	for (; *s; s++)
		h = (h ^ (unsigned char) *s) * 1099511628211ULL;
	return (h ^ '\n') * 1099511628211ULL;
}

static void csv_str(FILE *f, const char *s)
{
	fputc('"', f);
	for (; *s; s++) {
		if (*s == '"')
			fputc('"', f);
		if (*s != '\n' && *s != '\r')
			fputc(*s, f);
	}
	fputc('"', f);
}

/* 0 ok, 1 timeout, 2 error (msg in err) */
static int run_once(PGconn *c, const char *sql, double *ms, PGresult **res, char *err, size_t errlen)
{
	double t0 = now_ms();
	PGresult *r = PQexec(c, sql);
	*ms = now_ms() - t0;
	if (PQresultStatus(r) == PGRES_TUPLES_OK || PQresultStatus(r) == PGRES_COMMAND_OK) {
		*res = r;
		return 0;
	}
	{
		const char *st = PQresultErrorField(r, PG_DIAG_SQLSTATE);
		snprintf(err, errlen, "%s", PQresultErrorMessage(r));
		PQclear(r);
		*res = NULL;
		return st && strcmp(st, "57014") == 0 ? 1 : 2;
	}
}

static int do_seq(int argc, char **argv)
{
	const char *jobs = argv[2], *outcsv = argv[3], *resdir = argv[4];
	int timeout_ms = atoi(argv[5]), warm = atoi(argv[6]), reps = atoi(argv[7]);
	FILE *jf = fopen(jobs, "r"), *of = fopen(outcsv, "w");
	char *line = NULL;
	size_t cap = 0;
	PGconn *c;
	(void) argc;
	if (!jf || !of) {
		fprintf(stderr, "pgdrv: cannot open %s or %s\n", jobs, outcsv);
		return 2;
	}
	c = connect_session(timeout_ms);
	fprintf(of, "system,query,params,median_ms,p99_ms,min_ms,max_ms,reps,timeouts,rows,digest,status\n");
	while (getline(&line, &cap, jf) > 0) {
		char *sys, *q, *par, *sql, *save, err[2048] = "";
		double *t = calloc(reps, sizeof(double));
		int nt = 0, tmo = 0, status = 0, nrows = -1;
		uint64_t dig = 1469598103934665603ULL;
		line[strcspn(line, "\n")] = 0;
		if (!*line || line[0] == '#')
			continue;
		sys = strtok_r(line, "\t", &save);
		q = strtok_r(NULL, "\t", &save);
		par = strtok_r(NULL, "\t", &save);
		sql = strtok_r(NULL, "", &save);
		if (!sys || !q || !par || !sql)
			continue;
		for (int i = 0; i < warm + reps && status != 2; i++) {
			PGresult *r;
			double ms;
			int rc = run_once(c, sql, &ms, &r, err, sizeof err);
			if (rc == 2) {
				status = 2;
				break;
			}
			if (i >= warm) {
				t[nt++] = rc == 1 ? (double) timeout_ms : ms;
				tmo += rc == 1;
			}
			if (rc == 0 && nrows < 0 && i >= warm) {
				int n;
				char **rows = rows_of(r, &n), path[4096];
				FILE *rf;
				qsort(rows, n, sizeof(char *), cmp_s);
				snprintf(path, sizeof path, "%s/%s.%s.%s.txt", resdir, sys, q, par);
				rf = fopen(path, "w");
				for (int k = 0; k < n; k++) {
					dig = fnv(dig, rows[k]);
					if (rf)
						fprintf(rf, "%s\n", rows[k]);
					free(rows[k]);
				}
				if (rf)
					fclose(rf);
				free(rows);
				nrows = n;
			}
			if (r)
				PQclear(r);
			if (rc == 1 && i < warm)
				i = warm - 1; /* a timed-out warm-up: go straight to measuring */
			else if (rc == 1)
				break; /* a measured timeout ends the job: the rest would time out too */
		}
		qsort(t, nt, sizeof(double), cmp_d);
		fprintf(of, "%s,%s,%s,", sys, q, par);
		if (status == 2) {
			fprintf(of, ",,,,%d,%d,,,", nt, tmo);
			csv_str(of, err);
			fprintf(stderr, "pgdrv: %s %s %s: %s", sys, q, par, err);
		} else {
			fprintf(of, "%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%016llx,%s", pct(t, nt, 50), pct(t, nt, 99),
					nt ? t[0] : 0, nt ? t[nt - 1] : 0, nt, tmo, nrows,
					(unsigned long long) dig, tmo == nt ? "timeout" : (tmo ? "some_timeouts" : "ok"));
		}
		fputc('\n', of);
		fflush(of);
		fprintf(stderr, "  %-6s %-4s %-12s %s\n", sys, q, par,
				status == 2 ? "ERROR" : (tmo ? "timeout(s)" : "ok"));
		free(t);
	}
	PQfinish(c);
	fclose(of);
	return 0;
}

/* ---- concurrent mode ---- */
static char **g_stmts;
static int g_n, g_timeout;
static atomic_int g_next;
static double *g_lat;
static int *g_rc;
static char **g_res;

static void *worker(void *arg)
{
	PGconn *c = connect_session(g_timeout);
	(void) arg;
	for (;;) {
		int i = atomic_fetch_add(&g_next, 1);
		PGresult *r;
		char err[1024];
		if (i >= g_n)
			break;
		g_rc[i] = run_once(c, g_stmts[i], &g_lat[i], &r, err, sizeof err);
		if (g_rc[i] == 0) {
			int n;
			char **rows = rows_of(r, &n);
			size_t len = 1;
			qsort(rows, n, sizeof(char *), cmp_s);
			for (int k = 0; k < n; k++)
				len += strlen(rows[k]) + 1;
			g_res[i] = calloc(1, len);
			for (int k = 0; k < n; k++) {
				if (k)
					strcat(g_res[i], ";");
				strcat(g_res[i], rows[k]);
				free(rows[k]);
			}
			free(rows);
			PQclear(r);
		} else {
			err[strcspn(err, "\n")] = 0;
			g_res[i] = strdup(g_rc[i] == 1 ? "TIMEOUT" : err);
			if (g_rc[i] == 1)
				g_lat[i] = g_timeout;
		}
	}
	PQfinish(c);
	return NULL;
}

static int do_conc(int argc, char **argv)
{
	const char *in = argv[2], *outcsv = argv[3], *resfile = argv[4], *label = argv[7];
	int threads = atoi(argv[6]), cap = 1024, tmo = 0, errs = 0;
	FILE *f = fopen(in, "r"), *of, *rf;
	char *line = NULL;
	size_t lcap = 0;
	pthread_t *th;
	double t0, wall, *sorted;
	(void) argc;
	g_timeout = atoi(argv[5]);
	if (!f) {
		fprintf(stderr, "pgdrv: cannot open %s\n", in);
		return 2;
	}
	g_stmts = malloc(sizeof(char *) * cap);
	while (getline(&line, &lcap, f) > 0) {
		line[strcspn(line, "\n")] = 0;
		if (!*line)
			continue;
		if (g_n == cap)
			g_stmts = realloc(g_stmts, sizeof(char *) * (cap *= 2));
		g_stmts[g_n++] = strdup(line);
	}
	fclose(f);
	g_lat = calloc(g_n, sizeof(double));
	g_rc = calloc(g_n, sizeof(int));
	g_res = calloc(g_n, sizeof(char *));
	th = malloc(sizeof(pthread_t) * threads);
	t0 = now_ms();
	for (int i = 0; i < threads; i++)
		pthread_create(&th[i], NULL, worker, NULL);
	for (int i = 0; i < threads; i++)
		pthread_join(th[i], NULL);
	wall = now_ms() - t0;
	sorted = malloc(sizeof(double) * g_n);
	memcpy(sorted, g_lat, sizeof(double) * g_n);
	qsort(sorted, g_n, sizeof(double), cmp_d);
	rf = fopen(resfile, "w");
	for (int i = 0; i < g_n; i++) {
		tmo += g_rc[i] == 1;
		errs += g_rc[i] == 2;
		if (rf)
			fprintf(rf, "%d\t%s\n", i, g_res[i] ? g_res[i] : "");
	}
	if (rf)
		fclose(rf);
	of = fopen(outcsv, "w");
	fprintf(of, "label,statements,threads,wall_ms,throughput_qps,p50_ms,p99_ms,max_ms,timeouts,errors\n");
	fprintf(of, "%s,%d,%d,%.1f,%.2f,%.3f,%.3f,%.3f,%d,%d\n", label, g_n, threads, wall,
			g_n / (wall / 1e3), pct(sorted, g_n, 50), pct(sorted, g_n, 99), sorted[g_n - 1], tmo, errs);
	fclose(of);
	fprintf(stderr, "  %s: %d statements, %d threads, %.0f ms, %d timeouts, %d errors\n", label, g_n,
			threads, wall, tmo, errs);
	return 0;
}

int main(int argc, char **argv)
{
	if (argc == 8 && strcmp(argv[1], "seq") == 0)
		return do_seq(argc, argv);
	if (argc == 8 && strcmp(argv[1], "conc") == 0)
		return do_conc(argc, argv);
	fprintf(stderr, "usage: pgdrv seq <jobs.tsv> <out.csv> <resultdir> <timeout_ms> <warmup> <reps>\n"
					"       pgdrv conc <stmts.txt> <out.csv> <resultfile> <timeout_ms> <threads> <label>\n");
	return 2;
}
