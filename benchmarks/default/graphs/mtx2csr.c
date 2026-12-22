// Matrix Market (pattern) to binary CSR: int64 N, int64 nnz, int32 rowptr[N+1], int32 col[nnz]
// Symmetric files are kept as stored (one triangle). Usage: mtx2csr in.mtx out.bin
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *p, *end;

static int64_t next_int(void)
{
    int64_t v = 0;
    while (p < end && (*p < '0' || *p > '9'))
        p++;
    while (p < end && *p >= '0' && *p <= '9')
        v = v * 10 + (*p++ - '0');
    return v;
}

int main(int argc, char **argv)
{
    struct stat st;
    int fd;
    int64_t n, m, nnz, i;
    int32_t *row, *col, *rowptr, *out;
    FILE *f;

    if (argc != 3) {
        fprintf(stderr, "usage: %s in.mtx out.bin\n", argv[0]);
        return 1;
    }
    fd = open(argv[1], O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) {
        perror(argv[1]);
        return 1;
    }
    p = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    madvise((void *)p, st.st_size, MADV_SEQUENTIAL);
    end = p + st.st_size;
    while (*p == '%') {
        while (*p != '\n')
            p++;
        p++;
    }
    n = next_int();
    m = next_int();
    nnz = next_int();
    if (m > n)
        n = m;
    fprintf(stderr, "N %ld nnz %ld\n", n, nnz);

    row = malloc(nnz * sizeof(int32_t));
    col = malloc(nnz * sizeof(int32_t));
    rowptr = calloc(n + 1, sizeof(int32_t));
    out = malloc(nnz * sizeof(int32_t));
    if (!row || !col || !rowptr || !out) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (i = 0; i < nnz; i++) {
        row[i] = (int32_t)(next_int() - 1);
        col[i] = (int32_t)(next_int() - 1);
        rowptr[row[i] + 1]++;
        if ((i & ((1 << 28) - 1)) == 0)
            fprintf(stderr, "%ld%%\n", i * 100 / nnz);
    }
    for (i = 0; i < n; i++)
        rowptr[i + 1] += rowptr[i];
    // counting sort by row; columns stay in file order within a row
    for (i = 0; i < nnz; i++)
        out[rowptr[row[i]]++] = col[i];
    for (i = n; i > 0; i--)
        rowptr[i] = rowptr[i - 1];
    rowptr[0] = 0;

    f = fopen(argv[2], "wb");
    if (!f) {
        perror(argv[2]);
        return 1;
    }
    fwrite(&n, sizeof(n), 1, f);
    fwrite(&nnz, sizeof(nnz), 1, f);
    fwrite(rowptr, sizeof(int32_t), n + 1, f);
    fwrite(out, sizeof(int32_t), nnz, f);
    fclose(f);
    return 0;
}
