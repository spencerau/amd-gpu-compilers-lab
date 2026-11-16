int abs_sum(int *a, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        int x = a[i];
        if (x < 0) x = -x;
        s += x;
    }
    return s;
}