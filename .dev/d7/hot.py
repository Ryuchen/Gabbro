import pstats, sys

for p in sys.argv[1:]:
    s = pstats.Stats(".dev/results/d7/profile-" + p + ".prof").strip_dirs()
    s.sort_stats("tottime").print_stats(25)
